use std::collections::BTreeMap;

use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::config::ResolvedEndpoint;
use crate::types::{
    ClientToolChoice, ContentBlock, ProMessage, ProUsage, Role, StopReason, ToolCallDelta,
};
use crate::upstream::{
    ModelCallParams, SseParser, StepCompletion, ToolCallBuilder, UpstreamDelta,
    build_assistant_history_message,
};

const ANTHROPIC_VERSION: &str = "2023-06-01";

fn anthropic_messages_url(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/v1/messages") || trimmed.ends_with("/messages") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/messages")
    } else {
        format!("{trimmed}/v1/messages")
    }
}

fn serialize_anthropic_messages(
    outer_system: Option<&str>,
    messages: &[ProMessage],
) -> (Option<String>, Vec<Value>) {
    let mut system_parts = Vec::new();
    if let Some(s) = outer_system.map(str::trim).filter(|s| !s.is_empty()) {
        system_parts.push(s.to_owned());
    }

    let mut out: Vec<Value> = Vec::new();
    for msg in messages {
        match msg.role {
            Role::System => {
                let text = msg.text_joined();
                if !text.is_empty() {
                    system_parts.push(text);
                }
            }
            Role::User => {
                let mut blocks = Vec::new();
                for b in &msg.content {
                    match b {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            blocks.push(json!({ "type": "text", "text": text }));
                        }
                        ContentBlock::ImageUrl { url, media_type } => {
                            if let Some(rest) = url.strip_prefix("data:")
                                && let Some((meta, b64)) = rest.split_once(";base64,")
                            {
                                blocks.push(json!({
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": media_type.as_deref().unwrap_or(meta),
                                        "data": b64
                                    }
                                }));
                            } else {
                                blocks.push(json!({
                                    "type": "image",
                                    "source": {
                                        "type": "url",
                                        "url": url
                                    }
                                }));
                            }
                        }
                        _ => {}
                    }
                }
                if !blocks.is_empty() {
                    push_or_merge_anthropic_turn(&mut out, "user", blocks);
                }
            }
            Role::Assistant => {
                let mut blocks = Vec::new();
                for b in &msg.content {
                    match b {
                        ContentBlock::Thinking {
                            thinking,
                            signature,
                        } => {
                            // Anthropic requires valid signature when replaying thinking blocks in tool continuations.
                            if let Some(sig) = signature.as_deref().filter(|s| !s.is_empty()) {
                                blocks.push(json!({
                                    "type": "thinking",
                                    "thinking": thinking,
                                    "signature": sig
                                }));
                            }
                        }
                        ContentBlock::Text { text } if !text.is_empty() => {
                            blocks.push(json!({ "type": "text", "text": text }));
                        }
                        ContentBlock::ToolCall {
                            id,
                            name,
                            arguments_json,
                        } => {
                            let input_val = serde_json::from_str::<Value>(arguments_json)
                                .unwrap_or_else(|_| json!({}));
                            blocks.push(json!({
                                "type": "tool_use",
                                "id": id,
                                "name": name,
                                "input": input_val
                            }));
                        }
                        _ => {}
                    }
                }
                if !blocks.is_empty() {
                    push_or_merge_anthropic_turn(&mut out, "assistant", blocks);
                }
            }
            Role::Tool => {
                let mut blocks = Vec::new();
                for b in &msg.content {
                    if let ContentBlock::ToolResult {
                        tool_call_id,
                        content,
                        is_error,
                    } = b
                    {
                        blocks.push(json!({
                            "type": "tool_result",
                            "tool_use_id": tool_call_id,
                            "content": content,
                            "is_error": is_error
                        }));
                    }
                }
                if !blocks.is_empty() {
                    push_or_merge_anthropic_turn(&mut out, "user", blocks);
                }
            }
        }
    }

    let system = (!system_parts.is_empty()).then(|| system_parts.join("\n\n"));
    (system, out)
}

fn push_or_merge_anthropic_turn(out: &mut Vec<Value>, role: &str, mut blocks: Vec<Value>) {
    if let Some(last) = out.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
        && let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut)
    {
        arr.append(&mut blocks);
        return;
    }
    out.push(json!({ "role": role, "content": blocks }));
}

#[derive(Default)]
enum AnthropicBlockAcc {
    #[default]
    Other,
    Thinking {
        thinking: String,
        signature: String,
    },
    Text,
    ToolUse {
        index: usize,
        call: ToolCallBuilder,
    },
}

pub async fn stream_anthropic_step(
    http: &reqwest::Client,
    params: ModelCallParams,
    delta_tx: mpsc::UnboundedSender<UpstreamDelta>,
    cancel: CancellationToken,
) -> Result<StepCompletion, String> {
    stream_anthropic_step_with_choice(http, params, ClientToolChoice::Auto, delta_tx, cancel).await
}

pub(super) async fn stream_anthropic_step_with_choice(
    http: &reqwest::Client,
    params: ModelCallParams,
    tool_choice: ClientToolChoice,
    delta_tx: mpsc::UnboundedSender<UpstreamDelta>,
    cancel: CancellationToken,
) -> Result<StepCompletion, String> {
    let url = anthropic_messages_url(&params.endpoint.base_url);
    let (system, messages) =
        serialize_anthropic_messages(params.system.as_deref(), &params.messages);

    // Anthropic 的 extended thinking 只接受 auto 和 none。
    let supports_thinking = matches!(tool_choice, ClientToolChoice::Auto | ClientToolChoice::None);
    let thinking_budget = params
        .anthropic_thinking_budget
        .filter(|&b| b >= 1024 && supports_thinking);
    let default_max = thinking_budget.map_or(8192, |b| b.saturating_add(8192));
    let max_tokens = match (params.max_tokens, thinking_budget) {
        (Some(m), Some(b)) if m <= b => b.saturating_add(4096),
        (Some(m), _) => m,
        (None, _) => default_max,
    };

    let mut body = json!({
        "model": params.endpoint.wire_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": true
    });

    if let Some(sys) = system {
        body["system"] = Value::String(sys);
    }
    if let Some(budget) = thinking_budget {
        body["thinking"] = json!({
            "type": "enabled",
            "budget_tokens": budget
        });
    } else if let Some(temp) = params.temperature {
        // Anthropic rejects non-1.0 temperature when extended thinking is enabled.
        body["temperature"] = json!(temp);
    }

    if !params.tools.is_empty() {
        let tools_json: Vec<Value> = params
            .tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description.as_deref().unwrap_or(""),
                    "input_schema": t.parameters
                })
            })
            .collect();
        body["tools"] = Value::Array(tools_json);
        let choice = match tool_choice {
            ClientToolChoice::Auto => None,
            ClientToolChoice::None => Some(json!({"type": "none"})),
            ClientToolChoice::Required => Some(json!({"type": "any"})),
            ClientToolChoice::Function(name) => Some(json!({"type": "tool", "name": name})),
        };
        if let Some(choice) = choice {
            body["tool_choice"] = choice;
        }
    }

    let req_fut = http
        .post(&url)
        .header("x-api-key", &params.endpoint.api_key)
        .header("anthropic-version", ANTHROPIC_VERSION)
        .json(&body)
        .send();

    let resp = tokio::select! {
        _ = cancel.cancelled() => return Err("Cancelled".to_owned()),
        r = req_fut => r.map_err(|e| format!("Anthropic upstream request error: {e}"))?,
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let err_text = resp.text().await.unwrap_or_default();
        return Err(format!("Anthropic upstream HTTP {status}: {err_text}"));
    }

    let mut byte_stream = resp.bytes_stream();
    let mut parser = SseParser::default();
    let mut blocks: BTreeMap<u64, AnthropicBlockAcc> = BTreeMap::new();
    let mut text_acc = String::new();
    let mut stop_reason = StopReason::EndTurn;
    let mut usage = ProUsage::default();

    loop {
        let next_chunk = tokio::select! {
            _ = cancel.cancelled() => return Err("Cancelled".to_owned()),
            c = byte_stream.next() => c,
        };

        let Some(chunk_res) = next_chunk else {
            break;
        };
        let chunk = chunk_res.map_err(|e| format!("Anthropic stream read error: {e}"))?;
        for ev in parser.feed(&chunk) {
            process_anthropic_sse_json(
                &ev.data,
                &mut blocks,
                &mut text_acc,
                &mut stop_reason,
                &mut usage,
                &delta_tx,
            )?;
        }
    }

    if let Some(ev) = parser.finish() {
        process_anthropic_sse_json(
            &ev.data,
            &mut blocks,
            &mut text_acc,
            &mut stop_reason,
            &mut usage,
            &delta_tx,
        )?;
    }

    let mut reasoning_acc = String::new();
    let mut signature_acc: Option<String> = None;
    let mut tool_calls = Vec::new();

    for (_, blk) in blocks {
        match blk {
            AnthropicBlockAcc::Thinking {
                thinking,
                signature,
            } => {
                reasoning_acc.push_str(&thinking);
                if !signature.is_empty() {
                    signature_acc = Some(signature);
                }
            }
            AnthropicBlockAcc::ToolUse { call, .. } => {
                tool_calls.extend(call.finish());
            }
            _ => {}
        }
    }

    if !tool_calls.is_empty() && stop_reason == StopReason::EndTurn {
        stop_reason = StopReason::ToolCalls;
    }

    let assistant_message = build_assistant_history_message(
        reasoning_acc,
        signature_acc,
        text_acc.clone(),
        &tool_calls,
    );

    Ok(StepCompletion {
        assistant_message,
        final_text: text_acc,
        tool_calls,
        stop_reason,
        usage,
    })
}

fn process_anthropic_sse_json(
    raw_data: &str,
    blocks: &mut BTreeMap<u64, AnthropicBlockAcc>,
    text_acc: &mut String,
    stop_reason: &mut StopReason,
    usage: &mut ProUsage,
    delta_tx: &mpsc::UnboundedSender<UpstreamDelta>,
) -> Result<(), String> {
    let Ok(val) = serde_json::from_str::<Value>(raw_data) else {
        return Ok(());
    };
    let Some(ev_type) = val.get("type").and_then(Value::as_str) else {
        return Ok(());
    };

    match ev_type {
        "error" => {
            let msg = val
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("Anthropic stream error");
            return Err(format!("Anthropic stream error: {msg}"));
        }
        "message_start" => {
            if let Some(u) = val
                .get("message")
                .and_then(|m| m.get("usage"))
                .and_then(Value::as_object)
            {
                let raw_in = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                usage.output_tokens = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
                usage.cache_read_input_tokens = u
                    .get("cache_read_input_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                usage.cache_creation_input_tokens = u
                    .get("cache_creation_input_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                usage.input_tokens = raw_in
                    .saturating_add(usage.cache_read_input_tokens)
                    .saturating_add(usage.cache_creation_input_tokens);
                let _ = delta_tx.send(UpstreamDelta::Usage(*usage));
            }
        }
        "content_block_start" => {
            let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0);
            if let Some(cb) = val.get("content_block").and_then(Value::as_object) {
                match cb.get("type").and_then(Value::as_str) {
                    Some("thinking") => {
                        let initial = cb
                            .get("thinking")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        if !initial.is_empty() {
                            let _ = delta_tx.send(UpstreamDelta::Reasoning(initial.clone()));
                        }
                        blocks.insert(
                            idx,
                            AnthropicBlockAcc::Thinking {
                                thinking: initial,
                                signature: String::new(),
                            },
                        );
                    }
                    Some("text") => {
                        if let Some(t) = cb.get("text").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            text_acc.push_str(t);
                            let _ = delta_tx.send(UpstreamDelta::Text(t.to_owned()));
                        }
                        blocks.insert(idx, AnthropicBlockAcc::Text);
                    }
                    Some("tool_use") => {
                        let index = blocks
                            .values()
                            .filter(|block| matches!(block, AnthropicBlockAcc::ToolUse { .. }))
                            .count();
                        let delta = ToolCallDelta {
                            index,
                            id: cb
                                .get("id")
                                .and_then(Value::as_str)
                                .filter(|id| !id.is_empty())
                                .map(str::to_owned),
                            name: cb
                                .get("name")
                                .and_then(Value::as_str)
                                .filter(|name| !name.is_empty())
                                .map(str::to_owned),
                            arguments: cb
                                .get("input")
                                .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
                                .map(Value::to_string)
                                .unwrap_or_default(),
                        };
                        let mut call = ToolCallBuilder::default();
                        call.push(&delta);
                        blocks.insert(idx, AnthropicBlockAcc::ToolUse { index, call });
                        let _ = delta_tx.send(UpstreamDelta::ToolCallDelta(delta));
                    }
                    _ => {
                        blocks.insert(idx, AnthropicBlockAcc::Other);
                    }
                }
            }
        }
        "content_block_delta" => {
            let idx = val.get("index").and_then(Value::as_u64).unwrap_or(0);
            if let Some(delta) = val.get("delta").and_then(Value::as_object) {
                match delta.get("type").and_then(Value::as_str) {
                    Some("thinking_delta") => {
                        if let Some(t) = delta.get("thinking").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            if let Some(AnthropicBlockAcc::Thinking { thinking, .. }) =
                                blocks.get_mut(&idx)
                            {
                                thinking.push_str(t);
                            }
                            let _ = delta_tx.send(UpstreamDelta::Reasoning(t.to_owned()));
                        }
                    }
                    Some("signature_delta") => {
                        if let Some(sig) = delta.get("signature").and_then(Value::as_str)
                            && let Some(AnthropicBlockAcc::Thinking { signature, .. }) =
                                blocks.get_mut(&idx)
                        {
                            signature.push_str(sig);
                        }
                    }
                    Some("text_delta") => {
                        if let Some(t) = delta.get("text").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            text_acc.push_str(t);
                            let _ = delta_tx.send(UpstreamDelta::Text(t.to_owned()));
                        }
                    }
                    Some("input_json_delta") => {
                        if let Some(pj) = delta.get("partial_json").and_then(Value::as_str)
                            && let Some(AnthropicBlockAcc::ToolUse { index, call }) =
                                blocks.get_mut(&idx)
                        {
                            let delta = ToolCallDelta {
                                index: *index,
                                id: None,
                                name: None,
                                arguments: pj.to_owned(),
                            };
                            call.push(&delta);
                            let _ = delta_tx.send(UpstreamDelta::ToolCallDelta(delta));
                        }
                    }
                    _ => {}
                }
            }
        }
        "message_delta" => {
            if let Some(sr) = val
                .get("delta")
                .and_then(|d| d.get("stop_reason"))
                .and_then(Value::as_str)
            {
                *stop_reason = match sr {
                    "max_tokens" => StopReason::MaxTokens,
                    "tool_use" => StopReason::ToolCalls,
                    _ => StopReason::EndTurn,
                };
            }
            if let Some(out) = val
                .get("usage")
                .and_then(|u| u.get("output_tokens"))
                .and_then(Value::as_u64)
            {
                usage.output_tokens = out;
                let _ = delta_tx.send(UpstreamDelta::Usage(*usage));
            }
        }
        _ => {}
    }
    Ok(())
}

pub async fn generate_anthropic_text(
    http: &reqwest::Client,
    endpoint: ResolvedEndpoint,
    prompt: String,
    max_tokens: u32,
    cancel: CancellationToken,
) -> Result<(String, ProUsage), String> {
    let url = anthropic_messages_url(&endpoint.base_url);
    let body = json!({
        "model": endpoint.wire_model,
        "messages": [{ "role": "user", "content": prompt }],
        "max_tokens": max_tokens,
        "stream": false
    });

    let resp = tokio::select! {
        _ = cancel.cancelled() => return Err("Cancelled".to_owned()),
        r = http
            .post(&url)
            .header("x-api-key", &endpoint.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .json(&body)
            .send() => r.map_err(|e| format!("Summary Anthropic request failed: {e}"))?,
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let err = resp.text().await.unwrap_or_default();
        return Err(format!("Summary Anthropic HTTP {status}: {err}"));
    }

    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Summary Anthropic invalid JSON: {e}"))?;
    let text = val
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|b| b.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("\n");

    let mut usage = ProUsage::default();
    if let Some(u) = val.get("usage") {
        let raw_in = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
        usage.output_tokens = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
        usage.cache_read_input_tokens = u
            .get("cache_read_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        usage.cache_creation_input_tokens = u
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        usage.input_tokens = raw_in
            .saturating_add(usage.cache_read_input_tokens)
            .saturating_add(usage.cache_creation_input_tokens);
    }
    Ok((text, usage))
}
