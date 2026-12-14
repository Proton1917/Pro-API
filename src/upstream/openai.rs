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

fn chat_completions_url(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    if trimmed.ends_with("/chat/completions") {
        trimmed.to_owned()
    } else {
        format!("{trimmed}/chat/completions")
    }
}

fn serialize_openai_messages(system: Option<&str>, messages: &[ProMessage]) -> Vec<Value> {
    let mut out = Vec::new();
    if let Some(sys) = system.map(str::trim).filter(|s| !s.is_empty()) {
        out.push(json!({ "role": "system", "content": sys }));
    }

    for msg in messages {
        match msg.role {
            Role::System => {
                let text = msg.text_joined();
                if !text.is_empty() {
                    out.push(json!({ "role": "system", "content": text }));
                }
            }
            Role::User => {
                let has_image = msg
                    .content
                    .iter()
                    .any(|b| matches!(b, ContentBlock::ImageUrl { .. }));
                if !has_image {
                    out.push(json!({ "role": "user", "content": msg.text_joined() }));
                } else {
                    let parts: Vec<Value> = msg
                        .content
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::Text { text } => {
                                Some(json!({ "type": "text", "text": text }))
                            }
                            ContentBlock::ImageUrl { url, .. } => {
                                Some(json!({ "type": "image_url", "image_url": { "url": url } }))
                            }
                            _ => None,
                        })
                        .collect();
                    out.push(json!({ "role": "user", "content": parts }));
                }
            }
            Role::Assistant => {
                let mut text_parts = Vec::new();
                let mut reasoning_parts = Vec::new();
                let mut tool_calls = Vec::new();
                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } => text_parts.push(text.as_str()),
                        ContentBlock::Thinking { thinking, .. } => {
                            if !thinking.is_empty() {
                                reasoning_parts.push(thinking.as_str());
                            }
                        }
                        ContentBlock::ToolCall {
                            id,
                            name,
                            arguments_json,
                        } => {
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments_json
                                }
                            }));
                        }
                        _ => {}
                    }
                }
                let mut obj = json!({ "role": "assistant" });
                if !text_parts.is_empty() {
                    obj["content"] = Value::String(text_parts.join(""));
                } else if tool_calls.is_empty() {
                    obj["content"] = Value::String(String::new());
                } else {
                    obj["content"] = Value::Null;
                }
                if !reasoning_parts.is_empty() {
                    obj["reasoning_content"] = Value::String(reasoning_parts.join(""));
                }
                if !tool_calls.is_empty() {
                    obj["tool_calls"] = Value::Array(tool_calls);
                }
                out.push(obj);
            }
            Role::Tool => {
                for block in &msg.content {
                    if let ContentBlock::ToolResult {
                        tool_call_id,
                        content,
                        ..
                    } = block
                    {
                        out.push(json!({
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "content": content
                        }));
                    }
                }
            }
        }
    }
    out
}

pub async fn stream_openai_step(
    http: &reqwest::Client,
    params: ModelCallParams,
    delta_tx: mpsc::UnboundedSender<UpstreamDelta>,
    cancel: CancellationToken,
) -> Result<StepCompletion, String> {
    stream_openai_step_with_choice(http, params, ClientToolChoice::Auto, delta_tx, cancel).await
}

pub(super) async fn stream_openai_step_with_choice(
    http: &reqwest::Client,
    params: ModelCallParams,
    tool_choice: ClientToolChoice,
    delta_tx: mpsc::UnboundedSender<UpstreamDelta>,
    cancel: CancellationToken,
) -> Result<StepCompletion, String> {
    let url = chat_completions_url(&params.endpoint.base_url);
    let mut body = json!({
        "model": params.endpoint.wire_model,
        "messages": serialize_openai_messages(params.system.as_deref(), &params.messages),
        "stream": true,
        "stream_options": { "include_usage": true }
    });

    if !params.tools.is_empty() {
        let tools_json: Vec<Value> = params
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description.as_deref().unwrap_or(""),
                        "parameters": t.parameters
                    }
                })
            })
            .collect();
        body["tools"] = Value::Array(tools_json);
        let choice = match tool_choice {
            ClientToolChoice::Auto => None,
            ClientToolChoice::None => Some(json!("none")),
            ClientToolChoice::Required => Some(json!("required")),
            ClientToolChoice::Function(name) => {
                Some(json!({"type": "function", "function": {"name": name}}))
            }
        };
        if let Some(choice) = choice {
            body["tool_choice"] = choice;
        }
    }

    if let Some(temp) = params.temperature {
        body["temperature"] = json!(temp);
    }
    if let Some(max_tok) = params.max_tokens {
        body["max_tokens"] = json!(max_tok);
    }
    if let Some(effort) = params
        .reasoning_effort
        .as_deref()
        .filter(|e| !e.is_empty() && !params.endpoint.wire_model.contains("deepseek"))
    {
        body["reasoning_effort"] = json!(effort);
    }

    let req_fut = http
        .post(&url)
        .bearer_auth(&params.endpoint.api_key)
        .json(&body)
        .send();

    let resp = tokio::select! {
        _ = cancel.cancelled() => return Err("Cancelled".to_owned()),
        r = req_fut => r.map_err(|e| format!("OpenAI upstream request error: {e}"))?,
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let err_text = resp.text().await.unwrap_or_default();
        return Err(format!("OpenAI upstream HTTP {status}: {err_text}"));
    }

    let mut byte_stream = resp.bytes_stream();
    let mut parser = SseParser::default();
    let mut reasoning_acc = String::new();
    let mut text_acc = String::new();
    let mut tool_builders = BTreeMap::new();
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
        let chunk = chunk_res.map_err(|e| format!("OpenAI stream read error: {e}"))?;
        for ev in parser.feed(&chunk) {
            if ev.data.trim() == "[DONE]" {
                continue;
            }
            process_openai_sse_json(
                &ev.data,
                &mut reasoning_acc,
                &mut text_acc,
                &mut tool_builders,
                &mut stop_reason,
                &mut usage,
                &delta_tx,
            )?;
        }
    }

    if let Some(ev) = parser.finish()
        && ev.data.trim() != "[DONE]"
    {
        process_openai_sse_json(
            &ev.data,
            &mut reasoning_acc,
            &mut text_acc,
            &mut tool_builders,
            &mut stop_reason,
            &mut usage,
            &delta_tx,
        )?;
    }

    let tool_calls: Vec<_> = tool_builders
        .into_values()
        .filter_map(ToolCallBuilder::finish)
        .collect();

    if !tool_calls.is_empty() && stop_reason == StopReason::EndTurn {
        stop_reason = StopReason::ToolCalls;
    }

    let assistant_message =
        build_assistant_history_message(reasoning_acc, None, text_acc.clone(), &tool_calls);

    Ok(StepCompletion {
        assistant_message,
        final_text: text_acc,
        tool_calls,
        stop_reason,
        usage,
    })
}

fn process_openai_sse_json(
    raw_data: &str,
    reasoning_acc: &mut String,
    text_acc: &mut String,
    tool_builders: &mut BTreeMap<usize, ToolCallBuilder>,
    stop_reason: &mut StopReason,
    usage: &mut ProUsage,
    delta_tx: &mpsc::UnboundedSender<UpstreamDelta>,
) -> Result<(), String> {
    let Ok(val) = serde_json::from_str::<Value>(raw_data) else {
        return Ok(());
    };
    if let Some(err_msg) = val.get("error").and_then(|e| {
        e.get("message")
            .and_then(Value::as_str)
            .or_else(|| e.as_str())
    }) {
        return Err(format!("OpenAI stream error: {err_msg}"));
    }

    if let Some(u) = val.get("usage").and_then(Value::as_object) {
        if let Some(inp) = u.get("prompt_tokens").and_then(Value::as_u64) {
            usage.input_tokens = inp;
        }
        if let Some(out) = u.get("completion_tokens").and_then(Value::as_u64) {
            usage.output_tokens = out;
        }
        if let Some(r_tok) = u
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(Value::as_u64)
        {
            usage.reasoning_tokens = r_tok;
        }
        if let Some(cached) = u
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
        {
            usage.cache_read_input_tokens = cached;
        }
        let _ = delta_tx.send(UpstreamDelta::Usage(*usage));
    }

    let Some(choices) = val.get("choices").and_then(Value::as_array) else {
        return Ok(());
    };
    for choice in choices {
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            *stop_reason = match fr {
                "length" => StopReason::MaxTokens,
                "tool_calls" => StopReason::ToolCalls,
                _ => StopReason::EndTurn,
            };
        }
        let Some(delta) = choice.get("delta").and_then(Value::as_object) else {
            continue;
        };

        let r_delta = delta
            .get("reasoning_content")
            .and_then(Value::as_str)
            .or_else(|| delta.get("reasoning").and_then(Value::as_str));
        if let Some(r) = r_delta
            && !r.is_empty()
        {
            reasoning_acc.push_str(r);
            let _ = delta_tx.send(UpstreamDelta::Reasoning(r.to_owned()));
        }

        if let Some(c) = delta.get("content").and_then(Value::as_str)
            && !c.is_empty()
        {
            text_acc.push_str(c);
            let _ = delta_tx.send(UpstreamDelta::Text(c.to_owned()));
        }

        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            for (pos, tc) in tcs.iter().enumerate() {
                let index = tc
                    .get("index")
                    .and_then(Value::as_u64)
                    .and_then(|index| usize::try_from(index).ok())
                    .unwrap_or(pos);
                let function = tc.get("function");
                let delta = ToolCallDelta {
                    index,
                    id: tc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned),
                    name: function
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .filter(|name| !name.is_empty())
                        .map(str::to_owned),
                    arguments: function
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                };
                tool_builders.entry(index).or_default().push(&delta);
                let _ = delta_tx.send(UpstreamDelta::ToolCallDelta(delta));
            }
        }
    }
    Ok(())
}

pub async fn generate_openai_text(
    http: &reqwest::Client,
    endpoint: ResolvedEndpoint,
    prompt: String,
    max_tokens: u32,
    cancel: CancellationToken,
) -> Result<(String, ProUsage), String> {
    let url = chat_completions_url(&endpoint.base_url);
    let body = json!({
        "model": endpoint.wire_model,
        "messages": [{ "role": "user", "content": prompt }],
        "max_tokens": max_tokens,
        "stream": false
    });

    let resp = tokio::select! {
        _ = cancel.cancelled() => return Err("Cancelled".to_owned()),
        r = http.post(&url).bearer_auth(&endpoint.api_key).json(&body).send() => {
            r.map_err(|e| format!("Summary OpenAI request failed: {e}"))?
        }
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let err = resp.text().await.unwrap_or_default();
        return Err(format!("Summary OpenAI HTTP {status}: {err}"));
    }

    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Summary OpenAI invalid JSON: {e}"))?;
    let text = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();

    let mut usage = ProUsage::default();
    if let Some(u) = val.get("usage") {
        usage.input_tokens = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
        usage.output_tokens = u
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
    }
    Ok((text, usage))
}
