use std::convert::Infallible;

use axum::{
    Json,
    body::Body,
    extract::State,
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::coordinator::ProRequestControls;
use crate::engine::{ProTurnInput, spawn_pro_turn};
use crate::server::{
    AppState, CancelOnDrop, SSE_KEEPALIVE_INTERVAL, extract_caller_key, verify_server_auth,
};
use crate::types::{ContentBlock, ProMessage, ProStreamEvent, ProUsage, Role, StopReason};

#[derive(Deserialize)]
pub struct AnthropicMessagesRequest {
    pub model: String,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub system: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinkingParam>,
    #[serde(default)]
    pub output_config: Option<AnthropicOutputConfig>,
    /// Pro orchestration controls: parallelism, max_steps, tools_enabled, models, routes, etc.
    #[serde(default)]
    pub pro: Option<ProRequestControls>,
}

#[derive(Deserialize)]
pub struct AnthropicThinkingParam {
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub budget_tokens: Option<u32>,
}

#[derive(Deserialize)]
pub struct AnthropicOutputConfig {
    pub effort: Option<String>,
}

fn anthropic_error(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message.into()
            }
        })),
    )
        .into_response()
}

pub async fn messages_endpoint(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    let caller_key = extract_caller_key(&headers);
    if verify_server_auth(&state.config, caller_key.as_deref()).is_err() {
        return anthropic_error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "Invalid API key",
        );
    }

    let system = extract_anthropic_system(req.system.as_ref());
    let messages = match parse_anthropic_messages(&req.messages) {
        Ok(m) => m,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };

    let req_thinking_budget = req.thinking.as_ref().and_then(|t| {
        if t.kind.as_deref() == Some("disabled") {
            Some(0)
        } else {
            t.budget_tokens
        }
    });
    let req_effort = req.output_config.and_then(|o| o.effort);

    let plan_res = if state.config.allow_custom_base_url {
        let cfg = state.config.clone();
        let model = req.model.clone();
        let ck = caller_key.clone();
        let hdrs = headers.clone();
        let pro = req.pro;
        let temp = req.temperature;
        let max_tok = req.max_tokens;
        tokio::task::spawn_blocking(move || {
            cfg.resolve_turn_plan(
                &model,
                ck.as_deref(),
                Some(&hdrs),
                pro,
                temp,
                max_tok,
                req_effort,
                req_thinking_budget,
            )
        })
        .await
        .map_err(|e| format!("Plan resolution task failed: {e}"))
        .and_then(|r| r)
    } else {
        state.config.resolve_turn_plan(
            &req.model,
            caller_key.as_deref(),
            Some(&headers),
            req.pro,
            req.temperature,
            req.max_tokens,
            req_effort,
            req_thinking_budget,
        )
    };
    let plan = match plan_res {
        Ok(p) => p,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };

    let response_model = req.model.clone();
    let is_stream = req.stream.unwrap_or(false);
    let msg_id = format!("msg_pro_{}", Uuid::new_v4().simple());

    let cancel = CancellationToken::new();
    let mut rx = spawn_pro_turn(ProTurnInput {
        plan,
        system,
        initial_messages: messages,
        upstream: state.upstream.clone(),
        tool_executor: state.tool_executor.clone(),
        cancel: cancel.clone(),
    });

    if !is_stream {
        let mut thinking = String::new();
        let mut text = String::new();
        let mut final_usage = ProUsage::default();
        let mut stop_reason = StopReason::EndTurn;

        while let Some(ev) = rx.recv().await {
            match ev {
                ProStreamEvent::SummaryDelta(d) => thinking.push_str(&d),
                ProStreamEvent::AnswerDelta(d) => text.push_str(&d),
                ProStreamEvent::Usage(u) => final_usage = u,
                ProStreamEvent::Done {
                    stop_reason: sr,
                    usage,
                } => {
                    stop_reason = sr;
                    final_usage = usage;
                    break;
                }
                ProStreamEvent::Error(err) => {
                    return anthropic_error(StatusCode::BAD_GATEWAY, "api_error", err);
                }
            }
        }

        let mut content_blocks = Vec::new();
        if !thinking.is_empty() {
            content_blocks.push(json!({
                "type": "thinking",
                "thinking": thinking,
                "signature": ""
            }));
        }
        content_blocks.push(json!({
            "type": "text",
            "text": text
        }));

        let uncached_input = final_usage
            .input_tokens
            .saturating_sub(final_usage.cache_read_input_tokens)
            .saturating_sub(final_usage.cache_creation_input_tokens);
        return Json(json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": response_model,
            "content": content_blocks,
            "stop_reason": stop_reason.as_anthropic_str(),
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": uncached_input,
                "output_tokens": final_usage.output_tokens,
                "cache_creation_input_tokens": final_usage.cache_creation_input_tokens,
                "cache_read_input_tokens": final_usage.cache_read_input_tokens
            }
        }))
        .into_response();
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BlockPhase {
        NotStarted,
        ThinkingOpen { index: usize },
        TextOpen { index: usize },
        Finished,
    }

    struct AnthropicSseState {
        rx: tokio::sync::mpsc::UnboundedReceiver<ProStreamEvent>,
        _guard: CancelOnDrop,
        sent_message_start: bool,
        phase: BlockPhase,
        next_block_index: usize,
        msg_id: String,
        model: String,
    }

    let init_state = AnthropicSseState {
        rx,
        _guard: CancelOnDrop(cancel),
        sent_message_start: false,
        phase: BlockPhase::NotStarted,
        next_block_index: 0,
        msg_id,
        model: response_model,
    };

    let sse_stream = futures_util::stream::unfold(init_state, |mut st| async move {
        if st.phase == BlockPhase::Finished {
            return None;
        }
        if !st.sent_message_start {
            st.sent_message_start = true;
            let start_ev = json!({
                "type": "message_start",
                "message": {
                    "id": st.msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": st.model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": 0,
                        "output_tokens": 0
                    }
                }
            });
            let frame = format!("event: message_start\ndata: {start_ev}\n\n");
            return Some((Ok::<Bytes, Infallible>(Bytes::from(frame)), st));
        }

        let keepalive_deadline = tokio::time::Instant::now() + SSE_KEEPALIVE_INTERVAL;
        loop {
            match tokio::time::timeout_at(keepalive_deadline, st.rx.recv()).await {
                Err(_) => {
                    return Some((Ok(Bytes::from_static(b": keep-alive\n\n")), st));
                }
                Ok(Some(ProStreamEvent::SummaryDelta(delta))) => {
                    let mut payload = String::new();
                    let idx = match st.phase {
                        BlockPhase::ThinkingOpen { index } => index,
                        BlockPhase::NotStarted => {
                            let idx = st.next_block_index;
                            st.next_block_index += 1;
                            st.phase = BlockPhase::ThinkingOpen { index: idx };
                            let blk_start = json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "thinking",
                                    "thinking": ""
                                }
                            });
                            payload.push_str(&format!(
                                "event: content_block_start\ndata: {blk_start}\n\n"
                            ));
                            idx
                        }
                        BlockPhase::TextOpen { .. } | BlockPhase::Finished => continue,
                    };

                    let blk_delta = json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": delta
                        }
                    });
                    payload.push_str(&format!(
                        "event: content_block_delta\ndata: {blk_delta}\n\n"
                    ));
                    return Some((Ok(Bytes::from(payload)), st));
                }
                Ok(Some(ProStreamEvent::AnswerDelta(delta))) => {
                    let mut payload = String::new();
                    let idx = match st.phase {
                        BlockPhase::TextOpen { index } => index,
                        BlockPhase::ThinkingOpen { index: think_idx } => {
                            let sig_ev = json!({
                                "type": "content_block_delta",
                                "index": think_idx,
                                "delta": {
                                    "type": "signature_delta",
                                    "signature": ""
                                }
                            });
                            let stop_ev = json!({
                                "type": "content_block_stop",
                                "index": think_idx
                            });
                            payload.push_str(&format!(
                                "event: content_block_delta\ndata: {sig_ev}\n\nevent: content_block_stop\ndata: {stop_ev}\n\n"
                            ));
                            let text_idx = st.next_block_index;
                            st.next_block_index += 1;
                            st.phase = BlockPhase::TextOpen { index: text_idx };
                            let start_ev = json!({
                                "type": "content_block_start",
                                "index": text_idx,
                                "content_block": {
                                    "type": "text",
                                    "text": ""
                                }
                            });
                            payload.push_str(&format!(
                                "event: content_block_start\ndata: {start_ev}\n\n"
                            ));
                            text_idx
                        }
                        BlockPhase::NotStarted => {
                            let text_idx = st.next_block_index;
                            st.next_block_index += 1;
                            st.phase = BlockPhase::TextOpen { index: text_idx };
                            let start_ev = json!({
                                "type": "content_block_start",
                                "index": text_idx,
                                "content_block": {
                                    "type": "text",
                                    "text": ""
                                }
                            });
                            payload.push_str(&format!(
                                "event: content_block_start\ndata: {start_ev}\n\n"
                            ));
                            text_idx
                        }
                        BlockPhase::Finished => continue,
                    };

                    let blk_delta = json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "text_delta",
                            "text": delta
                        }
                    });
                    payload.push_str(&format!(
                        "event: content_block_delta\ndata: {blk_delta}\n\n"
                    ));
                    return Some((Ok(Bytes::from(payload)), st));
                }
                Ok(Some(ProStreamEvent::Usage(_))) => continue,
                Ok(Some(ProStreamEvent::Done { stop_reason, usage })) => {
                    let mut payload = String::new();
                    match st.phase {
                        BlockPhase::ThinkingOpen { index } => {
                            let sig_ev = json!({
                                "type": "content_block_delta",
                                "index": index,
                                "delta": { "type": "signature_delta", "signature": "" }
                            });
                            let stop_ev = json!({
                                "type": "content_block_stop",
                                "index": index
                            });
                            payload.push_str(&format!(
                                "event: content_block_delta\ndata: {sig_ev}\n\nevent: content_block_stop\ndata: {stop_ev}\n\n"
                            ));
                        }
                        BlockPhase::TextOpen { index } => {
                            let stop_ev = json!({
                                "type": "content_block_stop",
                                "index": index
                            });
                            payload.push_str(&format!(
                                "event: content_block_stop\ndata: {stop_ev}\n\n"
                            ));
                        }
                        BlockPhase::NotStarted | BlockPhase::Finished => {}
                    }

                    let uncached_input = usage
                        .input_tokens
                        .saturating_sub(usage.cache_read_input_tokens)
                        .saturating_sub(usage.cache_creation_input_tokens);
                    let msg_delta = json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": stop_reason.as_anthropic_str(),
                            "stop_sequence": Value::Null
                        },
                        "usage": {
                            "input_tokens": uncached_input,
                            "output_tokens": usage.output_tokens,
                            "cache_creation_input_tokens": usage.cache_creation_input_tokens,
                            "cache_read_input_tokens": usage.cache_read_input_tokens
                        }
                    });
                    let msg_stop = json!({ "type": "message_stop" });
                    payload.push_str(&format!(
                        "event: message_delta\ndata: {msg_delta}\n\nevent: message_stop\ndata: {msg_stop}\n\n"
                    ));
                    st.phase = BlockPhase::Finished;
                    return Some((Ok(Bytes::from(payload)), st));
                }
                Ok(Some(ProStreamEvent::Error(err))) => {
                    let err_ev = json!({
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": err
                        }
                    });
                    let payload = format!("event: error\ndata: {err_ev}\n\n");
                    st.phase = BlockPhase::Finished;
                    return Some((Ok(Bytes::from(payload)), st));
                }
                Ok(None) => {
                    let msg_stop = json!({ "type": "message_stop" });
                    let payload = format!("event: message_stop\ndata: {msg_stop}\n\n");
                    st.phase = BlockPhase::Finished;
                    return Some((Ok(Bytes::from(payload)), st));
                }
            }
        }
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(header::CONNECTION, "keep-alive")
        .body(Body::from_stream(sse_stream))
        .unwrap()
}

fn extract_anthropic_system(sys: Option<&Value>) -> Option<String> {
    match sys {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
        Some(Value::Array(arr)) => {
            let joined = arr
                .iter()
                .filter_map(|b| {
                    if b.get("type").and_then(Value::as_str) == Some("text") {
                        b.get("text").and_then(Value::as_str)
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join("\n\n");
            (!joined.trim().is_empty()).then_some(joined)
        }
        _ => None,
    }
}

fn parse_anthropic_messages(raw_msgs: &[Value]) -> Result<Vec<ProMessage>, String> {
    if raw_msgs.is_empty() {
        return Err("messages array must not be empty".to_owned());
    }
    let mut out = Vec::new();

    for m in raw_msgs {
        let role_str = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| "Each Anthropic message must contain 'role'".to_owned())?;

        match role_str {
            "user" => {
                let mut user_blocks = Vec::new();
                let mut tool_results = Vec::new();
                match m.get("content") {
                    Some(Value::String(s)) if !s.is_empty() => {
                        user_blocks.push(ContentBlock::Text { text: s.clone() });
                    }
                    Some(Value::Array(arr)) => {
                        for b in arr {
                            match b.get("type").and_then(Value::as_str) {
                                Some("text") => {
                                    if let Some(t) = b.get("text").and_then(Value::as_str)
                                        && !t.is_empty()
                                    {
                                        user_blocks.push(ContentBlock::Text { text: t.to_owned() });
                                    }
                                }
                                Some("image") => {
                                    if let Some(src) = b.get("source") {
                                        if src.get("type").and_then(Value::as_str) == Some("base64")
                                            && let Some(data) =
                                                src.get("data").and_then(Value::as_str)
                                        {
                                            let media = src
                                                .get("media_type")
                                                .and_then(Value::as_str)
                                                .unwrap_or("image/png");
                                            user_blocks.push(ContentBlock::ImageUrl {
                                                url: format!("data:{media};base64,{data}"),
                                                media_type: Some(media.to_owned()),
                                            });
                                        } else if let Some(u) =
                                            src.get("url").and_then(Value::as_str)
                                        {
                                            user_blocks.push(ContentBlock::ImageUrl {
                                                url: u.to_owned(),
                                                media_type: None,
                                            });
                                        }
                                    }
                                }
                                Some("tool_result") => {
                                    let id = b
                                        .get("tool_use_id")
                                        .and_then(Value::as_str)
                                        .unwrap_or_default()
                                        .to_owned();
                                    let content = match b.get("content") {
                                        Some(Value::String(s)) => s.clone(),
                                        Some(Value::Array(items)) => items
                                            .iter()
                                            .filter_map(|i| i.get("text").and_then(Value::as_str))
                                            .collect::<Vec<_>>()
                                            .join("\n"),
                                        _ => String::new(),
                                    };
                                    let is_err =
                                        b.get("is_error").and_then(Value::as_bool).unwrap_or(false);
                                    tool_results.push(ContentBlock::ToolResult {
                                        tool_call_id: id,
                                        content,
                                        is_error: is_err,
                                    });
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
                if !tool_results.is_empty() {
                    out.push(ProMessage {
                        role: Role::Tool,
                        content: tool_results,
                    });
                }
                if !user_blocks.is_empty() {
                    out.push(ProMessage {
                        role: Role::User,
                        content: user_blocks,
                    });
                }
            }
            "assistant" => {
                let mut blocks = Vec::new();
                match m.get("content") {
                    Some(Value::String(s)) if !s.is_empty() => {
                        blocks.push(ContentBlock::Text { text: s.clone() });
                    }
                    Some(Value::Array(arr)) => {
                        for b in arr {
                            match b.get("type").and_then(Value::as_str) {
                                Some("thinking") => {
                                    let t = b
                                        .get("thinking")
                                        .and_then(Value::as_str)
                                        .unwrap_or_default()
                                        .to_owned();
                                    let sig = b
                                        .get("signature")
                                        .and_then(Value::as_str)
                                        .map(ToOwned::to_owned);
                                    blocks.push(ContentBlock::Thinking {
                                        thinking: t,
                                        signature: sig,
                                    });
                                }
                                Some("text") => {
                                    if let Some(t) = b.get("text").and_then(Value::as_str)
                                        && !t.is_empty()
                                    {
                                        blocks.push(ContentBlock::Text { text: t.to_owned() });
                                    }
                                }
                                Some("tool_use") => {
                                    let id = b
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .unwrap_or_default()
                                        .to_owned();
                                    let name = b
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .unwrap_or_default()
                                        .to_owned();
                                    let args = b
                                        .get("input")
                                        .map(Value::to_string)
                                        .unwrap_or_else(|| "{}".to_owned());
                                    if !name.is_empty() {
                                        blocks.push(ContentBlock::ToolCall {
                                            id,
                                            name,
                                            arguments_json: args,
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
                if !blocks.is_empty() {
                    out.push(ProMessage {
                        role: Role::Assistant,
                        content: blocks,
                    });
                }
            }
            other => return Err(format!("Unsupported Anthropic message role: {other}")),
        }
    }

    Ok(out)
}
