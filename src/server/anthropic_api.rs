use std::collections::BTreeMap;
use std::convert::Infallible;
use std::fmt::Write;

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
use crate::engine::{ProTurnInput, ProTurnOptions, spawn_pro_turn_with_options};
use crate::server::{
    AppState, CancelOnDrop, SSE_KEEPALIVE_INTERVAL, extract_caller_key, verify_server_auth,
};
use crate::types::{
    ClientToolChoice, ContentBlock, ProMessage, ProStreamEvent, ProToolDefinition, ProUsage, Role,
    StopReason, ToolCallDelta,
};
use crate::upstream::ToolCallBuilder;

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
    #[serde(default)]
    pub tools: Vec<AnthropicTool>,
    pub tool_choice: Option<Value>,
    /// Pro orchestration controls: parallelism, max_steps, tools_enabled, models, routes, etc.
    #[serde(default)]
    pub pro: Option<ProRequestControls>,
}

#[derive(Deserialize)]
pub struct AnthropicTool {
    #[serde(rename = "type")]
    kind: Option<String>,
    name: String,
    description: Option<String>,
    input_schema: Value,
}

fn parse_tool_choice(value: Option<&Value>) -> Result<ClientToolChoice, String> {
    let Some(value) = value else {
        return Ok(ClientToolChoice::Auto);
    };
    match value.get("type").and_then(Value::as_str) {
        Some("auto") => Ok(ClientToolChoice::Auto),
        Some("none") => Ok(ClientToolChoice::None),
        Some("any") => Ok(ClientToolChoice::Required),
        Some("tool") => value
            .get("name")
            .and_then(Value::as_str)
            .map(|name| ClientToolChoice::Function(name.to_owned()))
            .ok_or_else(|| "Expected tool_choice.name.".to_owned()),
        _ => Err("Expected auto, none, any, or a named tool for tool_choice.".to_owned()),
    }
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
    let client_tools = match req
        .tools
        .into_iter()
        .map(|tool| {
            if let Some(kind) = tool.kind.filter(|kind| kind != "custom") {
                return Err(format!("Unsupported client tool type '{kind}'."));
            }
            Ok(ProToolDefinition {
                name: tool.name,
                description: tool.description,
                parameters: tool.input_schema,
            })
        })
        .collect::<Result<Vec<_>, _>>()
    {
        Ok(tools) => tools,
        Err(err) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", err),
    };
    let client_tool_choice = match parse_tool_choice(req.tool_choice.as_ref()).and_then(|choice| {
        choice.validate(&client_tools)?;
        Ok(choice)
    }) {
        Ok(choice) => choice,
        Err(err) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", err),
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
    let mut rx = spawn_pro_turn_with_options(
        ProTurnInput {
            plan,
            system,
            initial_messages: messages,
            upstream: state.upstream.clone(),
            tool_executor: state.tool_executor.clone(),
            cancel: cancel.clone(),
        },
        ProTurnOptions {
            client_tools,
            client_tool_choice,
            ..ProTurnOptions::default()
        },
    );

    if !is_stream {
        let mut thinking = String::new();
        let mut text = String::new();
        let mut tool_calls: BTreeMap<usize, ToolCallBuilder> = BTreeMap::new();
        let mut final_usage = ProUsage::default();
        let mut stop_reason = StopReason::EndTurn;

        while let Some(ev) = rx.recv().await {
            match ev {
                ProStreamEvent::SummaryDelta(d) | ProStreamEvent::SynthesisReasoningDelta(d) => {
                    thinking.push_str(&d)
                }
                ProStreamEvent::AnswerDelta(d) => text.push_str(&d),
                ProStreamEvent::ToolCallDelta(delta) => {
                    tool_calls.entry(delta.index).or_default().push(&delta)
                }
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
        if !text.is_empty() || tool_calls.is_empty() {
            content_blocks.push(json!({ "type": "text", "text": text }));
        }
        for call in tool_calls.into_values().filter_map(ToolCallBuilder::finish) {
            let input = match serde_json::from_str::<serde_json::Map<String, Value>>(
                &call.arguments_json,
            ) {
                Ok(input) => input,
                Err(_) if stop_reason == StopReason::MaxTokens => continue,
                Err(err) => {
                    return anthropic_error(
                        StatusCode::BAD_GATEWAY,
                        "api_error",
                        format!("Invalid JSON arguments for '{}': {err}", call.name),
                    );
                }
            };
            content_blocks.push(json!({
                "type": "tool_use",
                "id": call.id,
                "name": call.name,
                "input": input
            }));
        }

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

    struct AnthropicSseState {
        rx: tokio::sync::mpsc::UnboundedReceiver<ProStreamEvent>,
        _guard: CancelOnDrop,
        sent_message_start: bool,
        finished: bool,
        blocks: AnthropicBlockStream,
        msg_id: String,
        model: String,
    }

    let init_state = AnthropicSseState {
        rx,
        _guard: CancelOnDrop(cancel),
        sent_message_start: false,
        finished: false,
        blocks: AnthropicBlockStream::default(),
        msg_id,
        model: response_model,
    };

    let sse_stream = futures_util::stream::unfold(init_state, |mut st| async move {
        if st.finished {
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
                Ok(Some(ProStreamEvent::Done { stop_reason, usage })) => {
                    let mut payload = String::new();
                    st.blocks.finish(&mut payload);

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
                    st.finished = true;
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
                    st.finished = true;
                    return Some((Ok(Bytes::from(payload)), st));
                }
                Ok(Some(event)) => {
                    let mut payload = String::new();
                    st.blocks.push(event, &mut payload);
                    if !payload.is_empty() {
                        return Some((Ok(Bytes::from(payload)), st));
                    }
                }
                Ok(None) => {
                    let msg_stop = json!({ "type": "message_stop" });
                    let payload = format!("event: message_stop\ndata: {msg_stop}\n\n");
                    st.finished = true;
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    Thinking,
    Text,
    Tool(usize),
}

#[derive(Default)]
struct AnthropicBlockStream {
    open: Option<(usize, BlockKind)>,
    next_index: usize,
    pending_tools: BTreeMap<usize, ToolCallBuilder>,
    trailing_text: String,
}

impl AnthropicBlockStream {
    fn push(&mut self, event: ProStreamEvent, out: &mut String) {
        match event {
            ProStreamEvent::SummaryDelta(text) | ProStreamEvent::SynthesisReasoningDelta(text) => {
                if self
                    .open
                    .is_none_or(|(_, kind)| kind == BlockKind::Thinking)
                {
                    let index = self.open(
                        BlockKind::Thinking,
                        json!({ "type": "thinking", "thinking": "" }),
                        out,
                    );
                    append_block_delta(
                        out,
                        index,
                        json!({ "type": "thinking_delta", "thinking": text }),
                    );
                }
            }
            ProStreamEvent::AnswerDelta(text) => {
                if matches!(self.open, Some((_, BlockKind::Tool(_)))) {
                    self.trailing_text.push_str(&text);
                } else {
                    self.push_text(&text, out);
                }
            }
            ProStreamEvent::ToolCallDelta(delta) => self.push_tool(delta, out),
            _ => {}
        }
    }

    fn push_text(&mut self, text: &str, out: &mut String) {
        let index = self.open(BlockKind::Text, json!({"type": "text", "text": ""}), out);
        append_block_delta(out, index, json!({ "type": "text_delta", "text": text }));
    }

    fn push_tool(&mut self, delta: ToolCallDelta, out: &mut String) {
        if let Some((index, BlockKind::Tool(call_index))) = self.open
            && call_index == delta.index
        {
            append_tool_arguments(out, index, &delta.arguments);
            return;
        }

        self.pending_tools
            .entry(delta.index)
            .or_default()
            .push(&delta);
        if matches!(self.open, Some((_, BlockKind::Tool(_)))) {
            // Anthropic 依次完成每个内容块，交错的工具调用等待当前块结束。
            return;
        }
        if let Some((&index, call)) = self.pending_tools.first_key_value()
            && call.id.is_some()
            && !call.name.is_empty()
            && !call.arguments.is_empty()
            && let Some(call) = self.pending_tools.remove(&index)
        {
            self.open_tool(index, call, out);
        }
    }

    fn open_tool(&mut self, call_index: usize, call: ToolCallBuilder, out: &mut String) {
        if let Some(id) = call.id
            && !call.name.is_empty()
        {
            let index = self.open(
                BlockKind::Tool(call_index),
                json!({
                    "type": "tool_use",
                    "id": id,
                    "name": call.name,
                    "input": {}
                }),
                out,
            );
            append_tool_arguments(out, index, &call.arguments);
        }
    }

    fn open(&mut self, kind: BlockKind, block: Value, out: &mut String) -> usize {
        if let Some((index, current)) = self.open
            && kind == current
        {
            return index;
        }
        self.close(out);
        let index = self.next_index;
        self.next_index += 1;
        self.open = Some((index, kind));
        write_sse(
            out,
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": index,
                "content_block": block
            }),
        );
        index
    }

    fn close(&mut self, out: &mut String) {
        if let Some((index, kind)) = self.open.take() {
            if kind == BlockKind::Thinking {
                append_block_delta(
                    out,
                    index,
                    json!({ "type": "signature_delta", "signature": "" }),
                );
            }
            write_sse(
                out,
                "content_block_stop",
                json!({ "type": "content_block_stop", "index": index }),
            );
        }
    }

    fn finish(&mut self, out: &mut String) {
        self.close(out);
        for (index, call) in std::mem::take(&mut self.pending_tools) {
            self.open_tool(index, call, out);
        }
        let text = std::mem::take(&mut self.trailing_text);
        if !text.is_empty() {
            self.push_text(&text, out);
        }
        self.close(out);
    }
}

fn write_sse(out: &mut String, event: &str, body: Value) {
    let _ = write!(out, "event: {event}\ndata: {body}\n\n");
}

fn append_block_delta(out: &mut String, index: usize, delta: Value) {
    write_sse(
        out,
        "content_block_delta",
        json!({
            "type": "content_block_delta",
            "index": index,
            "delta": delta
        }),
    );
}

fn append_tool_arguments(out: &mut String, index: usize, arguments: &str) {
    if !arguments.is_empty() {
        append_block_delta(
            out,
            index,
            json!({ "type": "input_json_delta", "partial_json": arguments }),
        );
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
