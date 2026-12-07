use std::convert::Infallible;
use std::time::{SystemTime, UNIX_EPOCH};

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
pub struct OpenAiChatRequest {
    pub model: String,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<OpenAiStreamOptions>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Pro orchestration controls: parallelism, max_steps, tools_enabled, models, routes, etc.
    #[serde(default)]
    pub pro: Option<ProRequestControls>,
}

#[derive(Deserialize)]
pub struct OpenAiStreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

fn openai_error(status: StatusCode, message: impl Into<String>, err_type: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type
            }
        })),
    )
        .into_response()
}

pub async fn list_models(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let caller_key = extract_caller_key(&headers);
    if verify_server_auth(&state.config, caller_key.as_deref()).is_err() {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "Invalid API key",
            "authentication_error",
        );
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let mut data = vec![
        json!({
            "id": "deepseek-reasoner:pro",
            "object": "model",
            "created": now,
            "owned_by": "pro-api"
        }),
        json!({
            "id": "anthropic:claude-sonnet-4-5:pro",
            "object": "model",
            "created": now,
            "owned_by": "pro-api"
        }),
        json!({
            "id": "openai:gpt-5.4:pro",
            "object": "model",
            "created": now,
            "owned_by": "pro-api"
        }),
    ];

    if let Some(pool) = state.config.default_models.as_deref() {
        for m in pool.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            data.push(json!({
                "id": format!("{m}:pro"),
                "object": "model",
                "created": now,
                "owned_by": "pro-api"
            }));
        }
    }

    Json(json!({
        "object": "list",
        "data": data
    }))
    .into_response()
}

pub async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<OpenAiChatRequest>,
) -> Response {
    let caller_key = extract_caller_key(&headers);
    if verify_server_auth(&state.config, caller_key.as_deref()).is_err() {
        return openai_error(
            StatusCode::UNAUTHORIZED,
            "Invalid API key",
            "authentication_error",
        );
    }

    let (system, messages) = match parse_openai_messages(&req.messages) {
        Ok(v) => v,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, e, "invalid_request_error"),
    };

    let max_tokens = req.max_completion_tokens.or(req.max_tokens);
    let plan_res = if state.config.allow_custom_base_url {
        let cfg = state.config.clone();
        let model = req.model.clone();
        let ck = caller_key.clone();
        let hdrs = headers.clone();
        let pro = req.pro;
        let temp = req.temperature;
        let effort = req.reasoning_effort;
        tokio::task::spawn_blocking(move || {
            cfg.resolve_turn_plan(
                &model,
                ck.as_deref(),
                Some(&hdrs),
                pro,
                temp,
                max_tokens,
                effort,
                None,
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
            max_tokens,
            req.reasoning_effort,
            None,
        )
    };
    let plan = match plan_res {
        Ok(p) => p,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, e, "invalid_request_error"),
    };

    let response_model = req.model.clone();
    let is_stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .and_then(|s| s.include_usage)
        .unwrap_or(true);

    let cancel = CancellationToken::new();
    let mut rx = spawn_pro_turn(ProTurnInput {
        plan,
        system,
        initial_messages: messages,
        upstream: state.upstream.clone(),
        tool_executor: state.tool_executor.clone(),
        cancel: cancel.clone(),
    });

    let completion_id = format!("chatcmpl-pro-{}", Uuid::new_v4().simple());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    if !is_stream {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut final_usage = ProUsage::default();
        let mut stop_reason = StopReason::EndTurn;

        while let Some(ev) = rx.recv().await {
            match ev {
                ProStreamEvent::SummaryDelta(d) => reasoning.push_str(&d),
                ProStreamEvent::AnswerDelta(d) => content.push_str(&d),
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
                    return openai_error(StatusCode::BAD_GATEWAY, err, "upstream_error");
                }
            }
        }

        let mut msg_obj = json!({
            "role": "assistant",
            "content": content,
        });
        if !reasoning.is_empty() {
            msg_obj["reasoning_content"] = Value::String(reasoning);
        }

        return Json(json!({
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": response_model,
            "choices": [{
                "index": 0,
                "message": msg_obj,
                "finish_reason": stop_reason.as_openai_str()
            }],
            "usage": format_openai_usage(&final_usage)
        }))
        .into_response();
    }

    let guard = CancelOnDrop(cancel);
    let sse_stream = futures_util::stream::unfold(
        (
            rx,
            guard,
            false,
            false,
            completion_id,
            response_model,
            created,
            include_usage,
        ),
        |(mut rx, guard, sent_role, finished, id, model, created, include_usage)| async move {
            if finished {
                return None;
            }
            if !sent_role {
                let role_chunk = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant" },
                        "finish_reason": Value::Null
                    }]
                });
                let frame = format!("data: {role_chunk}\n\n");
                return Some((
                    Ok::<Bytes, Infallible>(Bytes::from(frame)),
                    (rx, guard, true, false, id, model, created, include_usage),
                ));
            }

            let keepalive_deadline = tokio::time::Instant::now() + SSE_KEEPALIVE_INTERVAL;
            loop {
                match tokio::time::timeout_at(keepalive_deadline, rx.recv()).await {
                    Err(_) => {
                        return Some((
                            Ok(Bytes::from_static(b": keep-alive\n\n")),
                            (rx, guard, true, false, id, model, created, include_usage),
                        ));
                    }
                    Ok(Some(ProStreamEvent::SummaryDelta(delta))) => {
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": { "reasoning_content": delta },
                                "finish_reason": Value::Null
                            }]
                        });
                        let frame = format!("data: {chunk}\n\n");
                        return Some((
                            Ok(Bytes::from(frame)),
                            (rx, guard, true, false, id, model, created, include_usage),
                        ));
                    }
                    Ok(Some(ProStreamEvent::AnswerDelta(delta))) => {
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": delta },
                                "finish_reason": Value::Null
                            }]
                        });
                        let frame = format!("data: {chunk}\n\n");
                        return Some((
                            Ok(Bytes::from(frame)),
                            (rx, guard, true, false, id, model, created, include_usage),
                        ));
                    }
                    Ok(Some(ProStreamEvent::Usage(_))) => continue,
                    Ok(Some(ProStreamEvent::Done { stop_reason, usage })) => {
                        let finish_chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": stop_reason.as_openai_str()
                            }]
                        });
                        let mut payload = format!("data: {finish_chunk}\n\n");
                        if include_usage {
                            let usage_chunk = json!({
                                "id": id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [],
                                "usage": format_openai_usage(&usage)
                            });
                            payload.push_str(&format!("data: {usage_chunk}\n\n"));
                        }
                        payload.push_str("data: [DONE]\n\n");
                        return Some((
                            Ok(Bytes::from(payload)),
                            (rx, guard, true, true, id, model, created, include_usage),
                        ));
                    }
                    Ok(Some(ProStreamEvent::Error(err))) => {
                        let err_chunk = json!({
                            "error": {
                                "message": err,
                                "type": "upstream_error"
                            }
                        });
                        let payload = format!("data: {err_chunk}\n\ndata: [DONE]\n\n");
                        return Some((
                            Ok(Bytes::from(payload)),
                            (rx, guard, true, true, id, model, created, include_usage),
                        ));
                    }
                    Ok(None) => {
                        return Some((
                            Ok(Bytes::from_static(b"data: [DONE]\n\n")),
                            (rx, guard, true, true, id, model, created, include_usage),
                        ));
                    }
                }
            }
        },
    );

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(header::CONNECTION, "keep-alive")
        .body(Body::from_stream(sse_stream))
        .unwrap()
}

fn format_openai_usage(usage: &ProUsage) -> Value {
    let mut obj = json!({
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens()
    });
    if usage.reasoning_tokens > 0 {
        obj["completion_tokens_details"] = json!({
            "reasoning_tokens": usage.reasoning_tokens
        });
    }
    if usage.cache_read_input_tokens > 0 {
        obj["prompt_tokens_details"] = json!({
            "cached_tokens": usage.cache_read_input_tokens
        });
    }
    obj
}

fn parse_openai_messages(raw_msgs: &[Value]) -> Result<(Option<String>, Vec<ProMessage>), String> {
    if raw_msgs.is_empty() {
        return Err("messages array must not be empty".to_owned());
    }
    let mut system_parts = Vec::new();
    let mut out = Vec::new();

    for m in raw_msgs {
        let role_str = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| "Each message must contain a string 'role'".to_owned())?;

        match role_str {
            "system" | "developer" => {
                let text = extract_openai_text_content(m.get("content"));
                if !text.trim().is_empty() {
                    system_parts.push(text);
                }
            }
            "user" => {
                let blocks = extract_openai_content_blocks(m.get("content"));
                if !blocks.is_empty() {
                    out.push(ProMessage {
                        role: Role::User,
                        content: blocks,
                    });
                }
            }
            "assistant" => {
                let mut blocks = Vec::new();
                if let Some(rc) = m.get("reasoning_content").and_then(Value::as_str)
                    && !rc.is_empty()
                {
                    blocks.push(ContentBlock::Thinking {
                        thinking: rc.to_owned(),
                        signature: None,
                    });
                }
                blocks.extend(extract_openai_content_blocks(m.get("content")));
                if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let id = tc
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or("call_0")
                            .to_owned();
                        if let Some(f) = tc.get("function") {
                            let name = f
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned();
                            let args = f
                                .get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or("{}")
                                .to_owned();
                            if !name.is_empty() {
                                blocks.push(ContentBlock::ToolCall {
                                    id,
                                    name,
                                    arguments_json: args,
                                });
                            }
                        }
                    }
                }
                if !blocks.is_empty() {
                    out.push(ProMessage {
                        role: Role::Assistant,
                        content: blocks,
                    });
                }
            }
            "tool" => {
                let tool_call_id = m
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("call_0")
                    .to_owned();
                let content = extract_openai_text_content(m.get("content"));
                out.push(ProMessage {
                    role: Role::Tool,
                    content: vec![ContentBlock::ToolResult {
                        tool_call_id,
                        content,
                        is_error: false,
                    }],
                });
            }
            other => return Err(format!("Unsupported OpenAI message role: {other}")),
        }
    }

    let system = (!system_parts.is_empty()).then(|| system_parts.join("\n\n"));
    Ok((system, out))
}

fn extract_openai_text_content(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(Value::as_str) == Some("text") {
                    p.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn extract_openai_content_blocks(val: Option<&Value>) -> Vec<ContentBlock> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => {
            vec![ContentBlock::Text { text: s.clone() }]
        }
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|p| match p.get("type").and_then(Value::as_str) {
                Some("text") => p
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(|s| ContentBlock::Text { text: s.to_owned() }),
                Some("image_url") => p
                    .get("image_url")
                    .and_then(|iu| iu.get("url"))
                    .and_then(Value::as_str)
                    .map(|u| ContentBlock::ImageUrl {
                        url: u.to_owned(),
                        media_type: None,
                    }),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}
