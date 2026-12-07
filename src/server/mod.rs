pub mod anthropic_api;
pub mod openai_api;

use std::sync::Arc;
use std::time::Duration;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    routing::{get, post},
};
use serde_json::json;

use crate::config::ServerConfig;
use crate::tools::{NoopToolExecutor, PythonToolExecutor, SharedToolExecutor};
use crate::upstream::{HttpUpstreamClient, UpstreamClient};

pub const MAX_REQUEST_BODY_BYTES: usize = 16 * 1024 * 1024;
pub const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

#[derive(Clone)]
pub struct AppState {
    pub config: Arc<ServerConfig>,
    pub upstream: Arc<dyn UpstreamClient>,
    pub tool_executor: SharedToolExecutor,
}

impl AppState {
    pub fn from_config(config: ServerConfig) -> Self {
        let tool_executor: SharedToolExecutor = if config.enable_python_tool {
            Arc::new(PythonToolExecutor::default())
        } else {
            Arc::new(NoopToolExecutor)
        };
        Self {
            config: Arc::new(config),
            upstream: Arc::new(HttpUpstreamClient::new()),
            tool_executor,
        }
    }

    pub fn with_custom_backends(
        config: ServerConfig,
        upstream: Arc<dyn UpstreamClient>,
        tool_executor: SharedToolExecutor,
    ) -> Self {
        Self {
            config: Arc::new(config),
            upstream,
            tool_executor,
        }
    }
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(healthz))
        .route("/v1/models", get(openai_api::list_models))
        .route("/models", get(openai_api::list_models))
        .route("/v1/chat/completions", post(openai_api::chat_completions))
        .route("/chat/completions", post(openai_api::chat_completions))
        .route("/v1/messages", post(anthropic_api::messages_endpoint))
        .route("/messages", post(anthropic_api::messages_endpoint))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))
        .with_state(state)
}

async fn healthz(State(state): State<AppState>) -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "service": "pro-api",
        "version": env!("CARGO_PKG_VERSION"),
        "policies": ["best_of_n", "fixed_peer", "adaptive"],
        "default_parallelism": state.config.default_parallelism,
        "default_max_steps": state.config.default_max_steps,
        "default_tools_enabled": state.config.default_tools_enabled,
        "python_tool_enabled": state.config.enable_python_tool,
    }))
}

pub fn extract_caller_key(headers: &HeaderMap) -> Option<String> {
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        let trimmed = auth.trim();
        let token = trimmed
            .strip_prefix("Bearer ")
            .or_else(|| trimmed.strip_prefix("bearer "))
            .unwrap_or(trimmed)
            .trim();
        if !token.is_empty() {
            return Some(token.to_owned());
        }
    }
    if let Some(x_key) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        let trimmed = x_key.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    None
}

pub fn extract_upstream_api_key(headers: &HeaderMap) -> Option<String> {
    headers
        .get("x-upstream-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn verify_server_auth(
    config: &ServerConfig,
    caller_key: Option<&str>,
) -> Result<(), StatusCode> {
    let Some(expected) = config.server_api_key.as_deref().filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    match caller_key {
        Some(actual) if constant_time_eq(actual.as_bytes(), expected.as_bytes()) => Ok(()),
        _ => Err(StatusCode::UNAUTHORIZED),
    }
}

/// Automatically cancels the running Pro turn if the downstream HTTP SSE stream is dropped by the client.
pub struct CancelOnDrop(pub tokio_util::sync::CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}
