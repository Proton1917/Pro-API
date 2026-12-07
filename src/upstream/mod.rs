pub mod anthropic;
pub mod openai;

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::config::ResolvedEndpoint;
use crate::types::{
    ContentBlock, ProMessage, ProToolDefinition, ProUsage, StopReason, UpstreamProtocol,
};

#[derive(Clone, Debug)]
pub struct ModelCallParams {
    pub endpoint: ResolvedEndpoint,
    pub system: Option<String>,
    pub messages: Vec<ProMessage>,
    pub tools: Vec<ProToolDefinition>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
    pub reasoning_effort: Option<String>,
    pub anthropic_thinking_budget: Option<u32>,
}

#[derive(Clone, Debug)]
pub enum UpstreamDelta {
    Reasoning(String),
    Text(String),
}

#[derive(Clone, Debug)]
pub struct StepCompletion {
    pub assistant_message: ProMessage,
    pub final_text: String,
    pub tool_calls: Vec<ToolCallItem>,
    pub stop_reason: StopReason,
    pub usage: ProUsage,
}

#[derive(Clone, Debug)]
pub struct ToolCallItem {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

#[async_trait]
pub trait UpstreamClient: Send + Sync {
    async fn stream_step(
        &self,
        params: ModelCallParams,
        delta_tx: mpsc::UnboundedSender<UpstreamDelta>,
        cancel: CancellationToken,
    ) -> Result<StepCompletion, String>;

    async fn generate_text(
        &self,
        endpoint: ResolvedEndpoint,
        prompt: String,
        max_tokens: u32,
        cancel: CancellationToken,
    ) -> Result<(String, ProUsage), String>;
}

#[derive(Clone)]
pub struct HttpUpstreamClient {
    http: reqwest::Client,
}

impl HttpUpstreamClient {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(20))
            .pool_idle_timeout(std::time::Duration::from_secs(90))
            .build()
            .expect("reqwest client initialization");
        Self { http }
    }

    pub fn client(&self) -> &reqwest::Client {
        &self.http
    }
}

impl Default for HttpUpstreamClient {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl UpstreamClient for HttpUpstreamClient {
    async fn stream_step(
        &self,
        params: ModelCallParams,
        delta_tx: mpsc::UnboundedSender<UpstreamDelta>,
        cancel: CancellationToken,
    ) -> Result<StepCompletion, String> {
        match params.endpoint.protocol {
            UpstreamProtocol::Anthropic => {
                anthropic::stream_anthropic_step(&self.http, params, delta_tx, cancel).await
            }
            UpstreamProtocol::OpenAi | UpstreamProtocol::Auto => {
                openai::stream_openai_step(&self.http, params, delta_tx, cancel).await
            }
        }
    }

    async fn generate_text(
        &self,
        endpoint: ResolvedEndpoint,
        prompt: String,
        max_tokens: u32,
        cancel: CancellationToken,
    ) -> Result<(String, ProUsage), String> {
        match endpoint.protocol {
            UpstreamProtocol::Anthropic => {
                anthropic::generate_anthropic_text(&self.http, endpoint, prompt, max_tokens, cancel)
                    .await
            }
            UpstreamProtocol::OpenAi | UpstreamProtocol::Auto => {
                openai::generate_openai_text(&self.http, endpoint, prompt, max_tokens, cancel).await
            }
        }
    }
}

/// Incremental SSE event parser over arbitrary byte chunks.
#[derive(Default)]
pub struct SseParser {
    buffer: Vec<u8>,
    event_type: Option<String>,
    data_lines: Vec<String>,
}

#[derive(Debug)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

impl SseParser {
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        self.buffer.extend_from_slice(chunk);
        let mut out = Vec::new();

        while let Some(nl_pos) = self.buffer.iter().position(|&b| b == b'\n') {
            let mut line_bytes: Vec<u8> = self.buffer.drain(..=nl_pos).collect();
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }

            if line_bytes.is_empty() {
                if !self.data_lines.is_empty() {
                    out.push(SseEvent {
                        event: self.event_type.take(),
                        data: std::mem::take(&mut self.data_lines).join("\n"),
                    });
                } else {
                    self.event_type = None;
                }
                continue;
            }

            let line = String::from_utf8_lossy(&line_bytes);
            if line.starts_with(':') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("event:") {
                self.event_type = Some(rest.trim().to_owned());
            } else if let Some(rest) = line.strip_prefix("data:") {
                let payload = rest.strip_prefix(' ').unwrap_or(rest);
                self.data_lines.push(payload.to_owned());
            }
        }

        out
    }

    pub fn finish(&mut self) -> Option<SseEvent> {
        if !self.buffer.is_empty() {
            let line = String::from_utf8_lossy(&self.buffer);
            if let Some(rest) = line.trim_end_matches('\r').strip_prefix("data:") {
                let payload = rest.strip_prefix(' ').unwrap_or(rest);
                self.data_lines.push(payload.to_owned());
            }
            self.buffer.clear();
        }
        if !self.data_lines.is_empty() {
            Some(SseEvent {
                event: self.event_type.take(),
                data: std::mem::take(&mut self.data_lines).join("\n"),
            })
        } else {
            None
        }
    }
}

pub fn build_assistant_history_message(
    reasoning: String,
    signature: Option<String>,
    text: String,
    tool_calls: &[ToolCallItem],
) -> ProMessage {
    let mut content = Vec::new();
    if !reasoning.is_empty() || signature.is_some() {
        content.push(ContentBlock::Thinking {
            thinking: reasoning,
            signature,
        });
    }
    if !text.is_empty() {
        content.push(ContentBlock::Text { text });
    }
    for tc in tool_calls {
        content.push(ContentBlock::ToolCall {
            id: tc.id.clone(),
            name: tc.name.clone(),
            arguments_json: tc.arguments_json.clone(),
        });
    }
    ProMessage {
        role: crate::types::Role::Assistant,
        content,
    }
}
