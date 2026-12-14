use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpstreamProtocol {
    Auto,
    OpenAi,
    Anthropic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptLocale {
    Zh,
    En,
}

impl PromptLocale {
    /// Detect prompt language from the user question: Chinese when CJK characters are present, otherwise English.
    pub fn detect(text: &str) -> Self {
        if text.chars().any(is_cjk_char) {
            PromptLocale::Zh
        } else {
            PromptLocale::En
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "zh" | "zh-cn" | "zh-hans" | "zh-tw" | "zh-hant" | "cn" | "chinese" => {
                Some(PromptLocale::Zh)
            }
            "en" | "en-us" | "en-gb" | "english" => Some(PromptLocale::En),
            _ => None,
        }
    }
}

fn is_cjk_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3000..=0x303F
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2EBEF
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        signature: Option<String>,
    },
    ImageUrl {
        url: String,
        media_type: Option<String>,
    },
    ToolCall {
        id: String,
        name: String,
        arguments_json: String,
    },
    ToolResult {
        tool_call_id: String,
        content: String,
        is_error: bool,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProMessage {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

impl ProMessage {
    pub fn user_text(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![ContentBlock::Text { text: text.into() }],
        }
    }

    pub fn text_joined(&self) -> String {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::Text { text } => {
                    let t = text.trim();
                    (!t.is_empty()).then_some(t)
                }
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProToolDefinition {
    pub name: String,
    pub description: Option<String>,
    #[serde(default = "empty_tool_parameters")]
    pub parameters: Value,
}

fn empty_tool_parameters() -> Value {
    serde_json::json!({"type": "object", "properties": {}})
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ClientToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Function(String),
}

impl ClientToolChoice {
    pub fn validate(&self, tools: &[ProToolDefinition]) -> Result<(), String> {
        match self {
            Self::Required if tools.is_empty() => {
                Err("Required tool choice needs at least one function definition.".to_owned())
            }
            Self::Function(name) if !tools.iter().any(|tool| &tool.name == name) => Err(format!(
                "Tool choice refers to an undeclared function '{name}'."
            )),
            _ => Ok(()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCallDelta {
    /// 同一轮中函数调用的从零开始的序号。
    pub index: usize,
    /// 上游分配的调用 ID，后续参数增量可省略。
    pub id: Option<String>,
    /// 函数名称或名称增量。
    pub name: Option<String>,
    /// 按原顺序传输的 JSON 字符串片段。
    pub arguments: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cache_read_input_tokens: u64,
    pub cache_creation_input_tokens: u64,
}

impl ProUsage {
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }

    pub fn merge(&mut self, other: ProUsage) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
        self.reasoning_tokens += other.reasoning_tokens;
        self.cache_read_input_tokens += other.cache_read_input_tokens;
        self.cache_creation_input_tokens += other.cache_creation_input_tokens;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    EndTurn,
    ToolCalls,
    MaxTokens,
    Error,
}

impl StopReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            StopReason::EndTurn => "stop",
            StopReason::ToolCalls => "tool_calls",
            StopReason::MaxTokens => "length",
            StopReason::Error => "stop",
        }
    }

    pub fn as_anthropic_str(self) -> &'static str {
        match self {
            StopReason::EndTurn => "end_turn",
            StopReason::ToolCalls => "tool_use",
            StopReason::MaxTokens => "max_tokens",
            StopReason::Error => "end_turn",
        }
    }
}

/// Output stream events emitted by `ProEngine` to either OpenAI or Anthropic formatters, or library callers.
#[derive(Clone, Debug)]
pub enum ProStreamEvent {
    SummaryDelta(String),
    SynthesisReasoningDelta(String),
    AnswerDelta(String),
    ToolCallDelta(ToolCallDelta),
    Usage(ProUsage),
    Done {
        stop_reason: StopReason,
        usage: ProUsage,
    },
    Error(String),
}
