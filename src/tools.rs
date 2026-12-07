use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::process::Command;
use tokio::sync::{Mutex, watch};
use tokio_util::sync::CancellationToken;

use crate::types::{ProToolDefinition, PromptLocale};

#[async_trait]
pub trait ToolExecutor: Send + Sync {
    fn definitions(&self) -> Vec<ProToolDefinition>;

    async fn execute(
        &self,
        tool_name: &str,
        args: Value,
        cancel: CancellationToken,
    ) -> Result<String, String>;
}

pub struct NoopToolExecutor;

#[async_trait]
impl ToolExecutor for NoopToolExecutor {
    fn definitions(&self) -> Vec<ProToolDefinition> {
        Vec::new()
    }

    async fn execute(
        &self,
        tool_name: &str,
        _args: Value,
        _cancel: CancellationToken,
    ) -> Result<String, String> {
        Err(format!("Unknown external tool: {tool_name}"))
    }
}

/// Optional local Python sandbox verifier (`--enable-python-tool`).
pub struct PythonToolExecutor {
    pub timeout: Duration,
    pub python_bin: String,
}

impl Default for PythonToolExecutor {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(15),
            python_bin: "python3".to_owned(),
        }
    }
}

#[async_trait]
impl ToolExecutor for PythonToolExecutor {
    fn definitions(&self) -> Vec<ProToolDefinition> {
        vec![ProToolDefinition {
            name: "python_execute".to_owned(),
            description: Some(
                "Execute a short self-contained Python 3 script to numerically verify formulas, search counterexamples, or check edge cases. Print results to stdout."
                    .to_owned(),
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python 3 source code to run"
                    }
                },
                "required": ["code"]
            }),
        }]
    }

    async fn execute(
        &self,
        tool_name: &str,
        args: Value,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        if tool_name != "python_execute" {
            return Err(format!("Unsupported tool: {tool_name}"));
        }
        let code = args
            .get("code")
            .and_then(Value::as_str)
            .ok_or_else(|| "Missing 'code' string parameter".to_owned())?;

        let child = Command::new(&self.python_bin)
            .arg("-I")
            .arg("-c")
            .arg(code)
            .kill_on_drop(true)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to spawn {}: {e}", self.python_bin))?;

        let wait_fut = async {
            let out = child
                .wait_with_output()
                .await
                .map_err(|e| format!("Python process failed: {e}"))?;
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let mut combined = String::new();
            if !stdout.trim().is_empty() {
                combined.push_str(stdout.trim());
            }
            if !stderr.trim().is_empty() {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(stderr.trim());
            }
            if !out.status.success() {
                return Err(if combined.is_empty() {
                    format!("Python exited with status {}", out.status)
                } else {
                    combined
                });
            }
            Ok(if combined.is_empty() {
                "(no output)".to_owned()
            } else {
                combined
            })
        };

        tokio::select! {
            _ = cancel.cancelled() => Err("Cancelled".to_owned()),
            res = tokio::time::timeout(self.timeout, wait_fut) => {
                match res {
                    Ok(inner) => inner,
                    Err(_) => Err(format!("Python execution timed out after {}s", self.timeout.as_secs())),
                }
            }
        }
    }
}

struct InflightEntry {
    waiter_count: usize,
    flight_cancel: CancellationToken,
    rx: watch::Receiver<Option<Result<String, String>>>,
}

/// Reference-counted singleflight coordinator: an in-flight tool only aborts if ALL awaiting routes abort or the outer turn aborts.
#[derive(Default)]
pub struct SingleflightTools {
    entries: Mutex<HashMap<String, InflightEntry>>,
}

impl SingleflightTools {
    pub async fn register_leader(
        &self,
        dedup_key: &str,
        outer_cancel: &CancellationToken,
    ) -> (
        CancellationToken,
        watch::Sender<Option<Result<String, String>>>,
    ) {
        let flight_cancel = outer_cancel.child_token();
        let (tx, rx) = watch::channel(None);
        let mut guard = self.entries.lock().await;
        guard.insert(
            dedup_key.to_owned(),
            InflightEntry {
                waiter_count: 1,
                flight_cancel: flight_cancel.clone(),
                rx,
            },
        );
        (flight_cancel, tx)
    }

    pub async fn subscribe_waiter(
        &self,
        dedup_key: &str,
    ) -> Option<watch::Receiver<Option<Result<String, String>>>> {
        let mut guard = self.entries.lock().await;
        let entry = guard.get_mut(dedup_key)?;
        entry.waiter_count += 1;
        Some(entry.rx.clone())
    }

    pub async fn release_waiter(&self, dedup_key: &str) {
        let mut guard = self.entries.lock().await;
        if let Some(entry) = guard.get_mut(dedup_key) {
            entry.waiter_count = entry.waiter_count.saturating_sub(1);
            if entry.waiter_count == 0 {
                entry.flight_cancel.cancel();
            }
        }
    }

    pub async fn finish_leader(&self, dedup_key: &str) {
        let mut guard = self.entries.lock().await;
        guard.remove(dedup_key);
    }
}

pub fn canonicalize_json_str(raw: &str) -> (Value, String) {
    let parsed = serde_json::from_str::<Value>(raw).unwrap_or_else(|_| json!({ "_raw": raw }));
    let canonical = stable_stringify(&parsed);
    (parsed, canonical)
}

pub fn stable_stringify(value: &Value) -> String {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
            serde_json::to_string(value).unwrap_or_else(|_| "null".to_owned())
        }
        Value::Array(items) => {
            let joined = items
                .iter()
                .map(stable_stringify)
                .collect::<Vec<_>>()
                .join(",");
            format!("[{joined}]")
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let joined = keys
                .into_iter()
                .map(|k| {
                    let key_json = serde_json::to_string(k).unwrap_or_default();
                    let val_json = stable_stringify(&map[k]);
                    format!("{key_json}:{val_json}")
                })
                .collect::<Vec<_>>()
                .join(",");
            format!("{{{joined}}}")
        }
    }
}

pub fn summarize_tool_args(args: &Value) -> String {
    if let Some(obj) = args.as_object() {
        if let Some(code) = obj.get("code").and_then(Value::as_str) {
            let collapsed = code.split_whitespace().collect::<Vec<_>>().join(" ");
            return collapsed.chars().take(80).collect();
        }
        if let Some(q) = obj.get("query").and_then(Value::as_str) {
            return q.chars().take(80).collect();
        }
    }
    stable_stringify(args).chars().take(80).collect()
}

pub fn coordinator_builtin_tools(
    total_routes: usize,
    communication_enabled: bool,
    tools_comm_mode: bool,
    locale: PromptLocale,
) -> Vec<ProToolDefinition> {
    let mut defs = Vec::new();
    let route_labels: Vec<String> = (0..total_routes)
        .map(|i| crate::scanner::RouteId(i).label(total_routes))
        .collect();

    if communication_enabled && total_routes > 1 {
        let (check_desc, route_param_desc) = match locale {
            PromptLocale::Zh => (
                "查看各路公共近况栏、读取本路收件箱中的同伴消息，并查看共享工具验算结果。",
                "可选：仅查看指定路线",
            ),
            PromptLocale::En => (
                "Inspect the shared status board across routes, read unread peer messages in your inbox, and view shared verification tool results.",
                "Optional: inspect only the specified route",
            ),
        };
        defs.push(ProToolDefinition {
            name: "check_peers".to_owned(),
            description: Some(check_desc.to_owned()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "route": {
                        "type": "string",
                        "enum": route_labels,
                        "description": route_param_desc
                    }
                }
            }),
        });

        if tools_comm_mode {
            let mut to_enum = route_labels.clone();
            to_enum.push("all".to_owned());
            let (status_desc, send_desc) = match locale {
                PromptLocale::Zh => (
                    "更新当前路线的研究方向与已核查条件。",
                    "向其他推理路线发送具体的反例、核查问题或依据。",
                ),
                PromptLocale::En => (
                    "Post your current approach and verified conditions to the shared status board.",
                    "Send a concrete counterexample, verification question, or piece of evidence to other exploration routes.",
                ),
            };
            defs.push(ProToolDefinition {
                name: "update_peer_status".to_owned(),
                description: Some(status_desc.to_owned()),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "text": { "type": "string" }
                    },
                    "required": ["text"]
                }),
            });
            defs.push(ProToolDefinition {
                name: "send_peer_message".to_owned(),
                description: Some(send_desc.to_owned()),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "to": { "type": "string", "enum": to_enum },
                        "kind": { "type": "string", "enum": ["counterexample", "question", "evidence"] },
                        "body": { "type": "string" }
                    },
                    "required": ["to", "kind", "body"]
                }),
            });
        }
    }

    let (submit_desc, answer_desc, evidence_desc, confidence_desc) = match locale {
        PromptLocale::Zh => (
            "提交本路经过推导与边界核查后的候选结论及核心依据。",
            "候选最终结论与必要条件说明",
            "关键推导步骤、取等点或反例验证",
            "结论把握程度",
        ),
        PromptLocale::En => (
            "Submit this route's candidate conclusion and core supporting evidence after derivation and edge-case verification.",
            "Candidate final answer along with necessary conditions",
            "Key derivation steps, equality cases, or counterexample checks",
            "Confidence level in this conclusion",
        ),
    };

    defs.push(ProToolDefinition {
        name: "submit_candidate".to_owned(),
        description: Some(submit_desc.to_owned()),
        parameters: json!({
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": answer_desc
                },
                "evidence": {
                    "type": "string",
                    "description": evidence_desc
                },
                "confidence": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "description": confidence_desc
                }
            },
            "required": ["answer"]
        }),
    });

    defs
}

pub type SharedToolExecutor = Arc<dyn ToolExecutor>;
