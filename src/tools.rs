use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::{Mutex, watch};
use tokio_util::sync::CancellationToken;

use crate::types::{ProToolDefinition, PromptLocale};

pub const MAX_PYTHON_OUTPUT_BYTES: usize = 64 * 1024;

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

        let mut child = Command::new(&self.python_bin)
            .arg("-I")
            .arg("-c")
            .arg(code)
            .kill_on_drop(true)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to spawn {}: {e}", self.python_bin))?;

        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let wait_fut = async {
            let ((stdout_bytes, stdout_trunc), (stderr_bytes, stderr_trunc), status_res) = tokio::join!(
                read_capped_pipe(stdout_pipe, MAX_PYTHON_OUTPUT_BYTES),
                read_capped_pipe(stderr_pipe, MAX_PYTHON_OUTPUT_BYTES),
                child.wait()
            );
            let status = status_res.map_err(|e| format!("Python process failed: {e}"))?;
            let stdout = String::from_utf8_lossy(&stdout_bytes);
            let stderr = String::from_utf8_lossy(&stderr_bytes);
            let mut combined = String::new();
            if !stdout.trim().is_empty() {
                combined.push_str(stdout.trim());
            }
            if stdout_trunc {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str("...[stdout truncated at 64 KiB]");
            }
            if !stderr.trim().is_empty() {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(stderr.trim());
            }
            if stderr_trunc {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str("...[stderr truncated at 64 KiB]");
            }
            if !status.success() {
                return Err(if combined.is_empty() {
                    format!("Python exited with status {status}")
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

async fn read_capped_pipe<R: tokio::io::AsyncRead + Unpin>(
    pipe: Option<R>,
    cap: usize,
) -> (Vec<u8>, bool) {
    let Some(reader) = pipe else {
        return (Vec::new(), false);
    };
    let mut buf = Vec::new();
    let mut limited = reader.take((cap + 1) as u64);
    let _ = limited.read_to_end(&mut buf).await;
    let truncated = buf.len() > cap;
    if truncated {
        buf.truncate(cap);
        let mut rest = limited.into_inner();
        let _ = tokio::io::copy(&mut rest, &mut tokio::io::sink()).await;
    }
    (buf, truncated)
}

pub fn coordinator_builtin_tools(
    total_routes: usize,
    communication_enabled: bool,
    tools_comm_mode: bool,
    locale: PromptLocale,
) -> Vec<ProToolDefinition> {
    coordinator_builtin_tools_with_naming(
        total_routes,
        total_routes,
        communication_enabled,
        tools_comm_mode,
        locale,
    )
}

pub fn coordinator_builtin_tools_with_naming(
    active_routes: usize,
    naming_bound: usize,
    communication_enabled: bool,
    tools_comm_mode: bool,
    locale: PromptLocale,
) -> Vec<ProToolDefinition> {
    let mut defs = Vec::new();
    let effective_naming = naming_bound.max(active_routes);
    let route_labels: Vec<String> = (0..active_routes)
        .map(|i| crate::scanner::RouteId(i).label(effective_naming))
        .collect();

    if communication_enabled && effective_naming > 1 {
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

/// High-signal claim-evidence graph tools exposed under `adaptive` reasoning policy.
/// Route spawning itself remains owned by the scheduler kernel (routes flag `blocking: true` claims).
pub fn claim_graph_builtin_tools(locale: PromptLocale) -> Vec<ProToolDefinition> {
    let (
        propose_desc,
        stmt_desc,
        deps_desc,
        blocking_desc,
        ev_desc,
        vref_desc,
        refute_desc,
        cid_desc,
        ce_desc,
        query_desc,
        filter_desc,
    ) = match locale {
        PromptLocale::Zh => (
            "向全局命题图登记一条关键命题、引理或子结论（若已有语义相近命题会自动合并并附加证据）。遇到卡点引理时可设 blocking=true 请求调度器增派算力。",
            "简洁明确的命题或引理陈述",
            "可选：本命题依赖的前置命题 ID 列表，例如 [\"C1\"]",
            "可选：若该引理困难且阻塞主线，设为 true 供调度器评估动态加开探索路线",
            "可选：支持该命题的推导依据或验算摘要",
            "可选：关联的共享验算记录编号（例如 py#1）以提升证据权重",
            "使用具体反例或确定性验算结果证伪/质疑指定命题，系统会自动标脏所有依赖它的下游结论并通知相关路线。",
            "要证伪或质疑的命题 ID，例如 \"C1\"",
            "具体反例、矛盾推导或验证器报错结果",
            "查询全局命题与证据图的当前状态，查看已验证、已证伪、依赖失效或阻塞中的命题。",
            "可选筛选范围",
        ),
        PromptLocale::En => (
            "Register a key claim, lemma, or intermediate conclusion in the global claim graph (near-duplicate statements automatically merge and attach evidence). Set blocking=true on hard lemmas so the scheduler can allocate additional routes.",
            "Concise, self-contained claim or lemma statement",
            "Optional list of parent claim IDs this claim depends on, e.g. [\"C1\"]",
            "Optional: set true if this lemma is hard and blocking so the scheduler may spawn a focused route",
            "Optional supporting derivation or verification summary",
            "Optional shared verification artifact ID (e.g. py#1) to elevate evidence weight",
            "Refute or challenge an existing claim with a concrete counterexample or verifier result; downstream dependent claims are automatically marked stale and affected routes notified.",
            "Target claim ID to refute or challenge, e.g. \"C1\"",
            "Concrete counterexample, contradiction, or verifier output",
            "Inspect the global claim & evidence graph (verified, refuted, stale, and blocking claims).",
            "Optional status filter",
        ),
    };

    vec![
        ProToolDefinition {
            name: "propose_claim".to_owned(),
            description: Some(propose_desc.to_owned()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "statement": { "type": "string", "description": stmt_desc },
                    "depends_on": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": deps_desc
                    },
                    "blocking": { "type": "boolean", "description": blocking_desc },
                    "evidence": { "type": "string", "description": ev_desc },
                    "verifier_ref": { "type": "string", "description": vref_desc }
                },
                "required": ["statement"]
            }),
        },
        ProToolDefinition {
            name: "refute_claim".to_owned(),
            description: Some(refute_desc.to_owned()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "claim_id": { "type": "string", "description": cid_desc },
                    "counterexample": { "type": "string", "description": ce_desc },
                    "verifier_ref": { "type": "string", "description": vref_desc }
                },
                "required": ["claim_id", "counterexample"]
            }),
        },
        ProToolDefinition {
            name: "query_graph".to_owned(),
            description: Some(query_desc.to_owned()),
            parameters: json!({
                "type": "object",
                "properties": {
                    "filter": {
                        "type": "string",
                        "enum": ["all", "active", "blocking", "verified", "refuted", "stale"],
                        "description": filter_desc
                    }
                }
            }),
        },
    ]
}

pub type SharedToolExecutor = Arc<dyn ToolExecutor>;
