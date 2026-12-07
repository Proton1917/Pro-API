use std::collections::{HashMap, VecDeque};

use crate::graph::{ClaimGraph, EvidenceTier};
use crate::scanner::{InlineTagScanner, MessageKind, RouteId};
use crate::types::PromptLocale;

#[derive(Clone, Debug)]
pub struct BoardEntry {
    pub text: String,
}

#[derive(Clone, Debug)]
pub struct PeerMessage {
    pub from: Option<RouteId>,
    pub kind: MessageKind,
    pub body: String,
}

#[derive(Clone, Debug)]
pub struct CandidateAnswer {
    pub answer: String,
    pub evidence: String,
    pub confidence: String,
}

#[derive(Clone, Debug)]
pub struct ScratchpadEntry {
    pub short_id: String,
    pub route: RouteId,
    pub tool_name: String,
    pub args_preview: String,
    pub output: String,
    pub evidence_tier: EvidenceTier,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RoutePhase {
    PendingStart,
    RunningStep,
    ReadyToContinue,
    WaitingForPeers,
    CandidateSubmitted,
    Failed,
}

pub struct RouteState {
    pub route: RouteId,
    pub max_steps: u32,
    pub model_label: String,
    pub phase: RoutePhase,
    pub step_index: u32,
    pub step_started_at_ms: f64,
    pub current_step_reasoning: String,
    pub current_step_reasoning_chars: usize,
    pub total_reasoning_chars: usize,
    pub active_external_tools: u32,
    pub scanner: InlineTagScanner,
    pub inbox: VecDeque<PeerMessage>,
    pub pending_continuation_note: Option<String>,
    pub step_digests: Vec<String>,
    pub candidate: Option<CandidateAnswer>,
    pub last_error: Option<String>,
    pub waiting_since_ms: Option<f64>,
    pub sent_targets: Vec<RouteId>,
}

impl RouteState {
    pub fn new(route: RouteId, max_steps: u32, model_label: String) -> Self {
        Self {
            route,
            max_steps: max_steps.max(1),
            model_label,
            phase: RoutePhase::PendingStart,
            step_index: 0,
            step_started_at_ms: 0.0,
            current_step_reasoning: String::new(),
            current_step_reasoning_chars: 0,
            total_reasoning_chars: 0,
            active_external_tools: 0,
            scanner: InlineTagScanner::default(),
            inbox: VecDeque::new(),
            pending_continuation_note: None,
            step_digests: Vec::new(),
            candidate: None,
            last_error: None,
            waiting_since_ms: None,
            sent_targets: Vec::new(),
        }
    }

    pub fn can_continue(&self) -> bool {
        self.step_index + 1 < self.max_steps
    }

    pub fn has_unread_counterexample(&self) -> bool {
        self.inbox
            .iter()
            .any(|msg| msg.kind == MessageKind::Counterexample)
    }

    pub fn drain_inbox_formatted(
        &mut self,
        total_routes: usize,
        locale: PromptLocale,
    ) -> Option<String> {
        if self.inbox.is_empty() {
            return None;
        }
        let mut lines = Vec::with_capacity(self.inbox.len() + 1);
        lines.push(match locale {
            PromptLocale::Zh => "同伴发来的新消息：".to_owned(),
            PromptLocale::En => "New messages from peer routes:".to_owned(),
        });
        while let Some(msg) = self.inbox.pop_front() {
            let sender = msg.from.map_or_else(
                || match locale {
                    PromptLocale::Zh => "系统".to_owned(),
                    PromptLocale::En => "system".to_owned(),
                },
                |r| r.label(total_routes),
            );
            let line = match locale {
                PromptLocale::Zh => {
                    format!("- [来自 {} · {}] {}", sender, msg.kind.label(), msg.body)
                }
                PromptLocale::En => {
                    format!("- [from {} · {}] {}", sender, msg.kind.label(), msg.body)
                }
            };
            lines.push(line);
        }
        Some(lines.join("\n"))
    }
}

pub enum ToolDedupSlot {
    Inflight,
    Completed { short_id: String, output: String },
}

pub struct SummaryWindow {
    pub route_excerpts: Vec<String>,
    pub milestones: Vec<String>,
    pub tool_events: Vec<String>,
    pub first_tool_at_ms: Option<f64>,
}

impl SummaryWindow {
    pub fn with_routes(route_count: usize) -> Self {
        Self {
            route_excerpts: vec![String::new(); route_count],
            milestones: Vec::new(),
            tool_events: Vec::new(),
            first_tool_at_ms: None,
        }
    }

    pub fn clear(&mut self) {
        for slot in &mut self.route_excerpts {
            slot.clear();
        }
        self.milestones.clear();
        self.tool_events.clear();
        self.first_tool_at_ms = None;
    }

    pub fn take_snapshot(&mut self) -> Self {
        let count = self.route_excerpts.len();
        std::mem::replace(self, Self::with_routes(count))
    }

    pub fn record_reasoning(&mut self, route: RouteId, delta: &str) {
        if delta.trim().is_empty() {
            return;
        }
        let Some(slot) = self.route_excerpts.get_mut(route.0) else {
            return;
        };
        slot.push_str(delta);
        let total_chars = slot.chars().count();
        if total_chars > 900 {
            let drop_chars = total_chars - 700;
            if let Some((cut_byte, _)) = slot.char_indices().nth(drop_chars) {
                slot.drain(..cut_byte);
            }
        }
    }

    pub fn has_material(&self) -> bool {
        self.route_excerpts
            .iter()
            .any(|excerpt| !excerpt.is_empty())
            || !self.milestones.is_empty()
            || !self.tool_events.is_empty()
    }
}

pub struct Workspace {
    pub routes: Vec<RouteState>,
    pub naming_route_bound: usize,
    pub board: Vec<Option<BoardEntry>>,
    pub scratchpad: Vec<ScratchpadEntry>,
    pub claim_graph: ClaimGraph,
    pub tool_dedup: HashMap<String, ToolDedupSlot>,
    pub python_seq: u32,
    pub tool_seq: u32,
    pub interaction_log: Vec<String>,
    pub summary_window: SummaryWindow,
    pub published_titles: Vec<String>,
}

impl Workspace {
    pub fn new(route_specs: Vec<(u32, String)>) -> Self {
        let count = route_specs.len().max(1);
        Self::with_naming_bound(route_specs, count)
    }

    pub fn with_naming_bound(route_specs: Vec<(u32, String)>, naming_route_bound: usize) -> Self {
        let count = route_specs.len().max(1);
        let routes = route_specs
            .into_iter()
            .enumerate()
            .map(|(i, (max_steps, model_label))| {
                RouteState::new(RouteId(i), max_steps, model_label)
            })
            .collect();
        Self {
            routes,
            naming_route_bound: naming_route_bound.max(count),
            board: vec![None; count],
            scratchpad: Vec::new(),
            claim_graph: ClaimGraph::default(),
            tool_dedup: HashMap::new(),
            python_seq: 0,
            tool_seq: 0,
            interaction_log: Vec::new(),
            summary_window: SummaryWindow::with_routes(count),
            published_titles: Vec::new(),
        }
    }

    pub fn naming_bound(&self) -> usize {
        self.naming_route_bound.max(self.routes.len())
    }

    pub fn route_count(&self) -> usize {
        self.routes.len()
    }

    /// Dynamically allocate a new route slot in the workspace and summary window.
    pub fn add_dynamic_route(
        &mut self,
        max_steps: u32,
        model_label: String,
        initial_note: Option<String>,
    ) -> RouteId {
        let id = RouteId(self.routes.len());
        let mut state = RouteState::new(id, max_steps, model_label);
        state.pending_continuation_note = initial_note;
        self.routes.push(state);
        self.board.push(None);
        self.summary_window.route_excerpts.push(String::new());
        id
    }

    pub fn format_board(
        &self,
        viewer: RouteId,
        filter: Option<RouteId>,
        locale: PromptLocale,
    ) -> String {
        let total = self.route_count();
        let naming = self.naming_bound();
        let mut lines = Vec::new();
        for idx in (0..total).map(RouteId) {
            if let Some(target) = filter
                && idx != target
            {
                continue;
            }
            let label = idx.label(naming);
            match locale {
                PromptLocale::Zh => {
                    let marker = if idx == viewer { " (本路)" } else { "" };
                    match &self.board[idx.0] {
                        Some(entry) => {
                            lines.push(format!("- 路线 {label}{marker}: {}", entry.text));
                        }
                        None => lines.push(format!(
                            "- 路线 {label}{marker}: 正在独立推演，暂未登记方向"
                        )),
                    }
                }
                PromptLocale::En => {
                    let marker = if idx == viewer { " (this route)" } else { "" };
                    match &self.board[idx.0] {
                        Some(entry) => {
                            lines.push(format!("- Route {label}{marker}: {}", entry.text));
                        }
                        None => lines.push(format!(
                            "- Route {label}{marker}: exploring independently; no status posted yet"
                        )),
                    }
                }
            }
        }
        if !self.scratchpad.is_empty() {
            lines.push(match locale {
                PromptLocale::Zh => "共享验算记录：".to_owned(),
                PromptLocale::En => "Shared verification results:".to_owned(),
            });
            for item in self.scratchpad.iter().rev().take(6).rev() {
                let preview = truncate_chars(&item.output, 280);
                let tier_label = item.evidence_tier.label(locale);
                let line = match locale {
                    PromptLocale::Zh => format!(
                        "- [{} · {} · 路线 {} · {}({})] {}",
                        item.short_id,
                        tier_label,
                        item.route.label(naming),
                        item.tool_name,
                        item.args_preview,
                        preview
                    ),
                    PromptLocale::En => format!(
                        "- [{} · {} · Route {} · {}({})] {}",
                        item.short_id,
                        tier_label,
                        item.route.label(naming),
                        item.tool_name,
                        item.args_preview,
                        preview
                    ),
                };
                lines.push(line);
            }
        }
        if !self.claim_graph.is_empty() {
            lines.push(match locale {
                PromptLocale::Zh => "全局命题与证据图：".to_owned(),
                PromptLocale::En => "Global claim & evidence graph:".to_owned(),
            });
            lines.push(self.claim_graph.format_summary(naming, locale, None));
        }
        lines.join("\n")
    }
}

pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}
