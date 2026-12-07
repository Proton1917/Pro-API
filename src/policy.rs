use serde::{Deserialize, Serialize};

use crate::budget::BudgetLedger;
use crate::graph::ClaimGraph;
use crate::scanner::RouteId;
use crate::types::PromptLocale;

/// Pluggable test-time compute reasoning strategy executed by the runtime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningPolicyKind {
    /// Independent parallel sampling baseline (no inter-route communication or dynamic spawning).
    /// Useful as an iso-budget ablation baseline.
    BestOfN,
    /// Fixed-width peer collaborative reasoning (v0.1.0 default behavior).
    #[default]
    FixedPeer,
    /// Dynamic topology + global Claim-Evidence Graph + budget-aware route spawning.
    Adaptive,
}

impl ReasoningPolicyKind {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "best_of_n" | "best-of-n" | "bon" | "independent" => Some(Self::BestOfN),
            "fixed_peer" | "fixed-peer" | "fixed" | "peer" | "parallel" => Some(Self::FixedPeer),
            "adaptive" | "adaptive_graph" | "adaptive-graph" | "dynamic" | "graph" => {
                Some(Self::Adaptive)
            }
            _ => None,
        }
    }

    pub fn allows_communication(self) -> bool {
        !matches!(self, Self::BestOfN)
    }

    pub fn enables_claim_graph(self) -> bool {
        matches!(self, Self::Adaptive)
    }

    pub fn allows_dynamic_spawn(self) -> bool {
        matches!(self, Self::Adaptive)
    }
}

/// Request produced by a `ReasoningPolicy` for the kernel scheduler to spawn a new targeted route.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynamicSpawnRequest {
    pub claim_id: String,
    pub focus_prompt: String,
    pub max_steps: Option<u32>,
}

/// Pluggable policy contract governing dynamic topology adaptation under budget constraints.
pub trait ReasoningPolicy: Send + Sync {
    fn kind(&self) -> ReasoningPolicyKind;

    /// Decide whether to dynamically spawn a targeted route given the current ClaimGraph and BudgetLedger.
    fn plan_dynamic_spawn(
        &self,
        graph: &ClaimGraph,
        ledger: &BudgetLedger,
        current_routes: usize,
        max_routes: usize,
        elapsed_ms: f64,
        locale: PromptLocale,
    ) -> Option<DynamicSpawnRequest>;
}

pub fn build_policy(kind: ReasoningPolicyKind) -> Box<dyn ReasoningPolicy> {
    match kind {
        ReasoningPolicyKind::BestOfN => Box::new(BestOfNPolicy),
        ReasoningPolicyKind::FixedPeer => Box::new(FixedPeerPolicy),
        ReasoningPolicyKind::Adaptive => Box::new(AdaptiveGraphPolicy),
    }
}

struct BestOfNPolicy;

impl ReasoningPolicy for BestOfNPolicy {
    fn kind(&self) -> ReasoningPolicyKind {
        ReasoningPolicyKind::BestOfN
    }

    fn plan_dynamic_spawn(
        &self,
        _graph: &ClaimGraph,
        _ledger: &BudgetLedger,
        _current_routes: usize,
        _max_routes: usize,
        _elapsed_ms: f64,
        _locale: PromptLocale,
    ) -> Option<DynamicSpawnRequest> {
        None
    }
}

struct FixedPeerPolicy;

impl ReasoningPolicy for FixedPeerPolicy {
    fn kind(&self) -> ReasoningPolicyKind {
        ReasoningPolicyKind::FixedPeer
    }

    fn plan_dynamic_spawn(
        &self,
        _graph: &ClaimGraph,
        _ledger: &BudgetLedger,
        _current_routes: usize,
        _max_routes: usize,
        _elapsed_ms: f64,
        _locale: PromptLocale,
    ) -> Option<DynamicSpawnRequest> {
        None
    }
}

struct AdaptiveGraphPolicy;

impl ReasoningPolicy for AdaptiveGraphPolicy {
    fn kind(&self) -> ReasoningPolicyKind {
        ReasoningPolicyKind::Adaptive
    }

    fn plan_dynamic_spawn(
        &self,
        graph: &ClaimGraph,
        ledger: &BudgetLedger,
        current_routes: usize,
        max_routes: usize,
        elapsed_ms: f64,
        locale: PromptLocale,
    ) -> Option<DynamicSpawnRequest> {
        if current_routes >= max_routes || !ledger.has_headroom_for_spawn(elapsed_ms) {
            return None;
        }
        let target = graph.next_spawn_candidate(1)?;
        let focus_prompt = match locale {
            PromptLocale::Zh => format!(
                "【动态调度子任务 · 聚焦命题 {}】\n已有路线将下述关键命题标记为阻塞引理或存在争议：\n{}\n\n请你集中算力对该命题进行独立严格证明或构造具体反例（若可使用验证工具请优先验算）。得出结果后调用 `propose_claim` 或 `refute_claim` 更新全局命题图，随后调用 `submit_candidate` 提交结论。",
                target.id, target.statement
            ),
            PromptLocale::En => format!(
                "[Dynamic Subtask · Focus on Claim {}]\nPeer routes flagged the following key claim as blocking or contested:\n{}\n\nFocus your effort on rigorously proving this claim or constructing a concrete counterexample (prefer verification tools when available). Update the global claim graph via `propose_claim` or `refute_claim`, then call `submit_candidate`.",
                target.id, target.statement
            ),
        };
        Some(DynamicSpawnRequest {
            claim_id: target.id.clone(),
            focus_prompt,
            max_steps: None,
        })
    }
}

/// Helper to choose which template route index a dynamically spawned route inherits its endpoint config from.
pub fn select_spawn_template_index(new_route: RouteId, template_count: usize) -> usize {
    if template_count == 0 {
        0
    } else {
        new_route.0 % template_count
    }
}
