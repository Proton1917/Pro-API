use serde::{Deserialize, Serialize};

use crate::types::ProUsage;

/// Hard budget constraints enforced by the Test-time Compute Runtime scheduler.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BudgetLimits {
    /// Hard total token cap across exploration routes and summaries.
    pub total_token_budget: Option<u64>,
    /// Hard estimated USD spend cap across all upstream calls.
    pub max_cost_usd: Option<f64>,
    /// Hard wall-clock exploration time budget in milliseconds.
    pub max_explore_ms: f64,
}

/// Runtime accounting ledger for tokens, estimated USD spend, and elapsed time.
#[derive(Clone, Debug)]
pub struct BudgetLedger {
    limits: BudgetLimits,
    consumed: ProUsage,
    estimated_cost_usd: f64,
    spawned_routes: usize,
}

impl BudgetLedger {
    pub fn new(limits: BudgetLimits, initial_routes: usize) -> Self {
        Self {
            limits,
            consumed: ProUsage::default(),
            estimated_cost_usd: 0.0,
            spawned_routes: initial_routes,
        }
    }

    pub fn record_usage(&mut self, model: &str, delta: ProUsage) {
        if delta == ProUsage::default() {
            return;
        }
        self.consumed.merge(delta);
        self.estimated_cost_usd += estimate_usage_cost_usd(model, delta);
    }

    pub fn record_route_spawned(&mut self) {
        self.spawned_routes += 1;
    }

    pub fn consumed_usage(&self) -> ProUsage {
        self.consumed
    }

    pub fn estimated_cost_usd(&self) -> f64 {
        self.estimated_cost_usd
    }

    pub fn limits(&self) -> &BudgetLimits {
        &self.limits
    }

    pub fn remaining_tokens(&self) -> Option<u64> {
        self.limits
            .total_token_budget
            .map(|cap| cap.saturating_sub(self.consumed.total_tokens()))
    }

    pub fn token_utilization(&self) -> Option<f64> {
        self.limits.total_token_budget.map(|cap| {
            if cap == 0 {
                1.0
            } else {
                self.consumed.total_tokens() as f64 / cap as f64
            }
        })
    }

    pub fn cost_utilization(&self) -> Option<f64> {
        self.limits.max_cost_usd.map(|cap| {
            if cap <= 0.0 {
                1.0
            } else {
                self.estimated_cost_usd / cap
            }
        })
    }

    /// Returns a reason string if any hard exploration budget has been exhausted.
    pub fn exhaustion_reason(&self, elapsed_ms: f64) -> Option<&'static str> {
        if elapsed_ms >= self.limits.max_explore_ms {
            return Some("time_budget_reached");
        }
        if let Some(cap) = self.limits.total_token_budget
            && self.consumed.total_tokens() >= cap
        {
            return Some("token_budget_reached");
        }
        if let Some(cap) = self.limits.max_cost_usd
            && self.estimated_cost_usd >= cap
        {
            return Some("cost_budget_reached");
        }
        None
    }

    /// Kernel gate deciding whether enough headroom remains to spawn an additional exploration route.
    pub fn has_headroom_for_spawn(&self, elapsed_ms: f64) -> bool {
        if self.exhaustion_reason(elapsed_ms).is_some() {
            return false;
        }
        // Keep at least 20% time headroom so newly spawned routes have time to contribute.
        if self.limits.max_explore_ms > 0.0 && elapsed_ms >= self.limits.max_explore_ms * 0.80 {
            return false;
        }
        // Keep at least 20% token headroom for synthesis and active routes.
        if let Some(util) = self.token_utilization()
            && util >= 0.80
        {
            return false;
        }
        if let Some(util) = self.cost_utilization()
            && util >= 0.80
        {
            return false;
        }
        true
    }
}

/// Conservative per-million-token USD estimate used for budget guardrails.
/// Returns `(input_usd_per_1m, output_usd_per_1m)`.
pub fn default_model_pricing_per_1m(model: &str) -> (f64, f64) {
    let lower = model.to_ascii_lowercase();
    if lower.contains("opus") {
        (15.0, 75.0)
    } else if lower.contains("sonnet") {
        (3.0, 15.0)
    } else if lower.contains("haiku") || lower.contains("mini") || lower.contains("flash") {
        (0.25, 1.25)
    } else if lower.contains("deepseek") {
        (0.55, 2.19)
    } else if lower.contains("gpt-5") || lower.contains("o3") || lower.contains("o1") {
        (5.0, 20.0)
    } else {
        (2.5, 10.0)
    }
}

pub fn estimate_usage_cost_usd(model: &str, usage: ProUsage) -> f64 {
    let (in_rate, out_rate) = default_model_pricing_per_1m(model);
    let cached_read_rate = 0.25;
    let cache_write_rate = 1.25;
    let uncached_in = usage
        .input_tokens
        .saturating_sub(usage.cache_read_input_tokens)
        .saturating_sub(usage.cache_creation_input_tokens);
    let input_cost = (uncached_in as f64 * in_rate
        + usage.cache_read_input_tokens as f64 * in_rate * cached_read_rate
        + usage.cache_creation_input_tokens as f64 * in_rate * cache_write_rate)
        / 1_000_000.0;
    let output_cost = usage.output_tokens as f64 * out_rate / 1_000_000.0;
    input_cost + output_cost
}
