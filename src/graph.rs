use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::scanner::RouteId;
use crate::types::PromptLocale;
use crate::workspace::truncate_chars;

/// Epistemic weight of a piece of evidence. Higher tiers override weaker unverified consensus.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceTier {
    /// Unverified claim asserted by a single model route.
    ModelSelf = 1,
    /// Cross-checked reasoning or lemma corroborated by another route.
    PeerReview = 2,
    /// Executed in a sandboxed computational verifier (e.g., Python numerical/symbolic check).
    SandboxedCode = 3,
    /// Checked by a deterministic formal/compiler verifier (e.g., Lean 4, Rust/Cargo test, SMT solver).
    DeterministicVerifier = 4,
}

impl EvidenceTier {
    pub fn label(self, locale: PromptLocale) -> &'static str {
        match (locale, self) {
            (PromptLocale::Zh, EvidenceTier::ModelSelf) => "模型自证",
            (PromptLocale::Zh, EvidenceTier::PeerReview) => "同伴核验",
            (PromptLocale::Zh, EvidenceTier::SandboxedCode) => "代码验算",
            (PromptLocale::Zh, EvidenceTier::DeterministicVerifier) => "确定性验证器",
            (PromptLocale::En, EvidenceTier::ModelSelf) => "model-self",
            (PromptLocale::En, EvidenceTier::PeerReview) => "peer-review",
            (PromptLocale::En, EvidenceTier::SandboxedCode) => "sandboxed-code",
            (PromptLocale::En, EvidenceTier::DeterministicVerifier) => "deterministic-verifier",
        }
    }

    pub fn from_tool_name(tool_name: &str) -> Self {
        let lower = tool_name.to_ascii_lowercase();
        if lower.contains("lean")
            || lower.contains("smt")
            || lower.contains("z3")
            || lower.contains("cargo")
            || lower.contains("rustc")
        {
            EvidenceTier::DeterministicVerifier
        } else if lower.contains("python") || lower.contains("sage") || lower.contains("exec") {
            EvidenceTier::SandboxedCode
        } else {
            EvidenceTier::PeerReview
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimStatus {
    Unverified,
    Challenged,
    Verified(EvidenceTier),
    Refuted,
    /// Upstream dependency was refuted; this claim must be re-verified before relying on it.
    Stale,
}

impl ClaimStatus {
    pub fn label(self, locale: PromptLocale) -> String {
        match (locale, self) {
            (PromptLocale::Zh, ClaimStatus::Unverified) => "待核验".to_owned(),
            (PromptLocale::Zh, ClaimStatus::Challenged) => "受质疑".to_owned(),
            (PromptLocale::Zh, ClaimStatus::Verified(tier)) => {
                format!("已验证({})", tier.label(locale))
            }
            (PromptLocale::Zh, ClaimStatus::Refuted) => "已证伪".to_owned(),
            (PromptLocale::Zh, ClaimStatus::Stale) => "依赖失效(需重验)".to_owned(),
            (PromptLocale::En, ClaimStatus::Unverified) => "unverified".to_owned(),
            (PromptLocale::En, ClaimStatus::Challenged) => "challenged".to_owned(),
            (PromptLocale::En, ClaimStatus::Verified(tier)) => {
                format!("verified({})", tier.label(locale))
            }
            (PromptLocale::En, ClaimStatus::Refuted) => "refuted".to_owned(),
            (PromptLocale::En, ClaimStatus::Stale) => "stale(dependency refuted)".to_owned(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvidenceItem {
    pub source_route: RouteId,
    pub tier: EvidenceTier,
    pub verifier_ref: Option<String>,
    pub summary: String,
}

#[derive(Clone, Debug)]
pub struct ClaimNode {
    pub id: String,
    pub statement: String,
    pub proposer: RouteId,
    pub depends_on: Vec<String>,
    pub status: ClaimStatus,
    pub is_blocking: bool,
    pub supporting_evidence: Vec<EvidenceItem>,
    pub refutations: Vec<EvidenceItem>,
    /// Tracks whether the scheduler has already spawned dedicated compute for this node.
    pub spawned_focus_routes: usize,
}

#[derive(Clone, Debug)]
pub struct ProposeClaimOutcome {
    pub claim_id: String,
    pub deduplicated: bool,
    pub is_blocking: bool,
}

#[derive(Clone, Debug)]
pub struct RefuteClaimOutcome {
    pub claim_id: String,
    pub proposer: RouteId,
    pub invalidated_claims: Vec<String>,
    pub affected_routes: Vec<RouteId>,
}

/// Global Claim-Evidence Dependency Graph shared across all exploration routes.
#[derive(Default, Clone, Debug)]
pub struct ClaimGraph {
    nodes: Vec<ClaimNode>,
    index_by_id: HashMap<String, usize>,
    dedup_key_to_id: HashMap<String, String>,
    next_seq: u32,
}

impl ClaimGraph {
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn nodes(&self) -> &[ClaimNode] {
        &self.nodes
    }

    pub fn get(&self, claim_id: &str) -> Option<&ClaimNode> {
        let key = normalize_claim_id(claim_id);
        let &idx = self.index_by_id.get(&key)?;
        self.nodes.get(idx)
    }

    pub fn get_mut(&mut self, claim_id: &str) -> Option<&mut ClaimNode> {
        let key = normalize_claim_id(claim_id);
        let &idx = self.index_by_id.get(&key)?;
        self.nodes.get_mut(idx)
    }

    /// Propose a claim or attach supporting evidence to an existing near-identical claim.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_claim(
        &mut self,
        proposer: RouteId,
        statement: &str,
        depends_on: Vec<String>,
        is_blocking: bool,
        evidence_summary: Option<String>,
        evidence_tier: EvidenceTier,
        verifier_ref: Option<String>,
    ) -> ProposeClaimOutcome {
        let clean_stmt = statement.trim();
        let norm_key = normalize_statement_key(clean_stmt);
        let clean_verifier_ref = verifier_ref
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let clean_evidence = evidence_summary
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                clean_verifier_ref
                    .as_ref()
                    .map(|vref| format!("Verified via {vref}"))
            });

        if let Some(existing_id) = self.dedup_key_to_id.get(&norm_key).cloned()
            && let Some(node) = self.get_mut(&existing_id)
        {
            if is_blocking && !matches!(node.status, ClaimStatus::Refuted) {
                node.is_blocking = true;
            }
            if let Some(ev) = clean_evidence {
                let effective_tier =
                    if proposer != node.proposer && evidence_tier == EvidenceTier::ModelSelf {
                        EvidenceTier::PeerReview
                    } else {
                        evidence_tier
                    };
                node.supporting_evidence.push(EvidenceItem {
                    source_route: proposer,
                    tier: effective_tier,
                    verifier_ref: clean_verifier_ref,
                    summary: truncate_chars(&ev, 400),
                });
                if !matches!(node.status, ClaimStatus::Refuted) {
                    promote_verified_status(&mut node.status, effective_tier);
                }
            }
            return ProposeClaimOutcome {
                claim_id: existing_id,
                deduplicated: true,
                is_blocking: node.is_blocking,
            };
        }

        self.next_seq += 1;
        let id = format!("C{}", self.next_seq);
        let valid_deps: Vec<String> = depends_on
            .into_iter()
            .map(|d| normalize_claim_id(&d))
            .filter(|d| self.index_by_id.contains_key(d))
            .collect();

        let mut supporting_evidence = Vec::new();
        let mut status = ClaimStatus::Unverified;
        if let Some(ev) = clean_evidence {
            supporting_evidence.push(EvidenceItem {
                source_route: proposer,
                tier: evidence_tier,
                verifier_ref: clean_verifier_ref,
                summary: truncate_chars(&ev, 400),
            });
            if evidence_tier >= EvidenceTier::SandboxedCode {
                status = ClaimStatus::Verified(evidence_tier);
            }
        }

        // If any parent dependency is already refuted or stale, start this node as stale.
        let any_dep_invalid = valid_deps.iter().any(|dep| {
            self.get(dep)
                .is_some_and(|n| matches!(n.status, ClaimStatus::Refuted | ClaimStatus::Stale))
        });
        if any_dep_invalid {
            status = ClaimStatus::Stale;
        }

        let idx = self.nodes.len();
        self.nodes.push(ClaimNode {
            id: id.clone(),
            statement: truncate_chars(clean_stmt, 400),
            proposer,
            depends_on: valid_deps,
            status,
            is_blocking,
            supporting_evidence,
            refutations: Vec::new(),
            spawned_focus_routes: 0,
        });
        self.index_by_id.insert(id.clone(), idx);
        if !norm_key.is_empty() {
            self.dedup_key_to_id.insert(norm_key, id.clone());
        }

        ProposeClaimOutcome {
            claim_id: id,
            deduplicated: false,
            is_blocking,
        }
    }

    /// Refute or challenge an existing claim, cascading `Stale` invalidation to all transitive dependents.
    pub fn refute_claim(
        &mut self,
        claim_id: &str,
        challenger: RouteId,
        counterexample: &str,
        tier: EvidenceTier,
        verifier_ref: Option<String>,
    ) -> Option<RefuteClaimOutcome> {
        let key = normalize_claim_id(claim_id);
        let &idx = self.index_by_id.get(&key)?;
        let proposer = self.nodes[idx].proposer;
        let is_hard_refutation =
            tier >= EvidenceTier::PeerReview || !counterexample.trim().is_empty();

        self.nodes[idx].refutations.push(EvidenceItem {
            source_route: challenger,
            tier,
            verifier_ref,
            summary: truncate_chars(counterexample.trim(), 400),
        });

        let should_refute = match self.nodes[idx].status {
            ClaimStatus::Verified(existing_tier) => tier >= existing_tier,
            _ => is_hard_refutation,
        };

        self.nodes[idx].status = if should_refute {
            ClaimStatus::Refuted
        } else {
            ClaimStatus::Challenged
        };
        if should_refute {
            self.nodes[idx].is_blocking = false;
        }

        let mut invalidated_claims = Vec::new();
        let mut affected_set = HashSet::new();
        if proposer != challenger {
            affected_set.insert(proposer);
        }

        if should_refute {
            let mut queue = VecDeque::new();
            queue.push_back(key.clone());
            let mut visited = HashSet::new();
            visited.insert(key.clone());

            while let Some(parent_id) = queue.pop_front() {
                for node in &mut self.nodes {
                    if visited.contains(&node.id) {
                        continue;
                    }
                    if node.depends_on.iter().any(|d| d == &parent_id) {
                        visited.insert(node.id.clone());
                        if !matches!(node.status, ClaimStatus::Refuted) {
                            node.status = ClaimStatus::Stale;
                            invalidated_claims.push(node.id.clone());
                            if node.proposer != challenger {
                                affected_set.insert(node.proposer);
                            }
                            queue.push_back(node.id.clone());
                        }
                    }
                }
            }
        }

        let mut affected_routes: Vec<RouteId> = affected_set.into_iter().collect();
        affected_routes.sort();

        Some(RefuteClaimOutcome {
            claim_id: key,
            proposer,
            invalidated_claims,
            affected_routes,
        })
    }

    /// Select the highest-priority blocking or challenged claim that has not yet received extra compute.
    pub fn next_spawn_candidate(&self, max_focus_per_claim: usize) -> Option<&ClaimNode> {
        self.nodes
            .iter()
            .filter(|n| {
                n.spawned_focus_routes < max_focus_per_claim
                    && ((n.is_blocking
                        && !matches!(
                            n.status,
                            ClaimStatus::Refuted
                                | ClaimStatus::Verified(EvidenceTier::DeterministicVerifier)
                        ))
                        || matches!(n.status, ClaimStatus::Challenged))
            })
            .max_by_key(|n| {
                let blocking_score = if n.is_blocking { 10 } else { 0 };
                let challenged_score = if matches!(n.status, ClaimStatus::Challenged) {
                    6
                } else {
                    0
                };
                let dependent_count = self
                    .nodes
                    .iter()
                    .filter(|other| other.depends_on.iter().any(|d| d == &n.id))
                    .count();
                blocking_score + challenged_score + dependent_count * 3
            })
    }

    pub fn mark_spawned_for_claim(&mut self, claim_id: &str) {
        if let Some(node) = self.get_mut(claim_id) {
            node.spawned_focus_routes += 1;
        }
    }

    /// True while any contested or blocking bottleneck claim lacks code/formal verification or refutation.
    pub fn has_unresolved_blocking_or_challenged(&self) -> bool {
        self.nodes.iter().any(|n| {
            matches!(n.status, ClaimStatus::Challenged)
                || (n.is_blocking
                    && !matches!(
                        n.status,
                        ClaimStatus::Refuted
                            | ClaimStatus::Verified(EvidenceTier::SandboxedCode)
                            | ClaimStatus::Verified(EvidenceTier::DeterministicVerifier)
                    ))
        })
    }

    /// Render a compact, token-efficient summary of the claim graph for routes or the synthesis judge.
    pub fn format_summary(
        &self,
        total_routes: usize,
        locale: PromptLocale,
        filter: Option<&str>,
    ) -> String {
        if self.nodes.is_empty() {
            return match locale {
                PromptLocale::Zh => "全局命题图暂无登记命题。".to_owned(),
                PromptLocale::En => {
                    "No claims registered in the global claim graph yet.".to_owned()
                }
            };
        }

        let filter_lower = filter.map(|s| s.trim().to_ascii_lowercase());
        let mut lines = Vec::new();
        for node in &self.nodes {
            if let Some(ref f) = filter_lower {
                let keep = match f.as_str() {
                    "blocking" => node.is_blocking,
                    "refuted" => matches!(node.status, ClaimStatus::Refuted),
                    "verified" => matches!(node.status, ClaimStatus::Verified(_)),
                    "stale" => matches!(node.status, ClaimStatus::Stale),
                    "active" | "open" => !matches!(node.status, ClaimStatus::Refuted),
                    _ => true,
                };
                if !keep {
                    continue;
                }
            }

            let dep_part = if node.depends_on.is_empty() {
                String::new()
            } else {
                match locale {
                    PromptLocale::Zh => format!(" · 依赖 [{}]", node.depends_on.join(",")),
                    PromptLocale::En => format!(" · depends_on [{}]", node.depends_on.join(",")),
                }
            };
            let blocking_tag = if node.is_blocking {
                match locale {
                    PromptLocale::Zh => " [阻塞引理]",
                    PromptLocale::En => " [BLOCKING]",
                }
            } else {
                ""
            };
            let mut line = format!(
                "- {} [{} · {}{}{}]: {}",
                node.id,
                node.status.label(locale),
                node.proposer.label(total_routes),
                dep_part,
                blocking_tag,
                node.statement
            );
            if let Some(best_ev) = node.supporting_evidence.iter().max_by_key(|e| e.tier) {
                match locale {
                    PromptLocale::Zh => line.push_str(&format!(
                        "\n  + 证据({}): {}",
                        best_ev.tier.label(locale),
                        truncate_chars(&best_ev.summary, 180)
                    )),
                    PromptLocale::En => line.push_str(&format!(
                        "\n  + evidence({}): {}",
                        best_ev.tier.label(locale),
                        truncate_chars(&best_ev.summary, 180)
                    )),
                }
            }
            if let Some(refute) = node.refutations.last() {
                match locale {
                    PromptLocale::Zh => line.push_str(&format!(
                        "\n  ! 反例/证伪({}): {}",
                        refute.tier.label(locale),
                        truncate_chars(&refute.summary, 180)
                    )),
                    PromptLocale::En => line.push_str(&format!(
                        "\n  ! refutation({}): {}",
                        refute.tier.label(locale),
                        truncate_chars(&refute.summary, 180)
                    )),
                }
            }
            lines.push(line);
        }

        if lines.is_empty() {
            match locale {
                PromptLocale::Zh => "没有符合筛选条件的命题节点。".to_owned(),
                PromptLocale::En => "No claim nodes match the requested filter.".to_owned(),
            }
        } else {
            lines.join("\n")
        }
    }
}

fn promote_verified_status(status: &mut ClaimStatus, tier: EvidenceTier) {
    match *status {
        ClaimStatus::Verified(prev) if prev >= tier => {}
        ClaimStatus::Unverified | ClaimStatus::Stale | ClaimStatus::Verified(_) => {
            if tier >= EvidenceTier::PeerReview {
                *status = ClaimStatus::Verified(tier);
            }
        }
        ClaimStatus::Challenged => {
            if tier >= EvidenceTier::SandboxedCode {
                *status = ClaimStatus::Verified(tier);
            }
        }
        ClaimStatus::Refuted => {}
    }
}

fn normalize_claim_id(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_uppercase();
    if let Some(rest) = trimmed.strip_prefix("CLAIM ") {
        rest.trim().to_owned()
    } else if let Some(rest) = trimmed.strip_prefix("CLAIM") {
        rest.trim().to_owned()
    } else {
        trimmed
    }
}

fn normalize_statement_key(stmt: &str) -> String {
    let canonical_ops = stmt
        .trim()
        .replace("<=>", "↔")
        .replace("<->", "↔")
        .replace("<=", "≤")
        .replace(">=", "≥")
        .replace("!=", "≠")
        .replace("->", "→")
        .replace("=>", "⇒");
    let stripped =
        canonical_ops.trim_end_matches(['.', '。', '!', '！', ';', '；', ',', '，', '?', '？']);

    let mut out = String::with_capacity(stripped.len());
    for ch in stripped.chars() {
        let mapped = match ch {
            '−' => '-',
            '×' => '*',
            '÷' => '/',
            other => other,
        };
        if mapped.is_alphanumeric() {
            out.extend(mapped.to_lowercase());
        } else if is_semantic_math_or_logic_char(mapped) {
            out.push(mapped);
        }
    }
    out
}

fn is_semantic_math_or_logic_char(c: char) -> bool {
    matches!(
        c,
        '+' | '-'
            | '*'
            | '·'
            | '/'
            | '%'
            | '^'
            | '='
            | '<'
            | '>'
            | '≠'
            | '≤'
            | '≥'
            | '≈'
            | '≡'
            | '∼'
            | '∝'
            | '±'
            | '∓'
            | '∞'
            | '∀'
            | '∃'
            | '∈'
            | '∉'
            | '⊂'
            | '⊆'
            | '⊃'
            | '⊇'
            | '∪'
            | '∩'
            | '∧'
            | '∨'
            | '¬'
            | '~'
            | '!'
            | '|'
            | '&'
            | '→'
            | '⇒'
            | '↔'
            | '√'
            | '∑'
            | '∏'
            | '∫'
            | '∂'
            | '∇'
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | '_'
    )
}
