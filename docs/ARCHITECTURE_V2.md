# Pro-API v0.2 Architecture: Test-time Compute Runtime

Pro-API v0.2 evolves the standalone multi-route reasoning gateway into a compact, pure-Rust **Test-time Compute Runtime** for black-box LLMs. Rather than locking every request to a static parallel fan-out, the runtime manages dynamic exploration routes, a shared Claim-Evidence Dependency Graph, tiered verification weights, and hard compute budgets under a single-state-owner event loop.

---

## 1. OS-Inspired Runtime Model

| OS Concept | Pro-API Runtime Component | Module |
| --- | --- | --- |
| Process | Exploration route (`RouteId`) | `src/workspace.rs`, `src/engine.rs` |
| Process spawn (`fork`) | Kernel-gated dynamic route allocation (`SpawnRoute`) | `src/policy.rs`, `src/coordinator.rs` |
| Shared memory | Global Claim-Evidence DAG + Singleflight scratchpad | `src/graph.rs`, `src/workspace.rs` |
| IPC | Peer status board, inbox, and refutation broadcasts | `src/coordinator.rs`, `src/scanner.rs` |
| Interrupt / preemption | Counterexample preemption + stale-step discard | `src/coordinator.rs`, `src/engine.rs` |
| Syscalls | Minimal built-in coordination & graph tools + verifiers | `src/tools.rs` |
| Scheduler & Policy | Pluggable `ReasoningPolicy` (`best_of_n`, `fixed_peer`, `adaptive`) | `src/policy.rs` |
| Resource Quotas | Hard `BudgetLedger` (tokens, estimated USD, wall-clock ms) | `src/budget.rs` |

---

## 2. Core Architectural Upgrades in v0.2

### 2.1 Single-State-Owner Event Loop (Race-Free Preemption)

In v0.1, worker route tasks wrote their updated message history back to a shared `Mutex<Vec<Vec<ProMessage>>>` on exit. Under counterexample preemption, a cancelled step finishing slightly late could overwrite a newer step's history.

In v0.2:
- `route_execs` and `route_histories` are owned exclusively by the event loop in `spawn_pro_turn`.
- Each worker receives an immutable history snapshot for `(route, step_index)` and emits `RuntimeEvent::StepFinished { route, step_index, updated_history, outcome }` when done.
- The single state owner checks `coordinator.is_active_step(route, step_index)` before committing `updated_history`; stale or preempted steps are dropped cleanly without touching newer state.

### 2.2 Global Claim-Evidence Dependency Graph (`src/graph.rs`)

Instead of relying solely on unstructured text messages, `adaptive` turns maintain a typed DAG of claims (`C1`, `C2`, ...):
- **Automatic near-duplicate merging**: semantically identical statements proposed by multiple routes merge onto the same node and accumulate corroborating evidence (`ModelSelf` → `PeerReview`).
- **Evidence Tiering**:
  1. `DeterministicVerifier` (weight 4): Lean 4, Rust/Cargo test, SMT/Z3
  2. `SandboxedCode` (weight 3): Python / SageMath numerical & symbolic execution
  3. `PeerReview` (weight 2): Cross-route verification or counterexample
  4. `ModelSelf` (weight 1): Single-route unverified assertion
- **Transitive Invalidation Cascade**: Calling `refute_claim` marks the target claim `Refuted` (when refutation evidence tier meets or exceeds the claim's verification tier), traverses all transitive `depends_on` children to mark them `Stale`, and dispatches counterexample notifications to affected proposer routes.
- **Minimal Tool Surface**: To avoid JSON-formatting overhead, models receive only 3 high-signal graph tools (`propose_claim`, `refute_claim`, `query_graph`). Dynamic route spawning remains kernel-owned: routes flag hard lemmas with `blocking: true`, and the scheduler decides whether to spawn additional routes based on headroom and `max_routes`.

### 2.3 Hard Budget Ledger (`src/budget.rs`)

The scheduler optimizes answer quality subject to explicit resource caps:

$$\max_{\pi}\ \mathbb{E}_{\pi}[Q(y)] \quad \text{s.t.}\quad C_{\mathrm{token}} \le B_{\mathrm{token}},\ C_{\mathrm{money}} \le B_{\mathrm{money}},\ T \le T_{\max}$$

- Every route step and summary call reports token usage to `BudgetLedger::record_usage`.
- Reaching `total_token_budget`, `max_cost_usd`, or `max_explore_ms` immediately aborts remaining exploration routes and transitions cleanly to final synthesis.
- Dynamic route spawning requires at least 20% remaining headroom in time, tokens, and cost so newly spawned routes have budget to finish and synthesis is protected.

### 2.4 Independent Exploration Window

Setting `independent_explore_ms` holds cross-route peer broadcasts in a deferred queue until the independent window elapses, preventing premature anchoring and preserving diverse reasoning paths during early exploration.

### 2.5 Pluggable Reasoning Policies (`src/policy.rs`)

v0.2 intentionally implements **3 forcing-function policies** on top of one shared kernel:
1. **`best_of_n`**: Pure independent parallel sampling with zero peer communication or dynamic spawning — serves as the canonical **iso-budget baseline**.
2. **`fixed_peer`**: Fixed-width peer collaborative reasoning (v0.1 default behavior, 100% backward compatible).
3. **`adaptive`**: Dynamic topology (`initial_routes` → `max_routes`), Claim-Evidence Graph, blocking-lemma route allocation, and transitive invalidation.

---

## 3. Iso-Budget Evaluation Methodology

Any new reasoning topology or policy should be validated via **iso-budget ablations** before becoming the default:
- Fix identical `total_token_budget` (and model pool) across `best_of_n`, `fixed_peer`, and `adaptive`.
- Compare accuracy on verifiable benchmarks (competition math, algorithmic edge-case coding, symbolic/SMT tasks) and open-ended tasks separately.
- Track both pass rate and wasted-token fraction on refuted branches.

---

## 4. Roadmap (v0.3+)

- **Sandboxed Formal Verifiers**: Dedicated isolated workers for Lean 4, Rust/Cargo test suites, and Z3/SMT solvers behind the `ToolExecutor` / verifier tier interface with content-addressed caching.
- **Additional Policies**: Multi-Agent Debate, MCTS with verifier-backed value signals, and an optional meta-planner that chooses policy + budget allocation per task class.
- **Local White-Box Signal Hooks**: When connected to local GPU backends (e.g., vLLM / PyTorch), allow token entropy and hidden-state uncertainty probes to feed directly into the scheduler's branching and early-stopping decisions.
