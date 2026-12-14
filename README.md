# Pro-API

English | [简体中文](README.zh-CN.md)

[![CI](https://github.com/Proton1917/Pro-API/actions/workflows/ci.yml/badge.svg)](https://github.com/Proton1917/Pro-API/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A standalone, pure-Rust **Test-time Compute Runtime** and **OpenAI / Anthropic-compatible collaborative Pro reasoning API gateway** (single static binary with zero runtime dependencies, also embeddable as the `pro_api` Rust library).

Pro-API exposes both **OpenAI Chat Completions (`/v1/chat/completions`)** and **Anthropic Messages (`/v1/messages`)** endpoints while connecting upstream to any OpenAI-compatible provider (OpenAI, DeepSeek, OpenRouter, xAI, vLLM, etc.), Anthropic API, or a **heterogeneous mix of both** within the same reasoning turn.

> Deep dive: [docs/ARCHITECTURE_V2.md](docs/ARCHITECTURE_V2.md) covers the v0.2 OS-inspired Test-time Compute Runtime design, Claim-Evidence Graph, hard budget ledger, and iso-budget evaluation methodology.

---

## Architecture & Workflow

```mermaid
flowchart LR
    Client["Client (OpenAI / Anthropic SDK)"] -->|"/v1/chat/completions or /v1/messages"| Gateway["Pro-API Gateway<br/>Auth · SSRF Guard · 16MB Limit"]
    Gateway --> Planner["Turn Planner<br/>DSL + X-Pro-* Headers + pro JSON"]
    Planner --> Coord["ProCoordinator<br/>Shared Board · Peer Inbox · Singleflight Dedup"]

    Coord --> R1["Route 1 (e.g. Claude)<br/>Steps · Tools · Thinking"]
    Coord --> R2["Route 2 (e.g. GPT)<br/>Steps · Tools · Reasoning"]
    Coord --> RN["Route N (1..=16)<br/>Independent Depth & Mode"]

    R1 <-->|"Status & Counterexamples"| Coord
    R2 <-->|"Status & Counterexamples"| Coord
    RN <-->|"Status & Counterexamples"| Coord

    Coord --> Summary["Summary Model<br/>Condensed Progress → thinking / reasoning_content"]
    Coord --> Synth["Synthesis Model<br/>Final Adjudication → text / content"]

    Summary --> SSE["Streaming SSE (+15s keep-alive)<br/>or Non-Streaming JSON"]
    Synth --> SSE
    SSE --> Client
```

### Key Capabilities

- **Pluggable Reasoning Policies (`best_of_n` / `fixed_peer` / `adaptive`)**:
  - `best_of_n`: Independent parallel sampling baseline for iso-budget comparisons.
  - `fixed_peer`: Default collaborative peer exploration (v0.1 compatible).
  - `adaptive`: Dynamic topology (`initial_routes` → `max_routes`), shared **Global Claim-Evidence Dependency Graph**, and kernel-gated route spawning on blocking lemmas.
- **Global Claim-Evidence Graph & Tiered Verifiers**: Routes register key lemmas via `propose_claim`, refute flawed steps via `refute_claim` (automatically marking transitive downstream dependencies `Stale` and notifying affected routes), and query state via `query_graph`. Deterministic/code verifier outputs carry higher epistemic weight than unverified claims.
- **Hard Compute Budgets & Independent Exploration Window**: Enforce `total_token_budget`, `max_cost_usd`, and `max_explore_ms` with graceful convergence to synthesis, plus `independent_explore_ms` to preserve early reasoning diversity before cross-route communication activates.
- **Single-State-Owner Event Loop**: Race-free route history ownership ensures preempted or aborted steps never overwrite newer route state.
- **Dynamic Parallelism (`1..=16` routes) & Per-Route Modulation**: Control `max_steps` / `initial_depth`, `tools_enabled`, `communication_mode` (`inline` / `tools` / `draft`), `thinking_budget`, `reasoning_effort`, `temperature`, and `max_tokens` globally or independently per route.
- **Heterogeneous Multi-Model Collaboration & Singleflight Deduplication**: Mix Claude, GPT, and DeepSeek in one turn; identical verification tool calls execute once across all routes and share results.
- **Bilingual Prompt Adaptation & Dual-Protocol SSE Keep-Alive**:
  - Auto-switches internal prompts, board, inbox, claim graph, and tool descriptions between English and Simplified Chinese (`pro.locale`: `"en"` | `"zh"`).
  - Streams OpenAI (`reasoning_content` + `content`) and Anthropic (`thinking` + `text`) with 15s `: keep-alive` heartbeats.

---

## Quick Start

### Build from Source

Requires Rust `1.88+` (edition 2024).

```bash
git clone https://github.com/Proton1917/Pro-API.git
cd Pro-API
cargo build --release
```

### Run Locally

```bash
UPSTREAM_BASE_URL=https://api.deepseek.com/v1 \
UPSTREAM_API_KEY=sk-your-openai-compatible-key \
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key \
./target/release/pro-api --bind 127.0.0.1:8787
```

Add `--enable-python-tool` if you want routes to have access to the built-in local Python 3 numerical verifier (`python_execute`).

Check service health:

```bash
curl http://127.0.0.1:8787/healthz
```

---

## Configuration (CLI Flags & Environment Variables)

| CLI Flag | Environment Variable | Default | Description |
| --- | --- | --- | --- |
| `--bind` | `PRO_API_BIND` | `127.0.0.1:8787` | Listen address. Non-loopback addresses require `PRO_API_KEY` unless `--allow-unauthenticated-public` is set. |
| `--server-api-key` | `PRO_API_KEY` | *(none)* | Gateway auth key required from callers (`Authorization: Bearer` or `x-api-key`). Strictly isolated from upstream providers. |
| `--upstream-base-url` | `UPSTREAM_BASE_URL` | `https://api.openai.com/v1` | Default base URL for OpenAI-compatible upstreams. |
| `--upstream-api-key` | `UPSTREAM_API_KEY` | *(none)* | Default API key for OpenAI-compatible upstreams. |
| `--anthropic-base-url` | `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | Default base URL for Anthropic upstreams. |
| `--anthropic-api-key` | `ANTHROPIC_API_KEY` | *(none)* | Default API key for Anthropic upstreams (falls back to `UPSTREAM_API_KEY`). |
| `--upstream-format` | `UPSTREAM_FORMAT` | `auto` | Protocol routing: `auto` (`claude-*` / `anthropic:*` vs `openai`), `openai`, or `anthropic`. |
| `--default-parallelism` | `PRO_DEFAULT_PARALLELISM` | `4` | Default parallel exploration route count (`1..=16`). |
| `--default-max-steps` | `PRO_DEFAULT_MAX_STEPS` | `6` | Default maximum exploration steps per route. |
| `--default-tools-enabled` | `PRO_DEFAULT_TOOLS_ENABLED` | `true` | Enable or disable external/verification tools by default. |
| `--default-models` | `PRO_DEFAULT_MODELS` | *(none)* | Comma-separated default model pool cycled across routes. |
| `--summary-model` | `SUMMARY_MODEL` | *(none)* | Fast model used to condense stage thinking summaries (defaults to synthesis model). |
| `--summary-base-url` | `SUMMARY_BASE_URL` | *(none)* | Dedicated base URL for the summary model. |
| `--summary-api-key` | `SUMMARY_API_KEY` | *(none)* | Dedicated API key for the summary model. |
| `--enable-python-tool` | `PRO_ENABLE_PYTHON_TOOL` | `false` | Enable the built-in local `python_execute` verification tool. |
| `--anthropic-thinking-budget` | `PRO_ANTHROPIC_THINKING_BUDGET` | `8192` | Default Anthropic extended thinking token budget per step. |
| `--allow-custom-base-url` | `PRO_ALLOW_CUSTOM_BASE_URL` | `false` | Allow caller-provided `X-Upstream-Base-Url` or `pro.routes[].base_url` (with SSRF checks). |
| `--allow-unauthenticated-public` | `PRO_ALLOW_UNAUTHENTICATED_PUBLIC` | `false` | Explicitly allow binding to a non-loopback address without `PRO_API_KEY`. |

---

## API Usage & Three Ways to Modulate Reasoning

Controls can be combined with precedence: **Model DSL < `X-Pro-*` HTTP Headers < JSON `"pro"` Body**.

### 1. Inline Model Name DSL (Zero Code Changes)

Works in any client where you can only configure the model string:

- Default 4-route Pro: `deepseek-reasoner:pro` or `claude-sonnet-4-5:pro`
- Adaptive dynamic topology with hard token budget:
  - `deepseek-reasoner:pro(n=4,max_routes=12,steps=6,policy=adaptive,tokens=200000)`
- Tune parallelism, depth, tools, communication, and locale:
  - `deepseek-reasoner:pro(n=6,steps=4,tools=off,comm=on,locale=en)`
- Heterogeneous multi-model pool:
  - `pro[anthropic:claude-sonnet-4-5,openai:gpt-5.4,deepseek-reasoner](n=6,steps=5,tools=on)`

Supported DSL keys: `n`/`parallelism`/`routes`, `max_routes`/`max_n`, `steps`/`depth`/`max_steps`, `policy` (`best_of_n` | `fixed_peer` | `adaptive`), `tokens`/`token_budget`, `cost`/`max_cost`, `tools`, `comm`/`communication`, `effort`, `budget`, `locale`/`lang`.

### 2. Request Body `"pro"` Object (Full Per-Route & Runtime Control)

#### Adaptive Test-time Compute Runtime (`POST /v1/chat/completions`)

```bash
curl http://127.0.0.1:8787/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-your-key" \
  -d '{
    "model": "deepseek-reasoner",
    "stream": true,
    "messages": [
      {"role": "user", "content": "Prove or find a counterexample: for positive reals a+b+c=3, does (ab)^(4/3)+(bc)^(4/3)+(ca)^(4/3) >= 3 always hold?"}
    ],
    "pro": {
      "policy": "adaptive",
      "initial_routes": 4,
      "max_routes": 16,
      "initial_depth": 6,
      "total_token_budget": 884736,
      "max_cost_usd": 2.0,
      "independent_explore_ms": 4000,
      "locale": "en",
      "routes": [
        { "model": "anthropic:claude-sonnet-4-5", "max_steps": 5, "thinking_budget": 12000, "tools_enabled": true },
        { "model": "openai:gpt-5.4", "max_steps": 4, "reasoning_effort": "high", "tools_enabled": true },
        { "model": "deepseek-reasoner", "max_steps": 4, "tools_enabled": true },
        { "model": "deepseek-reasoner", "max_steps": 3, "tools_enabled": false }
      ],
      "summary_model": "openai:gpt-4o-mini",
      "synthesis_model": "anthropic:claude-sonnet-4-5"
    }
  }'
```

#### Anthropic Protocol (`POST /v1/messages`)

```bash
curl http://127.0.0.1:8787/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: sk-ant-your-key" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "claude-sonnet-4-5:pro(n=4,steps=4,tools=off)",
    "max_tokens": 8192,
    "stream": true,
    "messages": [
      {"role": "user", "content": "Construct a rigorous proof and verify all boundary cases."}
    ]
  }'
```

### 3. HTTP Request Headers (No JSON Schema Changes)

| Header | Example | Description |
| --- | --- | --- |
| `X-Pro-Parallelism` | `6` | Parallel exploration routes (`1..=16`) |
| `X-Pro-Max-Steps` | `4` | Global max steps per route |
| `X-Pro-Tools` | `false` | Global tool enablement (`true`/`false`/`on`/`off`) |
| `X-Pro-Communication` | `true` | Inter-route status & counterexample messaging |
| `X-Pro-Models` | `anthropic:claude-sonnet-4-5,openai:gpt-5.4` | Comma-separated model pool |
| `X-Pro-Reasoning-Effort` | `high` | Reasoning effort passed to OpenAI-compatible upstreams |
| `X-Pro-Thinking-Budget` | `12000` | Extended thinking budget for Anthropic upstreams |
| `X-Pro-Summary-Model` | `openai:gpt-4o-mini` | Override summary model |
| `X-Pro-Synthesis-Model` | `anthropic:claude-opus-4-6` | Override final synthesis model |
| `X-Pro-Locale` | `en` | Override internal collaboration prompt locale (`zh` \| `en`) |
| `X-Pro-Policy` | `adaptive` | Reasoning policy (`best_of_n` \| `fixed_peer` \| `adaptive`) |
| `X-Pro-Initial-Routes` | `4` | Initial parallel routes (`1..=16`) |
| `X-Pro-Max-Routes` | `16` | Maximum dynamic routes under `adaptive` policy (`1..=16`) |
| `X-Pro-Initial-Depth` | `6` | Initial per-route max step depth |
| `X-Pro-Token-Budget` | `884736` | Hard total token cap across exploration & summaries |
| `X-Pro-Max-Cost-Usd` | `2.0` | Hard estimated USD spend cap |
| `X-Pro-Independent-Explore-Ms` | `4000` | Independent exploration window (ms) before peer broadcasting |
| `X-Upstream-Api-Key` | `sk-...` | Pass caller's own upstream provider key alongside gateway `PRO_API_KEY` |
| `X-Upstream-Base-Url` | `https://api.example.com/v1` | Custom upstream URL (only allowed when `--allow-custom-base-url` is enabled) |
| `X-Upstream-Format` | `openai` | Force upstream protocol (`auto` \| `openai` \| `anthropic`) |

---

## Embedding as a Rust Library

Add `pro-api` to your `Cargo.toml` and either mount the Axum router or drive `spawn_pro_turn` directly with a custom `ToolExecutor`:

```rust
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use pro_api::{
    AppState, HttpUpstreamClient, NoopToolExecutor, ProMessage, ProStreamEvent, ProTurnInput,
    ServerConfig, build_router, spawn_pro_turn,
};

async fn run_embedded() -> Result<(), String> {
    let config = ServerConfig {
        upstream_api_key: Some(std::env::var("UPSTREAM_API_KEY").unwrap_or_default()),
        ..ServerConfig::default()
    };

    // Option A: Mount the full OpenAI + Anthropic Axum router
    let _router = build_router(AppState::from_config(config.clone()));

    // Option B: Consume ProStreamEvent directly
    let plan = config.resolve_turn_plan(
        "deepseek-reasoner:pro(n=4,steps=4)",
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )?;

    let mut rx = spawn_pro_turn(ProTurnInput {
        plan,
        system: None,
        initial_messages: vec![ProMessage::user_text("Verify the inequality boundary cases.")],
        upstream: Arc::new(HttpUpstreamClient::new()),
        tool_executor: Arc::new(NoopToolExecutor),
        cancel: CancellationToken::new(),
    });

    while let Some(event) = rx.recv().await {
        match event {
            ProStreamEvent::SummaryDelta(s) | ProStreamEvent::SynthesisReasoningDelta(s) => eprint!("{s}"),
            ProStreamEvent::AnswerDelta(a) => print!("{a}"),
            ProStreamEvent::ToolCallDelta(_) => {}
            ProStreamEvent::Done { .. } => break,
            ProStreamEvent::Error(e) => return Err(e),
            ProStreamEvent::Usage(_) => {}
        }
    }
    Ok(())
}
```

Use `spawn_pro_turn_with_options` with `ProTurnOptions::client_tools` and `client_tool_choice` to expose client functions to final synthesis. Accumulate `ToolCallDelta` fragments by `index` and execute completed calls after `Done` reports `StopReason::ToolCalls`. For the next turn, include the assistant call and tool result in `initial_messages` with the original call ID in `ToolCall.id` and `ToolResult.tool_call_id`.

The standalone endpoints accept client functions through `tools` and `tool_choice`. OpenAI streams `delta.tool_calls`. Anthropic streams `tool_use` blocks with `input_json_delta` events. For a tool-only turn, the response carries the calls and a `tool_calls` or `tool_use` finish reason. Exploration retains its separate coordinator tools and configured `ToolExecutor`. On Anthropic upstreams, forced tool choice uses synthesis with extended thinking disabled.

In-process inference adapters implement `UpstreamClient` and use `ServerConfig::resolve_local_turn_plan` with their available model IDs. Override `stream_synthesis` to apply generation settings specific to the final stage and to support forced tool choice. Dropping the event receiver or cancelling the turn token cancels the running turn.

---

## Public Deployment & Security Hardening

Pro-API ships with defense-in-depth defaults for public internet deployments:

1. **Non-Loopback Authentication Guard**:
   Binding to any non-loopback address (anything other than `127.0.0.1`, `::1`, or `localhost`, such as `0.0.0.0:8787`) **refuses to start** unless `PRO_API_KEY` is configured (or `--allow-unauthenticated-public` is explicitly passed).
2. **Gateway Key & Upstream Credential Isolation**:
   When `PRO_API_KEY` is set, the caller's gateway token (`Authorization: Bearer <PRO_API_KEY>` / `x-api-key`) is **never** forwarded to upstream LLM providers. Configure server-side `UPSTREAM_API_KEY` / `ANTHROPIC_API_KEY`, or let callers supply their own provider credential separately via the `X-Upstream-Api-Key` header.
3. **SSRF Protection**:
   Caller-supplied base URL overrides (`X-Upstream-Base-Url` and `pro.routes[].base_url`) are **disabled by default**. Even when `--allow-custom-base-url` (`PRO_ALLOW_CUSTOM_BASE_URL=true`) is enabled, Pro-API restricts schemes to `http`/`https` and resolves + blocks loopback (`127.0.0.0/8`, `::1`, `localhost`), link-local (`169.254.0.0/16`, `fe80::/10`), and private ranges (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `fc00::/7`).
4. **Request Body Size Limit & Streaming Stability**:
   Axum enforces a `16 MiB` request body limit (`DefaultBodyLimit::max(16 * 1024 * 1024)`), and both OpenAI and Anthropic SSE streams emit `: keep-alive` comment frames every 15 seconds of idle exploration so Nginx / Cloudflare / ALB proxies do not drop long-running reasoning turns.
5. **Local Python Verifier Off by Default**:
   `--enable-python-tool` defaults to `false`. Only enable it inside an isolated container or trusted environment.

### Example Production Launch

```bash
PRO_API_BIND=0.0.0.0:8787 \
PRO_API_KEY=your-strong-gateway-secret \
UPSTREAM_BASE_URL=https://api.openai.com/v1 \
UPSTREAM_API_KEY=sk-... \
ANTHROPIC_API_KEY=sk-ant-... \
./pro-api
```

---

## License

Licensed under the [MIT License](LICENSE) © 2026 Proton1917.
