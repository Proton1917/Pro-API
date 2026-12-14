# Pro-API

[English](README.md) | 简体中文

[![CI](https://github.com/Proton1917/Pro-API/actions/workflows/ci.yml/badge.svg)](https://github.com/Proton1917/Pro-API/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

纯 Rust 实现的独立 **Test-time Compute Runtime（推理时计算运行时）** 与 **OpenAI / Anthropic 双协议协作推理 API 网关**（单二进制零外部运行时依赖，同时可作为 Rust 库 `pro_api` 嵌入其他项目）。

对外同时提供 **OpenAI Chat Completions (`/v1/chat/completions`)** 与 **Anthropic Messages (`/v1/messages`)** 两种标准接口；上游支持 OpenAI 兼容厂商（OpenAI、DeepSeek、OpenRouter、xAI、vLLM 等）、Anthropic 官方/代理接口，并支持在同一轮推理中跨协议异构混跑。

> 架构设计详述见 [docs/ARCHITECTURE_V2.md](docs/ARCHITECTURE_V2.md)（含单状态事件循环、全局命题证据图、硬预算账本与等预算消融评测方法）。

---

## 核心工作流示意图

```mermaid
flowchart LR
    Client["客户端 (OpenAI / Anthropic SDK)"] -->|"/v1/chat/completions 或 /v1/messages"| Gateway["Pro-API 网关<br/>鉴权 · SSRF 拦截 · 16MB 限流"]
    Gateway --> Planner["路由与调制规划器<br/>模型 DSL + X-Pro-* 请求头 + pro JSON"]
    Planner --> Coord["ProCoordinator 协调器<br/>公共看板 · 同伴收件箱 · Singleflight 去重"]

    Coord --> R1["探索路线 1 (如 Claude)<br/>独立步数 · 工具 · 思考预算"]
    Coord --> R2["探索路线 2 (如 GPT)<br/>独立步数 · 工具 · 推理力度"]
    Coord --> RN["探索路线 N (1..=16)<br/>独立深度与通信模式"]

    R1 <-->|"近况更新与反例核查"| Coord
    R2 <-->|"近况更新与反例核查"| Coord
    RN <-->|"近况更新与反例核查"| Coord

    Coord --> Summary["摘要模型<br/>阶段思考摘要 → thinking / reasoning_content"]
    Coord --> Synth["汇总裁决模型<br/>综合反例与证据 → text / content"]

    Summary --> SSE["流式 SSE（含 15s keep-alive 心跳）<br/>或非流式 JSON 响应"]
    Synth --> SSE
    SSE --> Client
```

### 核心特性

- **可插拔推理策略（`best_of_n` / `fixed_peer` / `adaptive`）**：
  - `best_of_n`：纯独立并行采样对照基线，便于开展等预算消融评测。
  - `fixed_peer`：固定路数同侪协作推理（完全兼容 v0.1 默认行为）。
  - `adaptive`：动态推理拓扑（`initial_routes` → `max_routes`）、共享**全局命题与证据依赖图**，以及由内核调度器控制的阻塞引理动态扩容。
- **全局命题与证据依赖图 + 证据分级**：路线通过极简高信噪比工具 `propose_claim`、`refute_claim`、`query_graph` 协作维护命题 DAG；相近命题自动去重合并，命题被反例证伪后自动级联标脏所有下游依赖命题并通知受影响路线。确定性验证器 / 代码验算结果拥有高于未验证共识的证据权重。
- **硬预算账本与独立探索窗口**：支持 `total_token_budget`、`max_cost_usd`、`max_explore_ms` 三重硬约束，触达上限后优雅中止探索并进入最终汇总；支持 `independent_explore_ms` 保留早期独立探索窗口，防止过早锚定丢失多样性。
- **单状态所有者事件循环**：由主事件循环独占所有路线历史与状态变更，被反例抢占或中止的旧步骤绝不会覆盖新步骤的历史记录。
- **动态并行路数（`1..=16`）与逐路独立调制**：支持全局及单路线独立配置步数深度 `max_steps` / `initial_depth`、工具开关、通信模式（`inline` / `tools` / `draft`）、`thinking_budget`、`reasoning_effort`、`temperature` 与 `max_tokens`。
- **异构多模型协作与 Singleflight 去重**：支持 Claude、GPT、DeepSeek 混跑协作；相同参数的验算工具跨路线只执行一次并共享结果。
- **中英文提示词自适应与双协议 15s SSE 心跳保活**：自动按用户问题语言切换中英文协作提示词与工具描述（支持 `pro.locale` 显式覆盖），并在 OpenAI 与 Anthropic 流式通路上输出 `: keep-alive` 保活帧。

---

## 快速开始

### 从源码构建

需要 Rust `1.88+`（edition 2024）。

```bash
git clone https://github.com/Proton1917/Pro-API.git
cd Pro-API
cargo build --release
```

### 本地启动

```bash
UPSTREAM_BASE_URL=https://api.deepseek.com/v1 \
UPSTREAM_API_KEY=sk-your-openai-compatible-key \
ANTHROPIC_API_KEY=sk-ant-your-anthropic-key \
./target/release/pro-api --bind 127.0.0.1:8787
```

若希望探索阶段允许模型调用内置本地 Python 3 做数值/反例验算，附加 `--enable-python-tool`。

健康检查：

```bash
curl http://127.0.0.1:8787/healthz
```

---

## 启动参数与环境变量

| CLI 参数 | 环境变量 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `--bind` | `PRO_API_BIND` | `127.0.0.1:8787` | 监听地址。监听非回环地址时必须配置 `PRO_API_KEY`，否则拒绝启动（除非显式传入 `--allow-unauthenticated-public`）。 |
| `--server-api-key` | `PRO_API_KEY` | *（无）* | 网关访问密钥（校验 `Authorization: Bearer` 或 `x-api-key`）。与上游厂商凭据严格隔离。 |
| `--upstream-base-url` | `UPSTREAM_BASE_URL` | `https://api.openai.com/v1` | 默认 OpenAI 兼容上游地址。 |
| `--upstream-api-key` | `UPSTREAM_API_KEY` | *（无）* | 默认 OpenAI 兼容上游 API Key。 |
| `--anthropic-base-url` | `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | 默认 Anthropic 上游地址。 |
| `--anthropic-api-key` | `ANTHROPIC_API_KEY` | *（无）* | 默认 Anthropic 上游 API Key（未设时回退到 `UPSTREAM_API_KEY`）。 |
| `--upstream-format` | `UPSTREAM_FORMAT` | `auto` | 上游协议识别：`auto`（自动识别 `claude-*` / `anthropic:*`）、`openai`、`anthropic`。 |
| `--default-parallelism` | `PRO_DEFAULT_PARALLELISM` | `4` | 全局默认并行路数（`1..=16`）。 |
| `--default-max-steps` | `PRO_DEFAULT_MAX_STEPS` | `6` | 全局默认每路最大探索步数。 |
| `--default-tools-enabled` | `PRO_DEFAULT_TOOLS_ENABLED` | `true` | 全局默认是否启用外部/验算工具。 |
| `--default-models` | `PRO_DEFAULT_MODELS` | *（无）* | 逗号分隔的默认多模型池，按轮询分配给各条路线。 |
| `--summary-model` | `SUMMARY_MODEL` | *（无）* | 提炼阶段思考摘要的轻量模型（未设时复用汇总模型）。 |
| `--summary-base-url` | `SUMMARY_BASE_URL` | *（无）* | 摘要模型独立上游地址。 |
| `--summary-api-key` | `SUMMARY_API_KEY` | *（无）* | 摘要模型独立 API Key。 |
| `--enable-python-tool` | `PRO_ENABLE_PYTHON_TOOL` | `false` | 启用内置本地 Python 3 验算工具（`python_execute`）。 |
| `--anthropic-thinking-budget` | `PRO_ANTHROPIC_THINKING_BUDGET` | `8192` | Anthropic 扩展思考默认单步 token 预算。 |
| `--allow-custom-base-url` | `PRO_ALLOW_CUSTOM_BASE_URL` | `false` | 允许调用方通过 `X-Upstream-Base-Url` 或 `pro.routes[].base_url` 指定上游地址（开启后仍强制执行 SSRF 校验）。 |
| `--allow-unauthenticated-public` | `PRO_ALLOW_UNAUTHENTICATED_PUBLIC` | `false` | 显式放行无 `PRO_API_KEY` 监听非回环地址（仅限受信内网）。 |

---

## 三种参数调制方式（可叠加使用）

优先级顺序：**模型名 DSL < HTTP `X-Pro-*` 请求头 < JSON `"pro"` 请求体**。

### 1. 模型名内联 DSL（零改代码，兼容所有仅支持填模型名的客户端）

- 默认四路 Pro：`deepseek-reasoner:pro` 或 `claude-sonnet-4-5:pro`
- 动态拓扑 + 硬预算控制：`deepseek-reasoner:pro(n=4,max_routes=12,steps=6,policy=adaptive,tokens=200000)`
- 调制并行数、深度、工具、同伴通信与语言：`deepseek-reasoner:pro(n=6,steps=4,tools=off,comm=on,locale=zh)`
- 异构多模型并行：`pro[anthropic:claude-sonnet-4-5,openai:gpt-5.4,deepseek-reasoner](n=6,steps=5,tools=on)`

支持的 DSL 键：`n`/`parallelism`/`routes`、`max_routes`/`max_n`、`steps`/`depth`/`max_steps`、`policy`（`best_of_n` | `fixed_peer` | `adaptive`）、`tokens`/`token_budget`、`cost`/`max_cost`、`tools`、`comm`/`communication`、`effort`、`budget`、`locale`/`lang`。

### 2. 请求体 `"pro"` JSON 字段（最精细，支持动态运行时与逐路独立配置）

#### 自适应推理时计算运行时 (`POST /v1/chat/completions`)

```bash
curl http://127.0.0.1:8787/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-your-key" \
  -d '{
    "model": "deepseek-reasoner",
    "stream": true,
    "messages": [
      {"role": "user", "content": "设正实数满足 a+b+c=3，判断 (ab)^(4/3)+(bc)^(4/3)+(ca)^(4/3) >= 3 是否恒成立"}
    ],
    "pro": {
      "policy": "adaptive",
      "initial_routes": 4,
      "max_routes": 16,
      "initial_depth": 6,
      "total_token_budget": 884736,
      "max_cost_usd": 2.0,
      "independent_explore_ms": 4000,
      "locale": "zh",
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

#### Anthropic 协议 (`POST /v1/messages`)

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
      {"role": "user", "content": "给出严谨证明并逐一核查所有边界情形"}
    ]
  }'
```

### 3. HTTP 请求头（不改请求 JSON 结构）

| 请求头 | 示例值 | 说明 |
| --- | --- | --- |
| `X-Pro-Parallelism` | `6` | 并行探索路数（`1..=16`） |
| `X-Pro-Max-Steps` | `4` | 全局每路最大探索步数 |
| `X-Pro-Tools` | `false` | 全局工具开关（`true`/`false`/`on`/`off`） |
| `X-Pro-Communication` | `true` | 同伴状态与反例通信开关 |
| `X-Pro-Models` | `anthropic:claude-sonnet-4-5,openai:gpt-5.4` | 逗号分隔的多模型并行池 |
| `X-Pro-Reasoning-Effort` | `high` | OpenAI 兼容上游的推理力度 |
| `X-Pro-Thinking-Budget` | `12000` | Anthropic 上游扩展思考预算 |
| `X-Pro-Summary-Model` | `openai:gpt-4o-mini` | 指定阶段摘要模型 |
| `X-Pro-Synthesis-Model` | `anthropic:claude-opus-4-6` | 指定最终汇总模型 |
| `X-Pro-Locale` | `zh` | 指定后台协作提示词语言（`zh` \| `en`） |
| `X-Pro-Policy` | `adaptive` | 推理策略（`best_of_n` \| `fixed_peer` \| `adaptive`） |
| `X-Pro-Initial-Routes` | `4` | 初始并行路数（`1..=16`） |
| `X-Pro-Max-Routes` | `16` | `adaptive` 策略下允许动态扩容的最大并行路数（`1..=16`） |
| `X-Pro-Initial-Depth` | `6` | 初始每路最大探索步数 |
| `X-Pro-Token-Budget` | `884736` | 探索与摘要阶段全局总 token 硬上限 |
| `X-Pro-Max-Cost-Usd` | `2.0` | 全局预估美元费用硬上限 |
| `X-Pro-Independent-Explore-Ms` | `4000` | 独立探索窗口（毫秒），结束后再放行跨路线通信 |
| `X-Upstream-Api-Key` | `sk-...` | 携带网关 `PRO_API_KEY` 时单独透传调用方自己的上游 Key |
| `X-Upstream-Base-Url` | `https://api.example.com/v1` | 自定义上游地址（需服务端开启 `--allow-custom-base-url`） |
| `X-Upstream-Format` | `openai` | 强制指定上游协议（`auto` \| `openai` \| `anthropic`） |

---

## 作为 Rust 库直接嵌入

在 `Cargo.toml` 中引入 `pro-api`，可直接挂载 `build_router(state)`，也可实现自定义 `ToolExecutor` 后调用 `spawn_pro_turn` 消费 `ProStreamEvent` 事件流：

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

    // 方式一：直接挂载完整的 OpenAI + Anthropic Axum 路由
    let _router = build_router(AppState::from_config(config.clone()));

    // 方式二：直接调用引擎消费流式事件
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
        initial_messages: vec![ProMessage::user_text("核查不等式的边界取等条件。")],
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

需要让最终汇总调用客户端函数时，使用 `spawn_pro_turn_with_options`，在 `ProTurnOptions` 中填写 `client_tools` 和 `client_tool_choice`。按 `index` 拼接 `ToolCallDelta` 的片段，收到 `StopReason::ToolCalls` 的 `Done` 事件后执行函数。下一轮把助手调用及工具结果放入 `initial_messages`，在 `ToolCall.id` 和 `ToolResult.tool_call_id` 中沿用原调用 ID。

独立网关通过 `tools` 和 `tool_choice` 接收客户端函数。OpenAI 流通过 `delta.tool_calls` 返回调用，Anthropic 流通过 `tool_use` 内容块和 `input_json_delta` 事件返回调用。纯工具响应携带调用及对应的 `tool_calls` 或 `tool_use` 停止原因。探索阶段使用内部协作工具和已配置的 `ToolExecutor`。上游为 Anthropic 时，强制工具选择会关闭汇总阶段的扩展思考。

在进程内接入推理时，实现 `UpstreamClient`，并将运行时提供的模型 ID 传给 `ServerConfig::resolve_local_turn_plan`。通过 `stream_synthesis` 应用最终汇总专用的生成参数及强制工具选择。释放事件接收端或取消请求令牌都会取消当前请求。

---

## 公网部署安全说明

Pro-API 默认采用面向公网部署的纵深安全策略：

1. **公网无鉴权监听保护**：当 `--bind` 为非回环地址（如 `0.0.0.0:8787`）且未设置 `PRO_API_KEY` 时，程序启动阶段直接报错退出，防止裸奔暴露；若在受控内网确实需要无鉴权监听，需显式传入 `--allow-unauthenticated-public`。
2. **网关鉴权与上游凭据严格隔离**：配置 `PRO_API_KEY` 后，客户端发来的网关密钥（`Authorization: Bearer` / `x-api-key`）绝不会回退发送给外部上游厂商。服务端可在环境变量中配置 `UPSTREAM_API_KEY` / `ANTHROPIC_API_KEY`，或允许客户端在携带网关密钥的同时通过 `X-Upstream-Api-Key` 请求头透传自己的上游 Key。
3. **SSRF 拦截**：默认禁止客户端通过 `X-Upstream-Base-Url` 或 `pro.routes[].base_url` 覆盖上游地址。即使显式开启 `--allow-custom-base-url`（`PRO_ALLOW_CUSTOM_BASE_URL=true`），也会严格限定仅允许 `http`/`https` 协议，并解析拦截回环地址（`127.0.0.0/8`、`::1`、`localhost`）、链路本地地址（`169.254.0.0/16`、`fe80::/10`）及私网地址（`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`、`fc00::/7`）。
4. **请求体限流与长连接保活**：Axum 路由默认限制单次请求体最大 `16 MiB`（`DefaultBodyLimit::max(16 * 1024 * 1024)`）；OpenAI 与 Anthropic 流式通路空闲超过 15 秒自动输出 `: keep-alive` 注释帧，防止 Nginx / Cloudflare / ALB 断连。
5. **本地 Python 验算工具默认关闭**：`--enable-python-tool` 默认为 `false`，仅建议在隔离容器或受信环境中开启。

### 生产环境启动示例

```bash
PRO_API_BIND=0.0.0.0:8787 \
PRO_API_KEY=your-strong-gateway-secret \
UPSTREAM_BASE_URL=https://api.openai.com/v1 \
UPSTREAM_API_KEY=sk-... \
ANTHROPIC_API_KEY=sk-ant-... \
./pro-api
```

---

## 开源许可证

本项目基于 [MIT License](LICENSE) 开源 © 2026 Proton1917。
