use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use async_trait::async_trait;
use axum::{
    Json, Router,
    body::Body,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::Response,
    routing::post,
};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use pro_api::{
    AppState, ClaimGraph, ClaimStatus, EvidenceTier, ProCoordinator, ProUsage, PromptLocale,
    ReasoningPolicyKind, ServerConfig, ToolExecutor, ToolResolution, UpstreamFormatArg,
    build_router,
    coordinator::{
        CommunicationMode, CoordinatorAction, CoordinatorConfig, CoordinatorRouteSpec,
        ProRequestControls, RouteOverrideSpec,
    },
    is_loopback_bind, parse_model_dsl,
    scanner::RouteId,
    tools::coordinator_builtin_tools,
    types::{ProToolDefinition, UpstreamProtocol},
    validate_custom_base_url,
};

struct CountingEchoTool(Arc<AtomicUsize>);

#[async_trait]
impl ToolExecutor for CountingEchoTool {
    fn definitions(&self) -> Vec<ProToolDefinition> {
        vec![ProToolDefinition {
            name: "python_execute".to_owned(),
            description: Some("Verify math".to_owned()),
            parameters: json!({
                "type": "object",
                "properties": { "code": { "type": "string" } },
                "required": ["code"]
            }),
        }]
    }

    async fn execute(
        &self,
        _tool_name: &str,
        args: Value,
        _cancel: CancellationToken,
    ) -> Result<String, String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        Ok(format!("VERIFIED({})", args["code"].as_str().unwrap_or("")))
    }
}

#[test]
fn parses_model_dsl_and_modulates_per_route_depth_models_and_tools() {
    let (primary, dsl) = parse_model_dsl(
        "pro[anthropic:claude-sonnet-4-5,openai:gpt-5.4,deepseek-reasoner](n=6,steps=5,tools=off,effort=high)",
    );
    assert_eq!(primary, "anthropic:claude-sonnet-4-5");
    assert_eq!(dsl.parallelism, Some(6));
    assert_eq!(dsl.max_steps, Some(5));
    assert_eq!(dsl.tools_enabled, Some(false));
    assert_eq!(dsl.reasoning_effort.as_deref(), Some("high"));

    let cfg = ServerConfig {
        upstream_api_key: Some("sk-openai".to_owned()),
        anthropic_api_key: Some("sk-ant".to_owned()),
        ..ServerConfig::default()
    };

    let plan = cfg
        .resolve_turn_plan(
            "pro[anthropic:claude-sonnet-4-5,openai:gpt-5.4,deepseek-reasoner](n=6,steps=4,tools=off)",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .expect("plan resolves");

    assert_eq!(plan.routes.len(), 6);
    assert_eq!(
        plan.routes[0].endpoint.protocol,
        UpstreamProtocol::Anthropic
    );
    assert_eq!(plan.routes[0].endpoint.wire_model, "claude-sonnet-4-5");
    assert_eq!(plan.routes[1].endpoint.protocol, UpstreamProtocol::OpenAi);
    assert_eq!(plan.routes[1].endpoint.wire_model, "gpt-5.4");
    assert_eq!(plan.routes[2].endpoint.wire_model, "deepseek-reasoner");
    assert_eq!(plan.routes[2].communication_mode, CommunicationMode::Inline);
    assert!(
        plan.routes
            .iter()
            .all(|r| r.max_steps == 4 && !r.tools_enabled)
    );
}

#[test]
fn local_pro_plan_uses_loaded_model_and_preserves_control_precedence() {
    let model = "qwen4-35b-a3b".to_owned();
    let mut headers = HeaderMap::new();
    headers.insert("x-pro-parallelism", HeaderValue::from_static("4"));
    headers.insert("x-pro-max-steps", HeaderValue::from_static("3"));
    let controls = ProRequestControls {
        parallelism: Some(2),
        summary_model: Some(model.clone()),
        ..ProRequestControls::default()
    };

    let plan = ServerConfig::default()
        .resolve_local_turn_plan(
            "qwen4-35b-a3b:pro(n=6,steps=5)",
            std::slice::from_ref(&model),
            Some(&headers),
            Some(controls),
            None,
            None,
            None,
            None,
        )
        .expect("local plan resolves without upstream credentials");

    assert_eq!(plan.routes.len(), 2);
    assert!(plan.routes.iter().all(|route| route.max_steps == 3));
    assert!(
        plan.routes
            .iter()
            .all(|route| route.endpoint.wire_model == model)
    );
    assert_eq!(plan.summary_endpoint.wire_model, model);
    assert_eq!(plan.synthesis_endpoint.wire_model, model);
}

#[test]
fn local_pro_plan_requires_a_local_model_and_endpoint() {
    let models = ["qwen4-35b-a3b".to_owned()];
    let config = ServerConfig::default();
    let external_model = ProRequestControls {
        synthesis_model: Some("openai:gpt-5.4".to_owned()),
        ..ProRequestControls::default()
    };
    let rejected_model = config.resolve_local_turn_plan(
        "qwen4-35b-a3b",
        &models,
        None,
        Some(external_model),
        None,
        None,
        None,
        None,
    );
    assert!(
        rejected_model
            .unwrap_err()
            .contains("unavailable for local Pro")
    );

    let mut headers = HeaderMap::new();
    headers.insert(
        "x-upstream-base-url",
        HeaderValue::from_static("https://api.openai.com/v1"),
    );
    let rejected_endpoint = config.resolve_local_turn_plan(
        "qwen4-35b-a3b",
        &models,
        Some(&headers),
        None,
        None,
        None,
        None,
        None,
    );
    assert!(
        rejected_endpoint
            .unwrap_err()
            .contains("upstream endpoint overrides")
    );
}

#[test]
fn coordinator_supports_six_routes_with_independent_step_depths() {
    let specs: Vec<CoordinatorRouteSpec> = (0..6)
        .map(|i| CoordinatorRouteSpec {
            // Route R1 has depth 1 (cannot continue), R2..R6 have depth 3.
            max_steps: if i == 0 { 1 } else { 3 },
            model_label: format!("model-{i}"),
            communication_mode: CommunicationMode::Inline,
        })
        .collect();
    let controls = ProRequestControls {
        parallelism: Some(6),
        min_explore_ms: Some(10.0),
        ..Default::default()
    };
    let mut coord = ProCoordinator::new(CoordinatorConfig::from_controls(
        "验证六路异构推演".to_owned(),
        specs,
        &controls,
    ));

    let initial = coord.poll_next_actions(0.0);
    assert_eq!(initial.len(), 6);
    assert!(
        coord
            .system_prompt_for_route(RouteId(0))
            .contains("R1、R2、R3、R4、R5、R6")
    );

    // R2 sends a counterexample to R1 and R5. R1 has max_steps=1 so it settles after step 0; R5 continues to step 1!
    let _ = coord.push_reasoning_batch(
        RouteId(1),
        0,
        "<send to=\"R1,R5\" kind=\"counterexample\">边界 x=0 反例</send>",
        5.0,
    );
    let r1_after = coord.complete_route_step(RouteId(0), 0, "初稿", 15.0);
    assert!(r1_after.is_empty());

    let r5_after = coord.complete_route_step(RouteId(4), 0, "", 20.0);
    assert!(r5_after.iter().any(|a| matches!(
        a,
        pro_api::CoordinatorAction::StartStep { route, step_index: 1, .. } if *route == RouteId(4)
    )));
}

#[tokio::test]
async fn e2e_openai_and_anthropic_endpoints_with_heterogeneous_upstreams_and_tool_toggle() {
    // 1. Start mock upstream supporting BOTH /v1/chat/completions (OpenAI) AND /v1/messages (Anthropic)!
    let openai_calls = Arc::new(AtomicUsize::new(0));
    let anthropic_calls = Arc::new(AtomicUsize::new(0));
    let saw_signature_replay = Arc::new(AtomicUsize::new(0));
    let route_without_tools_count = Arc::new(AtomicUsize::new(0));

    let oa_c = Arc::clone(&openai_calls);
    let no_tools_c = Arc::clone(&route_without_tools_count);
    let ant_c = Arc::clone(&anthropic_calls);
    let sig_c = Arc::clone(&saw_signature_replay);

    let mock_upstream = Router::new()
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let oa_c = Arc::clone(&oa_c);
                let no_tools_c = Arc::clone(&no_tools_c);
                async move {
                    oa_c.fetch_add(1, Ordering::SeqCst);
                    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    let prompt_str = body.to_string();

                    if !is_stream {
                        // Summary generation call
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(
                                json!({
                                    "choices": [{
                                        "message": { "content": "**核验边界反例** 代入端点确认原不等式存在反例。" }
                                    }],
                                    "usage": { "prompt_tokens": 20, "completion_tokens": 12 }
                                })
                                .to_string(),
                            ))
                            .unwrap();
                    }

                    if body.get("tools").is_none() && !prompt_str.contains("多路并行深度探索") {
                        no_tools_c.fetch_add(1, Ordering::SeqCst);
                    }

                    let sse = if prompt_str.contains("多路并行深度探索") {
                        concat!(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"综合异构模型推演：最终答案为 42。\"}}]}\n\n",
                            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":15}}\n\n",
                            "data: [DONE]\n\n"
                        )
                    } else {
                        concat!(
                            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"<status>OpenAI 路线检验对称点</status> 推导完毕\"}}]}\n\n",
                            "data: {\"choices\":[{\"delta\":{\"content\":\"候选解为 42\"}}]}\n\n",
                            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":10,\"completion_tokens_details\":{\"reasoning_tokens\":6}}}\n\n",
                            "data: [DONE]\n\n"
                        )
                    };

                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap()
                }
            }),
        )
        .route(
            "/v1/messages",
            post(move |Json(body): Json<Value>| {
                let ant_c = Arc::clone(&ant_c);
                let sig_c = Arc::clone(&sig_c);
                async move {
                    ant_c.fetch_add(1, Ordering::SeqCst);
                    let body_str = body.to_string();
                    let has_tool_result = body_str.contains("\"tool_result\"");
                    if has_tool_result && body_str.contains("\"sig_claude_step0\"") {
                        sig_c.fetch_add(1, Ordering::SeqCst);
                    }

                    // Check if external python_execute tool is exposed on this route.
                    let has_python_tool = body
                        .get("tools")
                        .and_then(Value::as_array)
                        .is_some_and(|arr| {
                            arr.iter()
                                .any(|t| t.get("name").and_then(Value::as_str) == Some("python_execute"))
                        });

                    let sse = if body_str.contains("多路并行深度探索") {
                        concat!(
                            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":60,\"output_tokens\":1}}}\n\n",
                            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Claude 综合汇总：经 Python 验算确认答案为 42。\"}}\n\n",
                            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":18}}\n\n",
                            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
                        )
                    } else if has_python_tool && !has_tool_result {
                        concat!(
                            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":40,\"output_tokens\":1}}}\n\n",
                            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
                            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"先跑 Python 验算 6*7\"}}\n\n",
                            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig_claude_step0\"}}\n\n",
                            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"python_execute\",\"input\":{}}}\n\n",
                            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"code\\\":\\\"6*7\\\"}\"}}\n\n",
                            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
                            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":12}}\n\n",
                            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
                        )
                    } else {
                        concat!(
                            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":45,\"output_tokens\":1}}}\n\n",
                            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_sub\",\"name\":\"submit_candidate\",\"input\":{}}}\n\n",
                            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"answer\\\":\\\"42\\\",\\\"evidence\\\":\\\"6*7=42\\\",\\\"confidence\\\":\\\"high\\\"}\"}}\n\n",
                            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":14}}\n\n",
                            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
                        )
                    };

                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap()
                }
            }),
        );

    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(mock_listener, mock_upstream).await.unwrap();
    });

    // 2. Start pro-api server backed by our mock upstream + CountingEchoTool
    let tool_exec_counter = Arc::new(AtomicUsize::new(0));
    let pro_cfg = ServerConfig {
        upstream_base_url: format!("http://{mock_addr}/v1"),
        upstream_api_key: Some("test-oa-key".to_owned()),
        anthropic_base_url: format!("http://{mock_addr}"),
        anthropic_api_key: Some("test-ant-key".to_owned()),
        upstream_format: UpstreamFormatArg::Auto,
        summary_model: Some("openai:gpt-4o-mini".to_owned()),
        ..ServerConfig::default()
    };
    let state = AppState::with_custom_backends(
        pro_cfg,
        Arc::new(pro_api::HttpUpstreamClient::new()),
        Arc::new(CountingEchoTool(Arc::clone(&tool_exec_counter))),
    );
    let pro_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pro_addr = pro_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(pro_listener, build_router(state))
            .await
            .unwrap();
    });

    let client = reqwest::Client::new();

    // 3. Test Downstream Anthropic `/v1/messages` (stream: true) with heterogeneous 3-route config:
    //    - Route 0: Anthropic Claude (tools_enabled: true, max_steps: 3)
    //    - Route 1: Anthropic Claude (tools_enabled: true, max_steps: 3 -> deduplicates python_execute with Route 0!)
    //    - Route 2: OpenAI DeepSeek (tools_enabled: false, communication_mode: draft, max_steps: 1)
    let ant_resp = client
        .post(format!("http://{pro_addr}/v1/messages"))
        .header("x-api-key", "caller-key")
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "claude-sonnet-4-5:pro",
            "max_tokens": 4096,
            "stream": true,
            "messages": [{ "role": "user", "content": "计算 6 乘以 7 并交叉验算" }],
            "pro": {
                "parallelism": 3,
                "first_summary_ms": 5.0,
                "min_explore_ms": 5.0,
                "routes": [
                    { "model": "anthropic:claude-sonnet-4-5", "max_steps": 3, "tools_enabled": true },
                    { "model": "anthropic:claude-sonnet-4-5", "max_steps": 3, "tools_enabled": true },
                    { "model": "openai:deepseek-reasoner", "max_steps": 1, "tools_enabled": false, "communication_mode": "draft" }
                ],
                "synthesis_model": "anthropic:claude-sonnet-4-5"
            }
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(ant_resp.status(), StatusCode::OK);
    let ant_sse_body = ant_resp.text().await.unwrap();
    assert!(ant_sse_body.contains("event: message_start"));
    assert!(ant_sse_body.contains("\"type\":\"thinking_delta\""));
    assert!(ant_sse_body.contains("**核验边界反例**"));
    assert!(ant_sse_body.contains("Claude 综合汇总：经 Python 验算确认答案为 42。"));
    assert!(ant_sse_body.contains("event: message_stop"));

    // Verify Python tool was deduplicated across the two parallel Claude routes (executed only ONCE!),
    // Anthropic thinking signature was replayed on tool continuation, and Route 2 had tools disabled!
    assert_eq!(tool_exec_counter.load(Ordering::SeqCst), 1);
    assert!(saw_signature_replay.load(Ordering::SeqCst) >= 1);
    assert!(route_without_tools_count.load(Ordering::SeqCst) >= 1);

    // 4. Test Downstream OpenAI `/v1/chat/completions` (stream: true) using inline model DSL (`n=2,steps=2,tools=off`)
    let oa_resp = client
        .post(format!("http://{pro_addr}/v1/chat/completions"))
        .bearer_auth("caller-key")
        .json(&json!({
            "model": "deepseek-reasoner:pro(n=2,steps=2,tools=off)",
            "stream": true,
            "messages": [{ "role": "user", "content": "验证对称点" }],
            "pro": {
                "first_summary_ms": 5.0,
                "min_explore_ms": 5.0
            }
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(oa_resp.status(), StatusCode::OK);
    let oa_sse_body = oa_resp.text().await.unwrap();
    assert!(oa_sse_body.contains("\"reasoning_content\""));
    assert!(oa_sse_body.contains("综合异构模型推演：最终答案为 42。"));
    assert!(oa_sse_body.contains("data: [DONE]"));
}

#[test]
fn ssrf_protection_blocks_custom_base_url_by_default_and_blocks_private_ranges_when_enabled() {
    let default_cfg = ServerConfig {
        upstream_api_key: Some("sk-test".to_owned()),
        ..ServerConfig::default()
    };

    // 1. Header override blocked by default
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-upstream-base-url",
        HeaderValue::from_static("https://1.1.1.1/v1"),
    );
    let err = default_cfg
        .resolve_turn_plan(
            "gpt-5.4:pro(n=2)",
            None,
            Some(&headers),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
    assert!(err.contains("--allow-custom-base-url"));

    // 2. Body pro.routes[].base_url blocked by default
    let body_controls = ProRequestControls {
        routes: Some(vec![RouteOverrideSpec {
            base_url: Some("https://1.1.1.1/v1".to_owned()),
            ..Default::default()
        }]),
        ..Default::default()
    };
    let err = default_cfg
        .resolve_turn_plan(
            "gpt-5.4",
            None,
            None,
            Some(body_controls),
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
    assert!(err.contains("--allow-custom-base-url"));

    // 3. When enabled, non-http(s) schemes and loopback / link-local / private networks are blocked
    let blocked_urls = [
        "file:///etc/passwd",
        "ftp://1.1.1.1/v1",
        "http://127.0.0.1:8080/v1",
        "http://127.1.2.3/v1",
        "http://[::1]:8080/v1",
        "http://localhost:8787/v1",
        "http://sub.localhost/v1",
        "http://169.254.169.254/latest/meta-data",
        "http://[fe80::1]/v1",
        "http://10.0.0.1/v1",
        "http://172.16.0.1/v1",
        "http://192.168.1.10/v1",
        "http://[fc00::1]/v1",
        "http://[fd12:3456::1]/v1",
        "http://[::ffff:127.0.0.1]/v1",
        "http://0.0.0.0/v1",
    ];
    for url in blocked_urls {
        assert!(
            validate_custom_base_url(url, false).is_err(),
            "expected SSRF guard to block {url}"
        );
    }

    // 4. Public IP with https is allowed when enabled
    let allowed_cfg = ServerConfig {
        upstream_api_key: Some("sk-test".to_owned()),
        allow_custom_base_url: true,
        ..ServerConfig::default()
    };
    let plan = allowed_cfg
        .resolve_turn_plan(
            "gpt-5.4:pro(n=1)",
            None,
            Some(&headers),
            None,
            None,
            None,
            None,
            None,
        )
        .expect("public custom base URL should be allowed when flag enabled");
    assert_eq!(plan.routes[0].endpoint.base_url, "https://1.1.1.1/v1");

    // 5. Internal test escape hatch allows local mock port while still enforcing http/https scheme
    let test_cfg = ServerConfig {
        upstream_api_key: Some("sk-test".to_owned()),
        allow_custom_base_url: true,
        allow_private_custom_base_url_for_tests: true,
        ..ServerConfig::default()
    };
    let mut local_headers = HeaderMap::new();
    local_headers.insert(
        "x-upstream-base-url",
        HeaderValue::from_static("http://127.0.0.1:19999/v1"),
    );
    let local_plan = test_cfg
        .resolve_turn_plan(
            "gpt-5.4:pro(n=1)",
            None,
            Some(&local_headers),
            None,
            None,
            None,
            None,
            None,
        )
        .expect("test config allows local mock port");
    assert_eq!(
        local_plan.routes[0].endpoint.base_url,
        "http://127.0.0.1:19999/v1"
    );
    assert!(validate_custom_base_url("file:///tmp/x", true).is_err());
}

#[test]
fn bind_security_rejects_public_unauthenticated_bind() {
    assert!(is_loopback_bind("127.0.0.1:8787"));
    assert!(is_loopback_bind("[::1]:8787"));
    assert!(is_loopback_bind("localhost:8787"));
    assert!(!is_loopback_bind("0.0.0.0:8787"));
    assert!(!is_loopback_bind("[::]:8787"));
    assert!(!is_loopback_bind("192.168.1.5:8787"));

    let public_no_auth = ServerConfig {
        bind: "0.0.0.0:8787".to_owned(),
        server_api_key: None,
        allow_unauthenticated_public: false,
        ..ServerConfig::default()
    };
    assert!(public_no_auth.validate_bind_security().is_err());

    let public_with_key = ServerConfig {
        bind: "0.0.0.0:8787".to_owned(),
        server_api_key: Some("secret".to_owned()),
        ..ServerConfig::default()
    };
    assert!(public_with_key.validate_bind_security().is_ok());

    let public_explicit_override = ServerConfig {
        bind: "0.0.0.0:8787".to_owned(),
        server_api_key: None,
        allow_unauthenticated_public: true,
        ..ServerConfig::default()
    };
    assert!(public_explicit_override.validate_bind_security().is_ok());
}

#[tokio::test]
async fn pro_api_key_isolation_and_x_upstream_api_key_passthrough() {
    let upstream_hits = Arc::new(AtomicUsize::new(0));
    let saw_leaked_gateway_key = Arc::new(AtomicUsize::new(0));
    let saw_expected_oa_key = Arc::new(AtomicUsize::new(0));
    let saw_expected_ant_key = Arc::new(AtomicUsize::new(0));

    let hits_oa = Arc::clone(&upstream_hits);
    let leak_oa = Arc::clone(&saw_leaked_gateway_key);
    let ok_oa = Arc::clone(&saw_expected_oa_key);
    let hits_ant = Arc::clone(&upstream_hits);
    let leak_ant = Arc::clone(&saw_leaked_gateway_key);
    let ok_ant = Arc::clone(&saw_expected_ant_key);

    let mock_upstream = Router::new()
        .route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, Json(body): Json<Value>| {
                let hits_oa = Arc::clone(&hits_oa);
                let leak_oa = Arc::clone(&leak_oa);
                let ok_oa = Arc::clone(&ok_oa);
                async move {
                    hits_oa.fetch_add(1, Ordering::SeqCst);
                    let auth = headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or_default();
                    if auth.contains("gateway-secret-key") {
                        leak_oa.fetch_add(1, Ordering::SeqCst);
                    }
                    if auth == "Bearer caller-own-openai-key" {
                        ok_oa.fetch_add(1, Ordering::SeqCst);
                    }
                    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    if !is_stream {
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(
                                json!({
                                    "choices": [{ "message": { "content": "**Checking Bounds**\n\nVerified candidate." } }],
                                    "usage": { "prompt_tokens": 5, "completion_tokens": 5 }
                                })
                                .to_string(),
                            ))
                            .unwrap();
                    }
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Isolated OpenAI answer.\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap()
                }
            }),
        )
        .route(
            "/v1/messages",
            post(move |headers: HeaderMap, Json(body): Json<Value>| {
                let hits_ant = Arc::clone(&hits_ant);
                let leak_ant = Arc::clone(&leak_ant);
                let ok_ant = Arc::clone(&ok_ant);
                async move {
                    hits_ant.fetch_add(1, Ordering::SeqCst);
                    let x_key = headers
                        .get("x-api-key")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or_default();
                    if x_key == "gateway-secret-key" {
                        leak_ant.fetch_add(1, Ordering::SeqCst);
                    }
                    if x_key == "caller-own-anthropic-key" {
                        ok_ant.fetch_add(1, Ordering::SeqCst);
                    }
                    let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    if !is_stream {
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header(header::CONTENT_TYPE, "application/json")
                            .body(Body::from(
                                json!({
                                    "content": [{ "type": "text", "text": "**Checking Bounds**\n\nVerified candidate." }],
                                    "usage": { "input_tokens": 5, "output_tokens": 5 }
                                })
                                .to_string(),
                            ))
                            .unwrap();
                    }
                    let sse = concat!(
                        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n",
                        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Isolated Anthropic answer.\"}}\n\n",
                        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":6}}\n\n",
                        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
                    );
                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap()
                }
            }),
        );

    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(mock_listener, mock_upstream).await.unwrap();
    });

    let pro_cfg = ServerConfig {
        server_api_key: Some("gateway-secret-key".to_owned()),
        upstream_base_url: format!("http://{mock_addr}/v1"),
        upstream_api_key: None,
        anthropic_base_url: format!("http://{mock_addr}"),
        anthropic_api_key: None,
        ..ServerConfig::default()
    };
    let pro_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pro_addr = pro_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(pro_listener, build_router(AppState::from_config(pro_cfg)))
            .await
            .unwrap();
    });

    let client = reqwest::Client::new();

    // 1. Unauthorized caller is rejected with 401
    let unauth = client
        .post(format!("http://{pro_addr}/v1/chat/completions"))
        .bearer_auth("wrong-key")
        .json(&json!({
            "model": "gpt-5.4:pro(n=1)",
            "messages": [{ "role": "user", "content": "hello" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // 2. Valid PRO_API_KEY without UPSTREAM_API_KEY or X-Upstream-Api-Key fails with 400 and NEVER calls upstream
    let missing_upstream_key = client
        .post(format!("http://{pro_addr}/v1/chat/completions"))
        .bearer_auth("gateway-secret-key")
        .json(&json!({
            "model": "gpt-5.4:pro(n=1)",
            "messages": [{ "role": "user", "content": "hello" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(missing_upstream_key.status(), StatusCode::BAD_REQUEST);
    let err_body = missing_upstream_key.text().await.unwrap();
    assert!(err_body.contains("X-Upstream-Api-Key"));
    assert_eq!(upstream_hits.load(Ordering::SeqCst), 0);

    // 3. Valid PRO_API_KEY + X-Upstream-Api-Key passes through caller's upstream key on OpenAI endpoint
    let oa_ok = client
        .post(format!("http://{pro_addr}/v1/chat/completions"))
        .bearer_auth("gateway-secret-key")
        .header("X-Upstream-Api-Key", "caller-own-openai-key")
        .json(&json!({
            "model": "gpt-5.4:pro(n=1,steps=1,tools=off)",
            "stream": true,
            "messages": [{ "role": "user", "content": "Verify isolated credentials." }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(oa_ok.status(), StatusCode::OK);
    let oa_text = oa_ok.text().await.unwrap();
    assert!(oa_text.contains("Isolated OpenAI answer."));
    assert!(oa_text.contains("data: [DONE]"));

    // 4. Valid PRO_API_KEY + X-Upstream-Api-Key passes through caller's upstream key on Anthropic endpoint
    let ant_ok = client
        .post(format!("http://{pro_addr}/v1/messages"))
        .header("x-api-key", "gateway-secret-key")
        .header("X-Upstream-Api-Key", "caller-own-anthropic-key")
        .header("anthropic-version", "2023-06-01")
        .json(&json!({
            "model": "claude-sonnet-4-5:pro(n=1,steps=1,tools=off)",
            "max_tokens": 1024,
            "stream": true,
            "messages": [{ "role": "user", "content": "Verify isolated Anthropic credentials." }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ant_ok.status(), StatusCode::OK);
    let ant_text = ant_ok.text().await.unwrap();
    assert!(ant_text.contains("Isolated Anthropic answer."));
    assert!(ant_text.contains("event: message_stop"));

    // 5. Confirm gateway key was NEVER forwarded upstream
    assert_eq!(saw_leaked_gateway_key.load(Ordering::SeqCst), 0);
    assert!(saw_expected_oa_key.load(Ordering::SeqCst) >= 1);
    assert!(saw_expected_ant_key.load(Ordering::SeqCst) >= 1);
}

#[test]
fn english_question_triggers_english_prompts_and_structured_submit_candidate_deferral() {
    let specs: Vec<CoordinatorRouteSpec> = (0..2)
        .map(|i| CoordinatorRouteSpec {
            max_steps: 3,
            model_label: format!("model-{i}"),
            communication_mode: CommunicationMode::Tools,
        })
        .collect();
    let controls = ProRequestControls {
        parallelism: Some(2),
        min_explore_ms: Some(10.0),
        ..Default::default()
    };

    let mut coord = ProCoordinator::new(CoordinatorConfig::from_controls(
        "Prove whether (ab)^(4/3) + (bc)^(4/3) + (ca)^(4/3) >= 3 holds for positive reals a+b+c=3."
            .to_owned(),
        specs.clone(),
        &controls,
    ));

    assert_eq!(coord.locale(), PromptLocale::En);
    let sys_prompt = coord.system_prompt_for_route(RouteId(0));
    assert!(sys_prompt.contains("reasoning routes (A, B)"));
    assert!(sys_prompt.is_ascii());
    assert!(coord.fallback_summary_markdown().contains("Cross-checking"));

    let tools = coordinator_builtin_tools(2, true, true, PromptLocale::En);
    assert!(tools.iter().all(|t| {
        t.description
            .as_deref()
            .is_some_and(|d| !d.is_empty() && d.is_ascii())
    }));

    // Start both routes at step 0
    let start_actions = coord.poll_next_actions(0.0);
    assert_eq!(start_actions.len(), 2);

    // Route B sends a counterexample to Route A
    let send_res = coord.send_peer_message(
        RouteId(1),
        0,
        "A",
        "counterexample",
        "Check a=2.9, b=0.05, c=0.05",
        5.0,
    );
    assert!(send_res.output.contains("Message queued"));

    // Route A tries to call submit_candidate while unread peer message is in its inbox -> structured deferral!
    let deferred = coord.resolve_tool_call(
        RouteId(0),
        0,
        "submit_candidate",
        r#"{"answer":"Always holds","confidence":"high"}"#,
    );
    match deferred {
        ToolResolution::Immediate {
            output,
            candidate_accepted,
        } => {
            assert!(
                !candidate_accepted,
                "unread peer message must defer acceptance structurally"
            );
            assert!(output.starts_with("Submission deferred:"));
            assert!(output.contains("New messages from peer routes:"));
            assert!(output.contains("Check a=2.9, b=0.05, c=0.05"));
        }
        other => panic!("expected Immediate deferred resolution, got {other:?}"),
    }

    // Now that inbox has been drained & reviewed, submitting again is accepted structurally
    let accepted = coord.resolve_tool_call(
        RouteId(0),
        0,
        "submit_candidate",
        r#"{"answer":"Fails near boundary a=2.9","confidence":"high"}"#,
    );
    match accepted {
        ToolResolution::Immediate {
            output,
            candidate_accepted,
        } => {
            assert!(candidate_accepted, "second submission should be accepted");
            assert_eq!(output, "Candidate conclusion recorded.");
        }
        other => panic!("expected Immediate accepted resolution, got {other:?}"),
    }

    // Explicit locale override works in both directions
    let zh_override = ProRequestControls {
        locale: Some(PromptLocale::Zh),
        ..Default::default()
    };
    let zh_coord = ProCoordinator::new(CoordinatorConfig::from_controls(
        "Pure English question".to_owned(),
        specs.clone(),
        &zh_override,
    ));
    assert_eq!(zh_coord.locale(), PromptLocale::Zh);
    assert!(
        zh_coord
            .system_prompt_for_route(RouteId(0))
            .contains("并行探索")
    );

    let en_override = ProRequestControls {
        locale: Some(PromptLocale::En),
        ..Default::default()
    };
    let en_coord = ProCoordinator::new(CoordinatorConfig::from_controls(
        "纯中文问题强制切英文提示词".to_owned(),
        specs,
        &en_override,
    ));
    assert_eq!(en_coord.locale(), PromptLocale::En);
    assert!(
        en_coord
            .system_prompt_for_route(RouteId(0))
            .contains("exploring this problem in parallel")
    );
}

#[tokio::test]
async fn e2e_english_streaming_uses_english_prompts_and_defers_candidate_on_peer_message() {
    let saw_english_system = Arc::new(AtomicUsize::new(0));
    let saw_english_synthesis = Arc::new(AtomicUsize::new(0));
    let sys_c = Arc::clone(&saw_english_system);
    let syn_c = Arc::clone(&saw_english_synthesis);

    let mock_upstream = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let sys_c = Arc::clone(&sys_c);
            let syn_c = Arc::clone(&syn_c);
            async move {
                let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                let body_str = body.to_string();

                if !is_stream {
                    return Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "choices": [{
                                    "message": { "content": "**Checking Edge Case**\n\nTested boundary values and verified the final answer." }
                                }],
                                "usage": { "prompt_tokens": 12, "completion_tokens": 10 }
                            })
                            .to_string(),
                        ))
                        .unwrap();
                }

                if body_str.contains("parallel reasoning routes")
                    || body_str.contains("peer reasoning routes")
                    || body_str.contains("reasoning routes (A, B)")
                {
                    sys_c.fetch_add(1, Ordering::SeqCst);
                }

                let sse = if body_str.contains("synthesized record from parallel deep exploration") {
                    syn_c.fetch_add(1, Ordering::SeqCst);
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Final English synthesis: 42.\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":8}}\n\n",
                        "data: [DONE]\n\n"
                    )
                } else {
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"<status>Checking symmetry</status> Done\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Candidate answer: 42\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":6}}\n\n",
                        "data: [DONE]\n\n"
                    )
                };

                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from(sse))
                    .unwrap()
            }
        }),
    );

    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(mock_listener, mock_upstream).await.unwrap();
    });

    let pro_cfg = ServerConfig {
        upstream_base_url: format!("http://{mock_addr}/v1"),
        upstream_api_key: Some("test-key".to_owned()),
        ..ServerConfig::default()
    };
    let pro_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pro_addr = pro_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(pro_listener, build_router(AppState::from_config(pro_cfg)))
            .await
            .unwrap();
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{pro_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "deepseek-reasoner:pro(n=2,steps=2,tools=off)",
            "stream": true,
            "messages": [{ "role": "user", "content": "What is 6 multiplied by 7?" }],
            "pro": {
                "first_summary_ms": 5.0,
                "min_explore_ms": 5.0
            }
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.text().await.unwrap();
    assert!(body.contains("Final English synthesis: 42."));
    assert!(body.contains("data: [DONE]"));
    assert!(saw_english_system.load(Ordering::SeqCst) >= 2);
    assert_eq!(saw_english_synthesis.load(Ordering::SeqCst), 1);
}

#[test]
fn claim_graph_deduplicates_tiers_evidence_and_cascades_invalidation_on_refutation() {
    let mut graph = ClaimGraph::default();

    let first = graph.propose_claim(
        RouteId(0),
        "For all positive reals a+b+c=3, f(a,b,c) >= 3",
        vec![],
        false,
        Some("Checked symmetric point a=b=c=1".to_owned()),
        EvidenceTier::ModelSelf,
        None,
    );
    assert_eq!(first.claim_id, "C1");
    assert!(!first.deduplicated);

    // Near-duplicate statement from a different route merges onto C1 and elevates status via PeerReview
    let dup = graph.propose_claim(
        RouteId(1),
        "for all positive reals a+b+c=3, f(a,b,c) >= 3!",
        vec![],
        false,
        Some("Corroborated symmetric case".to_owned()),
        EvidenceTier::ModelSelf,
        None,
    );
    assert_eq!(dup.claim_id, "C1");
    assert!(dup.deduplicated);
    assert_eq!(
        graph.get("C1").unwrap().status,
        ClaimStatus::Verified(EvidenceTier::PeerReview)
    );

    // Build transitive dependency chain: C1 -> C2 -> C3
    let c2 = graph.propose_claim(
        RouteId(0),
        "Minimum is uniquely attained at a=b=c=1",
        vec!["C1".to_owned()],
        false,
        None,
        EvidenceTier::ModelSelf,
        None,
    );
    let c3 = graph.propose_claim(
        RouteId(1),
        "Final answer: inequality always holds",
        vec![c2.claim_id.clone()],
        false,
        None,
        EvidenceTier::ModelSelf,
        None,
    );
    assert_eq!(c2.claim_id, "C2");
    assert_eq!(c3.claim_id, "C3");

    // Higher-tier SandboxedCode refutation refutes C1 and cascades Stale to both C2 and C3
    let outcome = graph
        .refute_claim(
            "C1",
            RouteId(2),
            "Boundary counterexample a=2.99, b=0.005, c=0.005 yields 0.001 < 3",
            EvidenceTier::SandboxedCode,
            Some("py#1".to_owned()),
        )
        .expect("C1 exists");

    assert_eq!(graph.get("C1").unwrap().status, ClaimStatus::Refuted);
    assert_eq!(graph.get("C2").unwrap().status, ClaimStatus::Stale);
    assert_eq!(graph.get("C3").unwrap().status, ClaimStatus::Stale);
    assert_eq!(outcome.invalidated_claims, vec!["C2", "C3"]);
    assert_eq!(outcome.affected_routes, vec![RouteId(0), RouteId(1)]);
}

#[test]
fn adaptive_policy_spawns_dynamic_route_respects_independent_window_and_hard_token_budget() {
    let (_primary, dsl) = parse_model_dsl(
        "deepseek-reasoner:pro(n=2,max_routes=4,steps=4,policy=adaptive,tokens=1000,cost=2.5)",
    );
    assert_eq!(dsl.parallelism, Some(2));
    assert_eq!(dsl.max_routes, Some(4));
    assert_eq!(dsl.policy, Some(ReasoningPolicyKind::Adaptive));
    assert_eq!(dsl.total_token_budget, Some(1000));
    assert_eq!(dsl.max_cost_usd, Some(2.5));

    let specs = vec![
        CoordinatorRouteSpec {
            max_steps: 3,
            model_label: "gpt-5.4".to_owned(),
            communication_mode: CommunicationMode::Tools,
        },
        CoordinatorRouteSpec {
            max_steps: 3,
            model_label: "claude-sonnet-4-5".to_owned(),
            communication_mode: CommunicationMode::Tools,
        },
    ];
    let controls = ProRequestControls {
        policy: Some(ReasoningPolicyKind::Adaptive),
        initial_routes: Some(2),
        max_routes: Some(4),
        total_token_budget: Some(1000),
        independent_explore_ms: Some(50.0),
        min_explore_ms: Some(10.0),
        ..Default::default()
    };
    let mut coord = ProCoordinator::new(CoordinatorConfig::from_controls(
        "Prove or disprove the boundary inequality.".to_owned(),
        specs,
        &controls,
    ));

    assert_eq!(coord.policy_kind(), ReasoningPolicyKind::Adaptive);
    assert!(coord.claim_graph_enabled());
    assert_eq!(coord.route_count(), 2);
    assert_eq!(coord.max_routes(), 4);

    let initial = coord.poll_next_actions(0.0);
    assert_eq!(initial.len(), 2);

    // 1. Independent exploration window defers peer message delivery until t >= 50ms
    let _ = coord.send_peer_message(
        RouteId(0),
        0,
        "B",
        "evidence",
        "Early note during independent window",
        10.0,
    );
    let check_early = coord.resolve_tool_call(RouteId(1), 0, "check_peers", "{}");
    if let ToolResolution::Immediate { output, .. } = check_early {
        assert!(
            output.contains("No unread messages"),
            "peer message must be deferred during independent_explore_ms"
        );
    }
    let _ = coord.poll_next_actions(60.0);
    let check_after = coord.resolve_tool_call(RouteId(1), 0, "check_peers", "{}");
    if let ToolResolution::Immediate { output, .. } = check_after {
        assert!(output.contains("Early note during independent window"));
    }

    // 2. Proposing a blocking claim under adaptive policy dynamically spawns Route 2!
    let prop = coord.propose_claim_tool(
        RouteId(0),
        0,
        "Hard boundary lemma near a -> 3",
        vec![],
        true,
        None,
        None,
        65.0,
    );
    assert_eq!(coord.route_count(), 3);
    assert!(prop.actions.iter().any(|a| matches!(
        a,
        CoordinatorAction::SpawnRoute {
            route,
            claim_id,
            ..
        } if *route == RouteId(2) && claim_id == "C1"
    )));
    assert!(prop.actions.iter().any(|a| matches!(
        a,
        CoordinatorAction::StartStep {
            route,
            step_index: 0,
            continuation_prompt: Some(prompt),
        } if *route == RouteId(2) && prompt.contains("Focus on Claim C1")
    )));

    // 3. Exhausting hard total_token_budget aborts running routes and transitions to synthesis
    let budget_actions = coord.record_usage(
        "gpt-5.4",
        ProUsage {
            input_tokens: 700,
            output_tokens: 350,
            ..Default::default()
        },
        70.0,
    );
    assert!(budget_actions.iter().any(|a| matches!(
        a,
        CoordinatorAction::AbortStep { reason, .. } if reason == "token_budget_reached"
    )));
}

#[test]
fn best_of_n_policy_disables_communication_and_dynamic_spawning() {
    let specs = vec![
        CoordinatorRouteSpec {
            max_steps: 2,
            model_label: "gpt-5.4".to_owned(),
            communication_mode: CommunicationMode::Tools,
        },
        CoordinatorRouteSpec {
            max_steps: 2,
            model_label: "gpt-5.4".to_owned(),
            communication_mode: CommunicationMode::Tools,
        },
    ];
    let controls = ProRequestControls {
        policy: Some(ReasoningPolicyKind::BestOfN),
        max_routes: Some(8),
        ..Default::default()
    };
    let coord = ProCoordinator::new(CoordinatorConfig::from_controls(
        "Solve 2x + 3 = 11".to_owned(),
        specs,
        &controls,
    ));

    assert_eq!(coord.policy_kind(), ReasoningPolicyKind::BestOfN);
    assert!(!coord.communication_enabled());
    assert!(!coord.claim_graph_enabled());
    assert_eq!(coord.max_routes(), 2);
}

#[tokio::test]
async fn e2e_adaptive_dynamic_spawn_and_claim_refutation_streaming() {
    let saw_dynamic_subtask = Arc::new(AtomicUsize::new(0));
    let saw_graph_in_synthesis = Arc::new(AtomicUsize::new(0));
    let route_call_seq = Arc::new(AtomicUsize::new(0));

    let dyn_c = Arc::clone(&saw_dynamic_subtask);
    let graph_syn_c = Arc::clone(&saw_graph_in_synthesis);
    let seq_c = Arc::clone(&route_call_seq);

    let mock_upstream = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let dyn_c = Arc::clone(&dyn_c);
            let graph_syn_c = Arc::clone(&graph_syn_c);
            let seq_c = Arc::clone(&seq_c);
            async move {
                let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
                let body_str = body.to_string();

                if !is_stream {
                    return Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "choices": [{
                                    "message": { "content": "**Testing Blocking Lemma**\n\nEvaluating boundary lemma C1." }
                                }],
                                "usage": { "prompt_tokens": 10, "completion_tokens": 8 }
                            })
                            .to_string(),
                        ))
                        .unwrap();
                }

                if body_str.contains("synthesized record from parallel deep exploration") {
                    if body_str.contains("[Global Claim & Evidence Graph]")
                        && body_str.contains("refuted")
                    {
                        graph_syn_c.fetch_add(1, Ordering::SeqCst);
                    }
                    let sse = concat!(
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Adaptive adjudication: C1 was refuted by boundary counterexample.\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":12}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    return Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap();
                }

                let has_tool_result = body_str.contains("\"role\":\"tool\"");
                let is_dynamic_focus = body_str.contains("Focus on Claim C1");

                let sse = if is_dynamic_focus && !has_tool_result {
                    dyn_c.fetch_add(1, Ordering::SeqCst);
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_refute\",\"type\":\"function\",\"function\":{\"name\":\"refute_claim\",\"arguments\":\"{\\\"claim_id\\\":\\\"C1\\\",\\\"counterexample\\\":\\\"a=2.99 breaks inequality\\\"}\"}}]}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10}}\n\n",
                        "data: [DONE]\n\n"
                    )
                } else if !has_tool_result && seq_c.fetch_add(1, Ordering::SeqCst) == 0 {
                    // First initial route flags a blocking claim C1 -> triggers dynamic spawn of Route 2!
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_claim\",\"type\":\"function\",\"function\":{\"name\":\"propose_claim\",\"arguments\":\"{\\\"statement\\\":\\\"Inequality holds near boundary a->3\\\",\\\"blocking\\\":true}\"}}]}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10}}\n\n",
                        "data: [DONE]\n\n"
                    )
                } else {
                    concat!(
                        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_sub\",\"type\":\"function\",\"function\":{\"name\":\"submit_candidate\",\"arguments\":\"{\\\"answer\\\":\\\"False near boundary\\\",\\\"confidence\\\":\\\"high\\\"}\"}}]}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10}}\n\n",
                        "data: [DONE]\n\n"
                    )
                };

                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from(sse))
                    .unwrap()
            }
        }),
    );

    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(mock_listener, mock_upstream).await.unwrap();
    });

    let pro_cfg = ServerConfig {
        upstream_base_url: format!("http://{mock_addr}/v1"),
        upstream_api_key: Some("test-key".to_owned()),
        ..ServerConfig::default()
    };
    let pro_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pro_addr = pro_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(pro_listener, build_router(AppState::from_config(pro_cfg)))
            .await
            .unwrap();
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{pro_addr}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-5.4",
            "stream": true,
            "messages": [{ "role": "user", "content": "Check if the inequality holds near a -> 3." }],
            "pro": {
                "policy": "adaptive",
                "initial_routes": 2,
                "max_routes": 4,
                "initial_depth": 2,
                "total_token_budget": 100000,
                "first_summary_ms": 5.0,
                "min_explore_ms": 5.0
            }
        }))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.text().await.unwrap();
    assert!(body.contains("Adaptive adjudication: C1 was refuted by boundary counterexample."));
    assert!(body.contains("data: [DONE]"));
    assert_eq!(saw_dynamic_subtask.load(Ordering::SeqCst), 1);
    assert_eq!(saw_graph_in_synthesis.load(Ordering::SeqCst), 1);
}

#[test]
fn claim_graph_distinguishes_opposite_math_operators_isolates_failed_tools_and_warns_on_refuted() {
    let mut graph = ClaimGraph::default();
    let ge = graph.propose_claim(
        RouteId(0),
        "For all positive reals a+b+c=3, f(a,b,c) >= 3",
        vec![],
        false,
        Some("Symmetric check".to_owned()),
        EvidenceTier::ModelSelf,
        None,
    );
    let lt = graph.propose_claim(
        RouteId(1),
        "For all positive reals a+b+c=3, f(a,b,c) < 3",
        vec![],
        false,
        Some("Opposite claim".to_owned()),
        EvidenceTier::ModelSelf,
        None,
    );
    assert_eq!(ge.claim_id, "C1");
    assert_eq!(lt.claim_id, "C2");
    assert!(!lt.deduplicated);
    assert_eq!(graph.get("C1").unwrap().status, ClaimStatus::Unverified);

    // Unicode vs ASCII operator equivalence still deduplicates onto C1
    let unicode_ge = graph.propose_claim(
        RouteId(2),
        "for all positive reals a+b+c=3, f(a,b,c) ≥ 3.",
        vec![],
        false,
        Some("Confirmed via AM-GM".to_owned()),
        EvidenceTier::ModelSelf,
        None,
    );
    assert_eq!(unicode_ge.claim_id, "C1");
    assert!(unicode_ge.deduplicated);

    // Coordinator isolates failed tool runs from scratchpad/verifier_ref elevation
    let specs = vec![
        CoordinatorRouteSpec {
            max_steps: 3,
            model_label: "gpt-5.4".to_owned(),
            communication_mode: CommunicationMode::Tools,
        },
        CoordinatorRouteSpec {
            max_steps: 3,
            model_label: "gpt-5.4".to_owned(),
            communication_mode: CommunicationMode::Tools,
        },
    ];
    let controls = ProRequestControls {
        policy: Some(ReasoningPolicyKind::Adaptive),
        initial_routes: Some(2),
        max_routes: Some(4),
        ..Default::default()
    };
    let mut coord = ProCoordinator::new(CoordinatorConfig::from_controls(
        "Test verifier isolation and refuted warning.".to_owned(),
        specs,
        &controls,
    ));
    let _ = coord.poll_next_actions(0.0);

    // Failed python_execute must NOT allocate py#1 or allow SandboxedCode elevation
    let _ = coord.complete_external_tool(
        RouteId(0),
        Some("python_execute::bad"),
        "python_execute",
        "1/0",
        "ZeroDivisionError",
        true,
        5.0,
    );
    let bogus_prop = coord.propose_claim_tool(
        RouteId(0),
        0,
        "Claim backed by failed py#1",
        vec![],
        false,
        None,
        Some("py#1".to_owned()),
        6.0,
    );
    assert!(bogus_prop.output.contains("C1"));
    assert_eq!(
        coord.claim_graph().get("C1").unwrap().status,
        ClaimStatus::Unverified
    );

    // Successful python_execute allocates py#1 and elevates verifier_ref-only proposal (with no text evidence)
    let ok_tool = coord.complete_external_tool(
        RouteId(0),
        Some("python_execute::ok"),
        "python_execute",
        "print(42)",
        "42",
        false,
        8.0,
    );
    assert!(ok_tool.starts_with("[py#1]"));
    let _ = coord.propose_claim_tool(
        RouteId(0),
        0,
        "Verified numeric lemma x = 42",
        vec![],
        false,
        None,
        Some("py#1".to_owned()),
        9.0,
    );
    assert_eq!(
        coord.claim_graph().get("C2").unwrap().status,
        ClaimStatus::Verified(EvidenceTier::SandboxedCode)
    );

    // Refuting C1 and re-proposing C1 with blocking=true warns proposer and does not re-enable blocking
    let _ = coord.refute_claim_tool(RouteId(1), 0, "C1", "Counterexample x = -1", None, 10.0);
    let late_dup = coord.propose_claim_tool(
        RouteId(0),
        0,
        "Claim backed by failed py#1",
        vec![],
        true,
        Some("Late attempt".to_owned()),
        None,
        12.0,
    );
    assert!(late_dup.output.contains("already been refuted"));
    assert!(!coord.claim_graph().get("C1").unwrap().is_blocking);
}

#[test]
fn adaptive_preserves_r_labels_across_4_to_5_expansion_and_protects_blocking_focus_route_from_early_quorum()
 {
    let specs: Vec<CoordinatorRouteSpec> = (0..4)
        .map(|_| CoordinatorRouteSpec {
            max_steps: 2,
            model_label: "gpt-5.4".to_owned(),
            communication_mode: CommunicationMode::Tools,
        })
        .collect();
    let controls = ProRequestControls {
        policy: Some(ReasoningPolicyKind::Adaptive),
        initial_routes: Some(4),
        max_routes: Some(8),
        min_explore_ms: Some(5.0),
        ..Default::default()
    };
    let mut coord = ProCoordinator::new(CoordinatorConfig::from_controls(
        "Prove the 4-variable cyclic inequality.".to_owned(),
        specs,
        &controls,
    ));

    // Because max_routes = 8 (> 4), initial 4 routes use stable R1..R4 labels from Step 0
    assert!(
        coord
            .system_prompt_for_route(RouteId(0))
            .contains("R1, R2, R3, R4")
    );
    let _ = coord.poll_next_actions(0.0);

    // R1 flags blocking lemma C1 -> spawns R5 without flipping R1..R4 labels
    let prop = coord.propose_claim_tool(
        RouteId(0),
        0,
        "Boundary lemma at c -> 0",
        vec![],
        true,
        None,
        None,
        10.0,
    );
    assert_eq!(coord.route_count(), 5);
    assert!(prop.actions.iter().any(|a| matches!(
        a,
        CoordinatorAction::SpawnRoute { route, .. } if *route == RouteId(4)
    )));
    let check_out = coord.resolve_tool_call(RouteId(0), 0, "check_peers", "{}");
    if let ToolResolution::Immediate { output, .. } = check_out {
        assert!(output.contains("Route R1"));
        assert!(output.contains("Route R5"));
    }

    // Even if R1, R2, R3 all submit the same unverified answer after min_explore_ms,
    // R5 (still running on unresolved blocking claim C1) must NOT be aborted by premature quorum!
    for r in 0..3 {
        let _ = coord.resolve_tool_call(
            RouteId(r),
            0,
            "submit_candidate",
            r#"{"answer":"Inequality holds","confidence":"medium"}"#,
        );
        let actions = coord.complete_route_step(RouteId(r), 0, "", 20.0 + r as f64);
        assert!(
            !actions
                .iter()
                .any(|a| matches!(a, CoordinatorAction::AbortStep { .. })),
            "active focus route R5 must not be killed by initial 3-of-4 unverified majority"
        );
    }
}

#[tokio::test]
async fn anthropic_cache_tokens_accounted_accurately_in_cost_and_sse_roundtrip() {
    let cost = pro_api::estimate_usage_cost_usd(
        "claude-sonnet-4-5",
        ProUsage {
            input_tokens: 1_500_000,
            output_tokens: 100_000,
            reasoning_tokens: 0,
            cache_read_input_tokens: 800_000,
            cache_creation_input_tokens: 500_000,
        },
    );
    // Sonnet pricing: $3/1M in, $15/1M out.
    // uncached = 200k ($0.60) + cache_read = 800k * 0.25 ($0.60) + cache_write = 500k * 1.25 ($1.875) + out = 100k ($1.50) = $4.575
    assert!((cost - 4.575).abs() < 1e-6, "unexpected cost {cost}");

    let mock_upstream = Router::new().route(
        "/v1/messages",
        post(|Json(body): Json<Value>| async move {
            let is_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
            if !is_stream {
                return Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "content": [{ "type": "text", "text": "**Cache Check**\n\nVerified." }],
                            "usage": { "input_tokens": 50, "output_tokens": 10 }
                        })
                        .to_string(),
                    ))
                    .unwrap();
            }
            let sse = concat!(
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":200,\"output_tokens\":1,\"cache_read_input_tokens\":800,\"cache_creation_input_tokens\":500}}}\n\n",
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"42\"}}\n\n",
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":20}}\n\n",
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
            );
            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from(sse))
                .unwrap()
        }),
    );

    let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(mock_listener, mock_upstream).await.unwrap();
    });

    let pro_cfg = ServerConfig {
        anthropic_base_url: format!("http://{mock_addr}"),
        anthropic_api_key: Some("test-ant-key".to_owned()),
        ..ServerConfig::default()
    };
    let pro_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let pro_addr = pro_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(pro_listener, build_router(AppState::from_config(pro_cfg)))
            .await
            .unwrap();
    });

    let client = reqwest::Client::new();
    let resp = client
        .post(format!("http://{pro_addr}/v1/messages"))
        .json(&json!({
            "model": "claude-sonnet-4-5:pro(n=1,steps=1,tools=off)",
            "max_tokens": 1024,
            "stream": false,
            "messages": [{ "role": "user", "content": "Check cache accounting." }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let json_resp: Value = resp.json().await.unwrap();
    // 1 exploration call (200 uncached, 800 read, 500 write) + 1 synthesis call (200 uncached, 800 read, 500 write)
    assert_eq!(json_resp["usage"]["input_tokens"], json!(400));
    assert_eq!(json_resp["usage"]["cache_read_input_tokens"], json!(1600));
    assert_eq!(
        json_resp["usage"]["cache_creation_input_tokens"],
        json!(1000)
    );
}
