use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};

use axum::http::HeaderMap;
use clap::{Parser, ValueEnum};

use crate::coordinator::{CommunicationMode, ProRequestControls, RouteOverrideSpec};
use crate::policy::ReasoningPolicyKind;
use crate::scanner::MAX_ROUTES;
use crate::types::{PromptLocale, UpstreamProtocol};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum UpstreamFormatArg {
    Auto,
    Openai,
    Anthropic,
}

impl From<UpstreamFormatArg> for UpstreamProtocol {
    fn from(val: UpstreamFormatArg) -> Self {
        match val {
            UpstreamFormatArg::Auto => UpstreamProtocol::Auto,
            UpstreamFormatArg::Openai => UpstreamProtocol::OpenAi,
            UpstreamFormatArg::Anthropic => UpstreamProtocol::Anthropic,
        }
    }
}

#[derive(Clone, Debug, Parser)]
#[command(
    name = "pro-api",
    version,
    about = "Standalone multi-route / multi-model Pro reasoning API gateway (OpenAI & Anthropic compatible)"
)]
pub struct ServerConfig {
    /// Listen address (e.g. 127.0.0.1:8787)
    #[arg(long, env = "PRO_API_BIND", default_value = "127.0.0.1:8787")]
    pub bind: String,

    /// Optional bearer / x-api-key required from downstream callers
    #[arg(long, env = "PRO_API_KEY")]
    pub server_api_key: Option<String>,

    /// Default upstream base URL for OpenAI-compatible providers (e.g. https://api.deepseek.com/v1 or https://api.openai.com/v1)
    #[arg(
        long,
        env = "UPSTREAM_BASE_URL",
        default_value = "https://api.openai.com/v1"
    )]
    pub upstream_base_url: String,

    /// Default upstream API key for OpenAI-compatible providers (falls back to caller header when omitted)
    #[arg(long, env = "UPSTREAM_API_KEY")]
    pub upstream_api_key: Option<String>,

    /// Default Anthropic upstream base URL (e.g. https://api.anthropic.com)
    #[arg(
        long,
        env = "ANTHROPIC_BASE_URL",
        default_value = "https://api.anthropic.com"
    )]
    pub anthropic_base_url: String,

    /// Default Anthropic upstream API key (falls back to UPSTREAM_API_KEY or caller header when omitted)
    #[arg(long, env = "ANTHROPIC_API_KEY")]
    pub anthropic_api_key: Option<String>,

    /// Upstream protocol selection: auto (detects claude-* / anthropic:* vs openai), openai, or anthropic
    #[arg(long, env = "UPSTREAM_FORMAT", value_enum, default_value_t = UpstreamFormatArg::Auto)]
    pub upstream_format: UpstreamFormatArg,

    /// Default parallel route count when request does not specify parallelism (1..=16)
    #[arg(long, env = "PRO_DEFAULT_PARALLELISM", default_value_t = 4)]
    pub default_parallelism: usize,

    /// Default exploration step depth per route when request does not specify max_steps
    #[arg(long, env = "PRO_DEFAULT_MAX_STEPS", default_value_t = 6)]
    pub default_max_steps: u32,

    /// Default tool enablement during exploration (can be overridden per request or per route)
    #[arg(long, env = "PRO_DEFAULT_TOOLS_ENABLED", default_value_t = true, action = clap::ArgAction::Set)]
    pub default_tools_enabled: bool,

    /// Optional comma-separated default model pool for multi-model parallel exploration
    #[arg(long, env = "PRO_DEFAULT_MODELS")]
    pub default_models: Option<String>,

    /// Optional fast model ID used to condense stage thinking summaries
    #[arg(long, env = "SUMMARY_MODEL")]
    pub summary_model: Option<String>,

    /// Optional separate base URL for the summary model
    #[arg(long, env = "SUMMARY_BASE_URL")]
    pub summary_base_url: Option<String>,

    /// Optional separate API key for the summary model
    #[arg(long, env = "SUMMARY_API_KEY")]
    pub summary_api_key: Option<String>,

    /// Enable built-in local Python verification tool (`python_execute`) when tools are enabled
    #[arg(long, env = "PRO_ENABLE_PYTHON_TOOL", default_value_t = false)]
    pub enable_python_tool: bool,

    /// Default Anthropic extended thinking token budget per step
    #[arg(long, env = "PRO_ANTHROPIC_THINKING_BUDGET", default_value_t = 8192)]
    pub anthropic_thinking_budget: u32,

    /// Allow callers to override upstream base URLs via `x-upstream-base-url` header or `pro.routes[].base_url`
    #[arg(long, env = "PRO_ALLOW_CUSTOM_BASE_URL", default_value_t = false)]
    pub allow_custom_base_url: bool,

    /// Allow binding to a non-loopback address without PRO_API_KEY (unsafe on public networks)
    #[arg(
        long,
        env = "PRO_ALLOW_UNAUTHENTICATED_PUBLIC",
        default_value_t = false
    )]
    pub allow_unauthenticated_public: bool,

    /// Internal/test-only escape hatch allowing loopback/private custom base URLs when `allow_custom_base_url` is true
    #[arg(skip)]
    #[doc(hidden)]
    pub allow_private_custom_base_url_for_tests: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:8787".to_owned(),
            server_api_key: None,
            upstream_base_url: "https://api.openai.com/v1".to_owned(),
            upstream_api_key: None,
            anthropic_base_url: "https://api.anthropic.com".to_owned(),
            anthropic_api_key: None,
            upstream_format: UpstreamFormatArg::Auto,
            default_parallelism: 4,
            default_max_steps: 6,
            default_tools_enabled: true,
            default_models: None,
            summary_model: None,
            summary_base_url: None,
            summary_api_key: None,
            enable_python_tool: false,
            anthropic_thinking_budget: 8192,
            allow_custom_base_url: false,
            allow_unauthenticated_public: false,
            allow_private_custom_base_url_for_tests: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ResolvedEndpoint {
    pub protocol: UpstreamProtocol,
    pub base_url: String,
    pub api_key: String,
    pub wire_model: String,
    pub untrusted_custom_url: bool,
}

#[derive(Clone, Debug)]
pub struct ResolvedRouteExecution {
    pub endpoint: ResolvedEndpoint,
    pub max_steps: u32,
    pub tools_enabled: bool,
    pub communication_mode: CommunicationMode,
    pub reasoning_effort: Option<String>,
    pub thinking_budget: u32,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct ResolvedTurnPlan {
    pub routes: Vec<ResolvedRouteExecution>,
    pub summary_endpoint: ResolvedEndpoint,
    pub synthesis_endpoint: ResolvedEndpoint,
    pub synthesis_reasoning_effort: Option<String>,
    pub synthesis_thinking_budget: Option<u32>,
    pub synthesis_temperature: Option<f64>,
    pub synthesis_max_tokens: Option<u32>,
    pub controls: ProRequestControls,
}

/// Parse inline model DSL such as:
/// - `deepseek-reasoner:pro(n=6,steps=4,tools=off)`
/// - `pro[anthropic:claude-sonnet-4-5,openai:gpt-5.4](steps=3,tools=on)`
pub fn parse_model_dsl(raw_model: &str) -> (String, ProRequestControls) {
    let mut controls = ProRequestControls::default();
    let trimmed = raw_model.trim();

    let (core, opts_str) = if let Some(open_paren) = trimmed.rfind('(')
        && trimmed.ends_with(')')
        && (trimmed[..open_paren].ends_with(":pro") || trimmed.starts_with("pro["))
    {
        (
            trimmed[..open_paren].trim(),
            Some(&trimmed[open_paren + 1..trimmed.len() - 1]),
        )
    } else {
        (trimmed, None)
    };

    if let Some(opts) = opts_str {
        for pair in opts.split(',') {
            let Some((k, v)) = pair.split_once('=') else {
                continue;
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "n" | "parallel" | "parallelism" | "routes" => {
                    if let Ok(n) = val.parse::<usize>() {
                        controls.parallelism = Some(n.clamp(1, MAX_ROUTES));
                    }
                }
                "steps" | "depth" | "max_steps" => {
                    if let Ok(s) = val.parse::<u32>() {
                        controls.max_steps = Some(s.max(1));
                    }
                }
                "tools" => {
                    controls.tools_enabled = parse_bool_flag(val);
                }
                "comm" | "communication" => {
                    controls.communication_enabled = parse_bool_flag(val);
                }
                "effort" => {
                    controls.reasoning_effort = Some(val.to_owned());
                }
                "budget" => {
                    if let Ok(b) = val.parse::<u32>() {
                        controls.thinking_budget = Some(b);
                    }
                }
                "locale" | "lang" => {
                    if let Some(loc) = PromptLocale::parse(val) {
                        controls.locale = Some(loc);
                    }
                }
                "policy" => {
                    if let Some(p) = ReasoningPolicyKind::parse(val) {
                        controls.policy = Some(p);
                    }
                }
                "max_routes" | "max_n" => {
                    if let Ok(m) = val.parse::<usize>() {
                        controls.max_routes = Some(m.clamp(1, MAX_ROUTES));
                    }
                }
                "token_budget" | "tokens" => {
                    if let Ok(tb) = val.parse::<u64>() {
                        controls.total_token_budget = Some(tb);
                    }
                }
                "max_cost" | "cost" => {
                    if let Ok(c) = val.parse::<f64>()
                        && c.is_finite()
                        && c >= 0.0
                    {
                        controls.max_cost_usd = Some(c);
                    }
                }
                _ => {}
            }
        }
    }

    if let Some(bracket_body) = core.strip_prefix("pro[").and_then(|s| s.strip_suffix(']')) {
        let models: Vec<String> = bracket_body
            .split([',', '|'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        let primary = models.first().cloned().unwrap_or_default();
        if !models.is_empty() {
            controls.models = Some(models);
        }
        return (primary, controls);
    }

    let clean_model = core.strip_suffix(":pro").unwrap_or(core).trim().to_owned();
    (clean_model, controls)
}

fn parse_bool_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// Merge Controls precedence: Model DSL < HTTP `X-Pro-*` headers < JSON `"pro": {...}` body.
pub fn merge_request_controls(
    dsl: ProRequestControls,
    headers: Option<&HeaderMap>,
    body: Option<ProRequestControls>,
) -> ProRequestControls {
    let mut out = dsl;

    if let Some(hdrs) = headers {
        let get_str = |name: &str| {
            hdrs.get(name)
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        };
        if let Some(v) = get_str("x-pro-parallelism").and_then(|s| s.parse::<usize>().ok()) {
            out.parallelism = Some(v.clamp(1, MAX_ROUTES));
        }
        if let Some(v) = get_str("x-pro-max-steps").and_then(|s| s.parse::<u32>().ok()) {
            out.max_steps = Some(v.max(1));
        }
        if let Some(v) = get_str("x-pro-tools").and_then(parse_bool_flag) {
            out.tools_enabled = Some(v);
        }
        if let Some(v) = get_str("x-pro-communication").and_then(parse_bool_flag) {
            out.communication_enabled = Some(v);
        }
        if let Some(v) = get_str("x-pro-models") {
            let list: Vec<String> = v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .collect();
            if !list.is_empty() {
                out.models = Some(list);
            }
        }
        if let Some(v) = get_str("x-pro-reasoning-effort") {
            out.reasoning_effort = Some(v.to_owned());
        }
        if let Some(v) = get_str("x-pro-thinking-budget").and_then(|s| s.parse::<u32>().ok()) {
            out.thinking_budget = Some(v);
        }
        if let Some(v) = get_str("x-pro-summary-model") {
            out.summary_model = Some(v.to_owned());
        }
        if let Some(v) = get_str("x-pro-synthesis-model") {
            out.synthesis_model = Some(v.to_owned());
        }
        if let Some(v) = get_str("x-pro-locale").and_then(PromptLocale::parse) {
            out.locale = Some(v);
        }
        if let Some(v) = get_str("x-pro-policy").and_then(ReasoningPolicyKind::parse) {
            out.policy = Some(v);
        }
        if let Some(v) = get_str("x-pro-initial-routes").and_then(|s| s.parse::<usize>().ok()) {
            out.initial_routes = Some(v.clamp(1, MAX_ROUTES));
        }
        if let Some(v) = get_str("x-pro-max-routes").and_then(|s| s.parse::<usize>().ok()) {
            out.max_routes = Some(v.clamp(1, MAX_ROUTES));
        }
        if let Some(v) = get_str("x-pro-initial-depth").and_then(|s| s.parse::<u32>().ok()) {
            out.initial_depth = Some(v.max(1));
        }
        if let Some(v) = get_str("x-pro-token-budget").and_then(|s| s.parse::<u64>().ok()) {
            out.total_token_budget = Some(v);
        }
        if let Some(v) = get_str("x-pro-max-cost-usd").and_then(|s| s.parse::<f64>().ok())
            && v.is_finite()
            && v >= 0.0
        {
            out.max_cost_usd = Some(v);
        }
        if let Some(v) = get_str("x-pro-independent-explore-ms").and_then(|s| s.parse::<f64>().ok())
            && v.is_finite()
            && v >= 0.0
        {
            out.independent_explore_ms = Some(v);
        }
    }

    if let Some(b) = body {
        if b.parallelism.is_some() {
            out.parallelism = b.parallelism.map(|n| n.clamp(1, MAX_ROUTES));
        }
        if b.max_steps.is_some() {
            out.max_steps = b.max_steps.map(|s| s.max(1));
        }
        if b.tools_enabled.is_some() {
            out.tools_enabled = b.tools_enabled;
        }
        if b.communication_enabled.is_some() {
            out.communication_enabled = b.communication_enabled;
        }
        if b.communication_mode.is_some() {
            out.communication_mode = b.communication_mode;
        }
        if b.models.is_some() {
            out.models = b.models;
        }
        if b.routes.is_some() {
            out.routes = b.routes;
        }
        if b.summary_model.is_some() {
            out.summary_model = b.summary_model;
        }
        if b.synthesis_model.is_some() {
            out.synthesis_model = b.synthesis_model;
        }
        if b.reasoning_effort.is_some() {
            out.reasoning_effort = b.reasoning_effort;
        }
        if b.thinking_budget.is_some() {
            out.thinking_budget = b.thinking_budget;
        }
        if b.consensus_quorum.is_some() {
            out.consensus_quorum = b.consensus_quorum;
        }
        if b.first_summary_ms.is_some() {
            out.first_summary_ms = b.first_summary_ms;
        }
        if b.summary_interval_ms.is_some() {
            out.summary_interval_ms = b.summary_interval_ms;
        }
        if b.interaction_debounce_ms.is_some() {
            out.interaction_debounce_ms = b.interaction_debounce_ms;
        }
        if b.preempt_after_ms.is_some() {
            out.preempt_after_ms = b.preempt_after_ms;
        }
        if b.preempt_min_chars.is_some() {
            out.preempt_min_chars = b.preempt_min_chars;
        }
        if b.min_explore_ms.is_some() {
            out.min_explore_ms = b.min_explore_ms;
        }
        if b.max_explore_ms.is_some() {
            out.max_explore_ms = b.max_explore_ms;
        }
        if b.summary_timeout_ms.is_some() {
            out.summary_timeout_ms = b.summary_timeout_ms;
        }
        if b.locale.is_some() {
            out.locale = b.locale;
        }
        if b.policy.is_some() {
            out.policy = b.policy;
        }
        if b.initial_routes.is_some() {
            out.initial_routes = b.initial_routes.map(|n| n.clamp(1, MAX_ROUTES));
        }
        if b.max_routes.is_some() {
            out.max_routes = b.max_routes.map(|n| n.clamp(1, MAX_ROUTES));
        }
        if b.initial_depth.is_some() {
            out.initial_depth = b.initial_depth.map(|s| s.max(1));
        }
        if b.total_token_budget.is_some() {
            out.total_token_budget = b.total_token_budget;
        }
        if b.max_cost_usd.is_some() {
            out.max_cost_usd = b.max_cost_usd.filter(|c| c.is_finite() && *c >= 0.0);
        }
        if b.independent_explore_ms.is_some() {
            out.independent_explore_ms = b
                .independent_explore_ms
                .filter(|ms| ms.is_finite() && *ms >= 0.0);
        }
    }

    out
}

pub fn is_loopback_bind(bind_addr: &str) -> bool {
    let trimmed = bind_addr.trim();
    if let Ok(sock) = trimmed.parse::<SocketAddr>() {
        return sock.ip().is_loopback();
    }

    let host = if let Some(rest) = trimmed.strip_prefix('[') {
        match rest.split_once(']') {
            Some((h, _)) => h,
            None => return false,
        }
    } else if let Some((h, _port)) = trimmed.rsplit_once(':') {
        h
    } else {
        trimmed
    };

    let normalized = host.trim().trim_end_matches('.');
    if normalized.eq_ignore_ascii_case("localhost") {
        return true;
    }
    normalized
        .parse::<IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

fn is_blocked_ipv4(ip: Ipv4Addr) -> bool {
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.octets()[0] == 0
        || ip.is_broadcast()
        || ip.is_multicast()
}

fn is_blocked_ipv6(ip: Ipv6Addr) -> bool {
    if ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() {
        return true;
    }
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_blocked_ipv4(v4);
    }
    let seg0 = ip.segments()[0];
    // fe80::/10 link-local
    if (seg0 & 0xffc0) == 0xfe80 {
        return true;
    }
    // fc00::/7 unique local (private)
    if (seg0 & 0xfe00) == 0xfc00 {
        return true;
    }
    false
}

pub(crate) fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_blocked_ipv4(v4),
        IpAddr::V6(v6) => is_blocked_ipv6(v6),
    }
}

pub fn validate_custom_base_url(
    raw_url: &str,
    allow_private_for_tests: bool,
) -> Result<String, String> {
    let trimmed = raw_url.trim();
    let parsed = reqwest::Url::parse(trimmed)
        .map_err(|e| format!("Invalid custom upstream base_url '{trimmed}': {e}"))?;

    match parsed.scheme() {
        "http" | "https" => {}
        other => {
            return Err(format!(
                "Disallowed custom upstream base_url scheme '{other}': only http and https are allowed"
            ));
        }
    }

    let Some(raw_host) = parsed.host_str() else {
        return Err(format!(
            "Invalid custom upstream base_url '{trimmed}': missing host"
        ));
    };

    if !allow_private_for_tests {
        let bare_host = raw_host
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(raw_host);
        let normalized_host = bare_host.trim_end_matches('.').to_ascii_lowercase();

        if normalized_host == "localhost" || normalized_host.ends_with(".localhost") {
            return Err(format!(
                "Blocked custom upstream base_url '{trimmed}': loopback host '{raw_host}' is not allowed"
            ));
        }

        if let Ok(ip) = bare_host.parse::<IpAddr>() {
            if is_blocked_ip(ip) {
                return Err(format!(
                    "Blocked custom upstream base_url '{trimmed}': non-public IP '{ip}' is not allowed"
                ));
            }
        } else {
            let port = parsed.port_or_known_default().unwrap_or(443);
            let resolved: Vec<SocketAddr> = (bare_host, port)
                .to_socket_addrs()
                .map_err(|e| format!("Failed to resolve custom upstream host '{bare_host}': {e}"))?
                .collect();
            if resolved.is_empty() {
                return Err(format!(
                    "Blocked custom upstream base_url '{trimmed}': host '{bare_host}' resolved to no addresses"
                ));
            }
            for addr in resolved {
                if is_blocked_ip(addr.ip()) {
                    return Err(format!(
                        "Blocked custom upstream base_url '{trimmed}': host '{bare_host}' resolved to non-public IP '{}'",
                        addr.ip()
                    ));
                }
            }
        }
    }

    Ok(trimmed.trim_end_matches('/').to_owned())
}

impl ServerConfig {
    /// Reject binding to non-loopback addresses without `PRO_API_KEY` unless explicitly overridden.
    pub fn validate_bind_security(&self) -> Result<(), String> {
        let has_server_key = self
            .server_api_key
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());

        if !is_loopback_bind(&self.bind) && !has_server_key && !self.allow_unauthenticated_public {
            return Err(format!(
                "Refusing to bind on non-loopback address '{}' without PRO_API_KEY. Set PRO_API_KEY (--server-api-key) to protect this gateway, or pass --allow-unauthenticated-public (PRO_ALLOW_UNAUTHENTICATED_PUBLIC=true) to override.",
                self.bind
            ));
        }
        Ok(())
    }

    fn validate_caller_base_url(&self, raw_url: &str) -> Result<String, String> {
        if !self.allow_custom_base_url {
            return Err(
                "Custom upstream base_url overrides (x-upstream-base-url / pro.routes[].base_url) are disabled by default for SSRF protection; start the server with --allow-custom-base-url (PRO_ALLOW_CUSTOM_BASE_URL=true) to enable"
                    .to_owned(),
            );
        }
        validate_custom_base_url(raw_url, self.allow_private_custom_base_url_for_tests)
    }

    pub fn resolve_endpoint_spec(
        &self,
        model_spec: &str,
        caller_api_key: Option<&str>,
        override_base_url: Option<&str>,
        override_api_key: Option<&str>,
        header_protocol: Option<UpstreamProtocol>,
    ) -> Result<ResolvedEndpoint, String> {
        self.resolve_endpoint_inner(
            model_spec,
            caller_api_key,
            override_base_url,
            None,
            override_api_key,
            header_protocol,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_endpoint_inner(
        &self,
        model_spec: &str,
        caller_api_key: Option<&str>,
        caller_override_base_url: Option<&str>,
        operator_override_base_url: Option<&str>,
        override_api_key: Option<&str>,
        header_protocol: Option<UpstreamProtocol>,
    ) -> Result<ResolvedEndpoint, String> {
        let stripped = model_spec.strip_suffix(":pro").unwrap_or(model_spec).trim();
        if stripped.is_empty() {
            return Err("Model identifier must not be empty".to_owned());
        }

        let validated_caller_url = match caller_override_base_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(url) => Some(self.validate_caller_base_url(url)?),
            None => None,
        };

        let (explicit_prefix, wire_model) = if let Some(rest) = stripped.strip_prefix("anthropic:")
        {
            (Some(UpstreamProtocol::Anthropic), rest)
        } else if let Some(rest) = stripped.strip_prefix("openai:") {
            (Some(UpstreamProtocol::OpenAi), rest)
        } else {
            (None, stripped)
        };

        let configured = explicit_prefix
            .or(header_protocol)
            .unwrap_or_else(|| self.upstream_format.into());

        let effective_base_hint = validated_caller_url
            .as_deref()
            .or_else(|| {
                operator_override_base_url
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or(&self.upstream_base_url);
        let protocol = match configured {
            UpstreamProtocol::OpenAi => UpstreamProtocol::OpenAi,
            UpstreamProtocol::Anthropic => UpstreamProtocol::Anthropic,
            UpstreamProtocol::Auto => {
                let lower = wire_model.to_ascii_lowercase();
                if lower.starts_with("claude-") && !effective_base_hint.contains("openrouter.ai") {
                    UpstreamProtocol::Anthropic
                } else {
                    UpstreamProtocol::OpenAi
                }
            }
        };

        let untrusted_custom_url =
            validated_caller_url.is_some() && !self.allow_private_custom_base_url_for_tests;
        let base_url = if let Some(url) = validated_caller_url {
            url
        } else if let Some(url) = operator_override_base_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            url.trim_end_matches('/').to_owned()
        } else {
            match protocol {
                UpstreamProtocol::Anthropic => {
                    self.anthropic_base_url.trim_end_matches('/').to_owned()
                }
                _ => self.upstream_base_url.trim_end_matches('/').to_owned(),
            }
        };

        let server_key_configured = self
            .server_api_key
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());

        let configured_key = override_api_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| match protocol {
                UpstreamProtocol::Anthropic => self
                    .anthropic_api_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        self.upstream_api_key
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    }),
                _ => self
                    .upstream_api_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty()),
            });

        // Never leak the gateway's PRO_API_KEY to external upstream providers.
        let caller_passthrough_key = if server_key_configured {
            None
        } else {
            caller_api_key.map(str::trim).filter(|s| !s.is_empty())
        };

        let api_key = configured_key
            .or(caller_passthrough_key)
            .ok_or_else(|| {
                if server_key_configured {
                    "Missing upstream API key: PRO_API_KEY is isolated from upstream providers; configure UPSTREAM_API_KEY / ANTHROPIC_API_KEY or pass X-Upstream-Api-Key header".to_owned()
                } else {
                    "Missing upstream API key: set UPSTREAM_API_KEY / ANTHROPIC_API_KEY or pass Authorization / x-api-key / X-Upstream-Api-Key header".to_owned()
                }
            })?
            .to_owned();

        Ok(ResolvedEndpoint {
            protocol,
            base_url,
            api_key,
            wire_model: wire_model.to_owned(),
            untrusted_custom_url,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_turn_plan(
        &self,
        raw_requested_model: &str,
        caller_api_key: Option<&str>,
        headers: Option<&HeaderMap>,
        body_controls: Option<ProRequestControls>,
        req_temperature: Option<f64>,
        req_max_tokens: Option<u32>,
        req_reasoning_effort: Option<String>,
        req_thinking_budget: Option<u32>,
    ) -> Result<ResolvedTurnPlan, String> {
        self.resolve_turn_plan_with_endpoint(
            raw_requested_model,
            headers,
            body_controls,
            req_temperature,
            req_max_tokens,
            req_reasoning_effort,
            req_thinking_budget,
            |model, caller_url, operator_url, api_key, protocol| {
                self.resolve_endpoint_inner(
                    model,
                    caller_api_key,
                    caller_url,
                    operator_url,
                    api_key,
                    protocol,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_local_turn_plan(
        &self,
        raw_requested_model: &str,
        available_models: &[String],
        headers: Option<&HeaderMap>,
        body_controls: Option<ProRequestControls>,
        req_temperature: Option<f64>,
        req_max_tokens: Option<u32>,
        req_reasoning_effort: Option<String>,
        req_thinking_budget: Option<u32>,
    ) -> Result<ResolvedTurnPlan, String> {
        self.resolve_turn_plan_with_endpoint(
            raw_requested_model,
            headers,
            body_controls,
            req_temperature,
            req_max_tokens,
            req_reasoning_effort,
            req_thinking_budget,
            |model, caller_url, operator_url, api_key, protocol| {
                if caller_url.is_some() || operator_url.is_some() || api_key.is_some() || protocol.is_some() {
                    return Err("Embedded Pro uses local models and accepts no upstream endpoint overrides.".to_owned());
                }
                let model = model.strip_suffix(":pro").unwrap_or(model).trim();
                let model = model.strip_prefix("openai:").unwrap_or(model);
                if !available_models.iter().any(|available| available == model) {
                    return Err(format!("Model '{model}' is unavailable for local Pro inference."));
                }
                Ok(ResolvedEndpoint {
                    protocol: UpstreamProtocol::OpenAi,
                    base_url: String::new(),
                    api_key: String::new(),
                    wire_model: model.to_owned(),
                    untrusted_custom_url: false,
                })
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_turn_plan_with_endpoint(
        &self,
        raw_requested_model: &str,
        headers: Option<&HeaderMap>,
        body_controls: Option<ProRequestControls>,
        req_temperature: Option<f64>,
        req_max_tokens: Option<u32>,
        req_reasoning_effort: Option<String>,
        req_thinking_budget: Option<u32>,
        resolve_endpoint: impl Fn(
            &str,
            Option<&str>,
            Option<&str>,
            Option<&str>,
            Option<UpstreamProtocol>,
        ) -> Result<ResolvedEndpoint, String>,
    ) -> Result<ResolvedTurnPlan, String> {
        let (dsl_model, dsl_controls) = parse_model_dsl(raw_requested_model);
        let controls = merge_request_controls(dsl_controls, headers, body_controls);

        let header_upstream_url = headers
            .and_then(|h| h.get("x-upstream-base-url"))
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let header_upstream_api_key = headers
            .and_then(|h| h.get("x-upstream-api-key"))
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let header_protocol = headers
            .and_then(|h| h.get("x-upstream-format"))
            .and_then(|v| v.to_str().ok())
            .and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
                "anthropic" => Some(UpstreamProtocol::Anthropic),
                "openai" => Some(UpstreamProtocol::OpenAi),
                "auto" => Some(UpstreamProtocol::Auto),
                _ => None,
            });

        let default_model_pool: Option<Vec<String>> = self.default_models.as_deref().map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(ToOwned::to_owned)
                .collect()
        });
        let model_pool = controls
            .models
            .as_ref()
            .filter(|m| !m.is_empty())
            .or_else(|| default_model_pool.as_ref().filter(|m| !m.is_empty()));

        let primary_model_str = if !dsl_model.is_empty() {
            dsl_model.as_str()
        } else if let Some(first) = model_pool.and_then(|m| m.first()) {
            first.as_str()
        } else {
            return Err("Request is missing a target model".to_owned());
        };

        let requested_initial_routes = controls.initial_routes.or(controls.parallelism);
        let route_count =
            if let Some(explicit_routes) = controls.routes.as_ref().filter(|r| !r.is_empty()) {
                requested_initial_routes
                    .unwrap_or(explicit_routes.len())
                    .clamp(1, MAX_ROUTES)
            } else if let Some(n) = requested_initial_routes {
                n.clamp(1, MAX_ROUTES)
            } else if let Some(pool) = model_pool {
                pool.len()
                    .max(self.default_parallelism)
                    .clamp(1, MAX_ROUTES)
            } else {
                self.default_parallelism.clamp(1, MAX_ROUTES)
            };

        let global_max_steps = controls
            .initial_depth
            .or(controls.max_steps)
            .unwrap_or(self.default_max_steps)
            .max(1);
        let global_tools_enabled = controls.tools_enabled.unwrap_or(self.default_tools_enabled);
        let global_effort = controls.reasoning_effort.clone().or(req_reasoning_effort);
        let global_budget = controls
            .thinking_budget
            .or(req_thinking_budget)
            .unwrap_or(self.anthropic_thinking_budget);

        let mut routes = Vec::with_capacity(route_count);
        for i in 0..route_count {
            let route_spec: Option<&RouteOverrideSpec> =
                controls.routes.as_ref().and_then(|list| list.get(i));

            let chosen_model = route_spec
                .and_then(|r| r.model.as_deref())
                .or_else(|| model_pool.map(|pool| pool[i % pool.len()].as_str()))
                .unwrap_or(primary_model_str);

            let endpoint = resolve_endpoint(
                chosen_model,
                route_spec
                    .and_then(|r| r.base_url.as_deref())
                    .or(header_upstream_url),
                None,
                route_spec
                    .and_then(|r| r.api_key.as_deref())
                    .or(header_upstream_api_key),
                header_protocol,
            )?;

            let tools_enabled = route_spec
                .and_then(|r| r.tools_enabled)
                .unwrap_or(global_tools_enabled);
            let max_steps = route_spec
                .and_then(|r| r.max_steps)
                .unwrap_or(global_max_steps)
                .max(1);

            let comm_mode = route_spec
                .and_then(|r| r.communication_mode)
                .or(controls.communication_mode)
                .unwrap_or_else(|| {
                    if !tools_enabled
                        && endpoint.protocol != UpstreamProtocol::Anthropic
                        && !endpoint
                            .wire_model
                            .to_ascii_lowercase()
                            .contains("deepseek")
                    {
                        CommunicationMode::Draft
                    } else if endpoint
                        .wire_model
                        .to_ascii_lowercase()
                        .contains("deepseek")
                    {
                        CommunicationMode::Inline
                    } else {
                        CommunicationMode::Tools
                    }
                });

            routes.push(ResolvedRouteExecution {
                endpoint,
                max_steps,
                tools_enabled,
                communication_mode: comm_mode,
                reasoning_effort: route_spec
                    .and_then(|r| r.reasoning_effort.clone())
                    .or_else(|| global_effort.clone()),
                thinking_budget: route_spec
                    .and_then(|r| r.thinking_budget)
                    .unwrap_or(global_budget),
                temperature: route_spec.and_then(|r| r.temperature).or(req_temperature),
                max_tokens: route_spec.and_then(|r| r.max_tokens).or(req_max_tokens),
            });
        }

        let synthesis_model_str = controls
            .synthesis_model
            .as_deref()
            .unwrap_or(primary_model_str);
        let synthesis_endpoint = resolve_endpoint(
            synthesis_model_str,
            header_upstream_url,
            None,
            header_upstream_api_key,
            header_protocol,
        )?;

        let summary_endpoint = if let Some(sum_model) = controls
            .summary_model
            .as_deref()
            .or(self.summary_model.as_deref())
            .filter(|s| !s.trim().is_empty())
        {
            let operator_summary_url = self
                .summary_base_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            resolve_endpoint(
                sum_model,
                if operator_summary_url.is_some() {
                    None
                } else {
                    header_upstream_url
                },
                operator_summary_url,
                self.summary_api_key.as_deref().or(header_upstream_api_key),
                header_protocol,
            )?
        } else {
            synthesis_endpoint.clone()
        };

        Ok(ResolvedTurnPlan {
            routes,
            summary_endpoint,
            synthesis_endpoint,
            synthesis_reasoning_effort: global_effort,
            synthesis_thinking_budget: Some(global_budget),
            synthesis_temperature: req_temperature,
            synthesis_max_tokens: req_max_tokens,
            controls,
        })
    }
}
