use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::{Mutex, Notify, mpsc};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::config::{ResolvedRouteExecution, ResolvedTurnPlan};
use crate::coordinator::{
    CommunicationMode, CoordinatorAction, CoordinatorConfig, CoordinatorRouteSpec, ProCoordinator,
    ToolResolution,
};
use crate::scanner::RouteId;
use crate::tools::{
    SharedToolExecutor, SingleflightTools, canonicalize_json_str, claim_graph_builtin_tools,
    coordinator_builtin_tools_with_naming, summarize_tool_args,
};
use crate::types::{
    ContentBlock, ProMessage, ProStreamEvent, ProToolDefinition, ProUsage, Role, StopReason,
};
use crate::upstream::{ModelCallParams, ToolCallItem, UpstreamClient, UpstreamDelta};

const REASONING_BATCH_MS: u64 = 120;
const REASONING_BATCH_CHARS: usize = 4_096;
const COORDINATOR_TICK_MS: u64 = 500;
const DEFAULT_SUMMARY_TIMEOUT_MS: u64 = 25_000;
const PRO_SUMMARY_MAX_TOKENS: u32 = 480;
const MAX_TOOL_TURNS_PER_STEP: usize = 8;

pub struct ProTurnInput {
    pub plan: ResolvedTurnPlan,
    pub system: Option<String>,
    pub initial_messages: Vec<ProMessage>,
    pub upstream: Arc<dyn UpstreamClient>,
    pub tool_executor: SharedToolExecutor,
    pub cancel: CancellationToken,
}

fn extract_trailing_user_question(messages: &[ProMessage]) -> String {
    for msg in messages.iter().rev() {
        if msg.role != Role::User {
            continue;
        }
        let text = msg.text_joined();
        if !text.is_empty() {
            return text;
        }
    }
    String::new()
}

enum RuntimeEvent {
    Actions(Vec<CoordinatorAction>),
    StepFinished {
        route: RouteId,
        step_index: u32,
        updated_history: Vec<ProMessage>,
        outcome: Result<String, String>,
    },
}

struct TurnSharedState {
    coordinator: Mutex<ProCoordinator>,
    step_cancels: Mutex<HashMap<(RouteId, u32), CancellationToken>>,
    summary_cancels: Mutex<HashMap<u32, CancellationToken>>,
    synthesis_cancel: Mutex<Option<CancellationToken>>,
    singleflight: SingleflightTools,
    usage: Mutex<ProUsage>,
    has_published_summary: Mutex<bool>,
    synthesis_stop_reason: Mutex<StopReason>,
    fatal_error: Mutex<Option<String>>,
    turn_completed: Mutex<bool>,
    wake: Notify,
    clock_origin: Instant,
}

impl TurnSharedState {
    fn now_ms(&self) -> f64 {
        self.clock_origin.elapsed().as_secs_f64() * 1000.0
    }

    async fn add_usage(
        &self,
        model: &str,
        delta: ProUsage,
        event_tx: &mpsc::UnboundedSender<ProStreamEvent>,
        runtime_tx: &mpsc::UnboundedSender<RuntimeEvent>,
    ) {
        if delta == ProUsage::default() {
            return;
        }
        let merged = {
            let mut u = self.usage.lock().await;
            u.merge(delta);
            *u
        };
        let _ = event_tx.send(ProStreamEvent::Usage(merged));
        let budget_actions = {
            let mut coord = self.coordinator.lock().await;
            if coord.is_cancelled() {
                Vec::new()
            } else {
                coord.record_usage(model, delta, self.now_ms())
            }
        };
        if !budget_actions.is_empty() {
            let _ = runtime_tx.send(RuntimeEvent::Actions(budget_actions));
        }
    }

    async fn abort_all_children(&self) {
        {
            let mut coord = self.coordinator.lock().await;
            coord.cancel();
        }
        for (_, tok) in self.step_cancels.lock().await.drain() {
            tok.cancel();
        }
        for (_, tok) in self.summary_cancels.lock().await.drain() {
            tok.cancel();
        }
        if let Some(tok) = self.synthesis_cancel.lock().await.take() {
            tok.cancel();
        }
        self.wake.notify_waiters();
    }
}

pub fn spawn_pro_turn(input: ProTurnInput) -> mpsc::UnboundedReceiver<ProStreamEvent> {
    let (event_tx, event_rx) = mpsc::unbounded_channel();

    tokio::spawn(async move {
        let route_count = input.plan.routes.len().max(1);
        let user_question = extract_trailing_user_question(&input.initial_messages);
        let coord_routes: Vec<CoordinatorRouteSpec> = input
            .plan
            .routes
            .iter()
            .map(|r| CoordinatorRouteSpec {
                max_steps: r.max_steps,
                model_label: r.endpoint.wire_model.clone(),
                communication_mode: r.communication_mode,
            })
            .collect();
        let coord_cfg =
            CoordinatorConfig::from_controls(user_question, coord_routes, &input.plan.controls);

        // Single-state-owner vectors: mutated exclusively inside this event loop so preempted/stale
        // worker steps can never overwrite newer route histories.
        let mut route_execs: Vec<ResolvedRouteExecution> = input.plan.routes.clone();
        let mut route_histories: Vec<Vec<ProMessage>> =
            vec![input.initial_messages.clone(); route_count];

        let shared = Arc::new(TurnSharedState {
            coordinator: Mutex::new(ProCoordinator::new(coord_cfg)),
            step_cancels: Mutex::new(HashMap::new()),
            summary_cancels: Mutex::new(HashMap::new()),
            synthesis_cancel: Mutex::new(None),
            singleflight: SingleflightTools::default(),
            usage: Mutex::new(ProUsage::default()),
            has_published_summary: Mutex::new(false),
            synthesis_stop_reason: Mutex::new(StopReason::EndTurn),
            fatal_error: Mutex::new(None),
            turn_completed: Mutex::new(false),
            wake: Notify::new(),
            clock_origin: Instant::now(),
        });

        let (runtime_tx, mut runtime_rx) = mpsc::unbounded_channel::<RuntimeEvent>();
        let initial_actions = {
            let mut coord = shared.coordinator.lock().await;
            coord.poll_next_actions(shared.now_ms())
        };
        if !initial_actions.is_empty() {
            let _ = runtime_tx.send(RuntimeEvent::Actions(initial_actions));
        }

        let mut tasks = JoinSet::new();
        let mut tick = tokio::time::interval(Duration::from_millis(COORDINATOR_TICK_MS));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

        loop {
            if input.cancel.is_cancelled() {
                shared.abort_all_children().await;
                break;
            }
            if *shared.turn_completed.lock().await {
                break;
            }

            tokio::select! {
                _ = input.cancel.cancelled() => {
                    shared.abort_all_children().await;
                    break;
                }
                Some(ev) = runtime_rx.recv() => {
                    match ev {
                        RuntimeEvent::Actions(actions) => {
                            dispatch_actions(
                                actions,
                                &shared,
                                &input,
                                &mut route_execs,
                                &mut route_histories,
                                &event_tx,
                                &runtime_tx,
                                &mut tasks,
                            ).await;
                        }
                        RuntimeEvent::StepFinished {
                            route,
                            step_index,
                            updated_history,
                            outcome,
                        } => {
                            let next_actions = {
                                let mut coord = shared.coordinator.lock().await;
                                if coord.is_cancelled() || !coord.is_active_step(route, step_index) {
                                    // Stale or preempted step: discard its history cleanly!
                                    Vec::new()
                                } else {
                                    if let Some(slot) = route_histories.get_mut(route.0) {
                                        *slot = updated_history;
                                    }
                                    match outcome {
                                        Ok(collected_text) => coord.complete_route_step(
                                            route,
                                            step_index,
                                            &collected_text,
                                            shared.now_ms(),
                                        ),
                                        Err(err) => coord.fail_route_step(
                                            route,
                                            step_index,
                                            err,
                                            shared.now_ms(),
                                        ),
                                    }
                                }
                            };
                            if !next_actions.is_empty() {
                                dispatch_actions(
                                    next_actions,
                                    &shared,
                                    &input,
                                    &mut route_execs,
                                    &mut route_histories,
                                    &event_tx,
                                    &runtime_tx,
                                    &mut tasks,
                                ).await;
                            }
                        }
                    }
                }
                _ = tick.tick() => {
                    let actions = {
                        let mut coord = shared.coordinator.lock().await;
                        if coord.is_cancelled() {
                            Vec::new()
                        } else {
                            coord.poll_next_actions(shared.now_ms())
                        }
                    };
                    if !actions.is_empty() {
                        dispatch_actions(
                            actions,
                            &shared,
                            &input,
                            &mut route_execs,
                            &mut route_histories,
                            &event_tx,
                            &runtime_tx,
                            &mut tasks,
                        ).await;
                    }
                }
                Some(_) = tasks.join_next(), if !tasks.is_empty() => {
                    // Drain any follow-up events on next loop iteration.
                }
                _ = shared.wake.notified() => {}
            }
        }

        if input.cancel.is_cancelled() {
            tasks.abort_all();
            return;
        }

        if let Some(err_msg) = shared.fatal_error.lock().await.clone() {
            shared.abort_all_children().await;
            tasks.abort_all();
            let _ = event_tx.send(ProStreamEvent::Error(err_msg));
            return;
        }

        while tasks.join_next().await.is_some() {}

        let final_usage = *shared.usage.lock().await;
        let stop_reason = *shared.synthesis_stop_reason.lock().await;
        let _ = event_tx.send(ProStreamEvent::Done {
            stop_reason,
            usage: final_usage,
        });
    });

    event_rx
}

#[allow(clippy::too_many_arguments)]
async fn dispatch_actions(
    actions: Vec<CoordinatorAction>,
    shared: &Arc<TurnSharedState>,
    input: &ProTurnInput,
    route_execs: &mut Vec<ResolvedRouteExecution>,
    route_histories: &mut Vec<Vec<ProMessage>>,
    event_tx: &mpsc::UnboundedSender<ProStreamEvent>,
    runtime_tx: &mpsc::UnboundedSender<RuntimeEvent>,
    tasks: &mut JoinSet<()>,
) {
    for action in actions {
        if input.cancel.is_cancelled() || shared.coordinator.lock().await.is_cancelled() {
            return;
        }
        match action {
            CoordinatorAction::SpawnRoute {
                route,
                template_index,
                ..
            } => {
                let template = route_execs
                    .get(template_index)
                    .or_else(|| route_execs.first())
                    .cloned();
                if let Some(exec) = template {
                    while route_execs.len() <= route.0 {
                        route_execs.push(exec.clone());
                    }
                }
                while route_histories.len() <= route.0 {
                    route_histories.push(input.initial_messages.clone());
                }
            }
            CoordinatorAction::AbortStep {
                route, step_index, ..
            } => {
                if let Some(tok) = shared
                    .step_cancels
                    .lock()
                    .await
                    .remove(&(route, step_index))
                {
                    tok.cancel();
                }
            }
            CoordinatorAction::StartStep {
                route,
                step_index,
                continuation_prompt,
            } => {
                let Some(route_exec) = route_execs.get(route.0).cloned() else {
                    continue;
                };
                let history_snapshot = route_histories
                    .get(route.0)
                    .cloned()
                    .unwrap_or_else(|| input.initial_messages.clone());

                let step_cancel = input.cancel.child_token();
                shared
                    .step_cancels
                    .lock()
                    .await
                    .insert((route, step_index), step_cancel.clone());
                let shared_c = Arc::clone(shared);
                let outer_sys = input.system.clone();
                let upstream = Arc::clone(&input.upstream);
                let tool_exec = Arc::clone(&input.tool_executor);
                let outer_cancel = input.cancel.clone();
                let ev_tx = event_tx.clone();
                let rt_tx = runtime_tx.clone();
                tasks.spawn(async move {
                    run_route_step(
                        route,
                        step_index,
                        route_exec,
                        history_snapshot,
                        continuation_prompt,
                        step_cancel,
                        outer_cancel,
                        shared_c,
                        outer_sys,
                        upstream,
                        tool_exec,
                        ev_tx,
                        rt_tx,
                    )
                    .await;
                });
            }
            CoordinatorAction::RunSummary {
                summary_seq,
                prompt,
            } => {
                let sum_cancel = input.cancel.child_token();
                shared
                    .summary_cancels
                    .lock()
                    .await
                    .insert(summary_seq, sum_cancel.clone());
                let shared_c = Arc::clone(shared);
                let sum_endpoint = input.plan.summary_endpoint.clone();
                let timeout_ms = input
                    .plan
                    .controls
                    .summary_timeout_ms
                    .unwrap_or(DEFAULT_SUMMARY_TIMEOUT_MS);
                let upstream = Arc::clone(&input.upstream);
                let ev_tx = event_tx.clone();
                let rt_tx = runtime_tx.clone();
                tasks.spawn(async move {
                    run_summary_step(
                        summary_seq,
                        prompt,
                        timeout_ms,
                        sum_cancel,
                        shared_c,
                        sum_endpoint,
                        upstream,
                        ev_tx,
                        rt_tx,
                    )
                    .await;
                });
            }
            CoordinatorAction::StartSynthesis { prompt } => {
                let syn_cancel = input.cancel.child_token();
                *shared.synthesis_cancel.lock().await = Some(syn_cancel.clone());
                let shared_c = Arc::clone(shared);
                let plan = input.plan.clone();
                let outer_sys = input.system.clone();
                let initial_msgs = input.initial_messages.clone();
                let upstream = Arc::clone(&input.upstream);
                let ev_tx = event_tx.clone();
                let rt_tx = runtime_tx.clone();
                tasks.spawn(async move {
                    run_synthesis_step(
                        prompt,
                        syn_cancel,
                        shared_c,
                        plan,
                        outer_sys,
                        initial_msgs,
                        upstream,
                        ev_tx,
                        rt_tx,
                    )
                    .await;
                });
            }
            CoordinatorAction::Fail { reason } => {
                *shared.fatal_error.lock().await = Some(reason);
                *shared.turn_completed.lock().await = true;
                shared.wake.notify_waiters();
            }
            CoordinatorAction::Finish => {
                *shared.turn_completed.lock().await = true;
                shared.wake.notify_waiters();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_route_step(
    route: RouteId,
    step_index: u32,
    route_exec: ResolvedRouteExecution,
    mut history: Vec<ProMessage>,
    continuation_prompt: Option<String>,
    step_cancel: CancellationToken,
    outer_cancel: CancellationToken,
    shared: Arc<TurnSharedState>,
    outer_system: Option<String>,
    upstream: Arc<dyn UpstreamClient>,
    tool_executor: SharedToolExecutor,
    event_tx: mpsc::UnboundedSender<ProStreamEvent>,
    runtime_tx: mpsc::UnboundedSender<RuntimeEvent>,
) {
    if let Some(note) = continuation_prompt {
        history.push(ProMessage::user_text(note));
    }

    let route_system_suffix = {
        let coord = shared.coordinator.lock().await;
        coord.system_prompt_for_route(route)
    };
    let combined_system = match outer_system
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(sys) => Some(format!("{sys}\n\n{route_system_suffix}")),
        None => Some(route_system_suffix),
    };

    let external_tool_defs: Vec<ProToolDefinition> = if route_exec.tools_enabled {
        tool_executor.definitions()
    } else {
        Vec::new()
    };

    let mut collected_text = String::new();
    let mut step_error: Option<String> = None;

    for _turn in 0..MAX_TOOL_TURNS_PER_STEP {
        if step_cancel.is_cancelled() || outer_cancel.is_cancelled() {
            break;
        }

        let (
            active_routes,
            naming_bound,
            comm_enabled,
            claim_graph_enabled,
            locale,
            remaining_tokens,
        ) = {
            let coord = shared.coordinator.lock().await;
            (
                coord.route_count(),
                coord.naming_route_bound(),
                coord.communication_enabled(),
                coord.claim_graph_enabled(),
                coord.locale(),
                coord.remaining_token_budget(),
            )
        };

        if remaining_tokens == Some(0) {
            break;
        }

        let tools: Vec<ProToolDefinition> =
            if route_exec.communication_mode == CommunicationMode::Draft {
                Vec::new()
            } else {
                let mut list = external_tool_defs.clone();
                list.extend(coordinator_builtin_tools_with_naming(
                    active_routes,
                    naming_bound,
                    comm_enabled,
                    route_exec.communication_mode == CommunicationMode::Tools,
                    locale,
                ));
                if claim_graph_enabled {
                    list.extend(claim_graph_builtin_tools(locale));
                }
                list
            };

        let (effective_max_tokens, effective_thinking_budget) = match remaining_tokens {
            Some(rem) if rem < u32::MAX as u64 => {
                let rem_u32 = (rem as u32).max(64);
                let max_tok = Some(route_exec.max_tokens.map_or(rem_u32, |m| m.min(rem_u32)));
                let think_tok = if rem_u32 <= route_exec.thinking_budget {
                    rem_u32.saturating_sub(256)
                } else {
                    route_exec.thinking_budget
                };
                (max_tok, Some(think_tok))
            }
            _ => (route_exec.max_tokens, Some(route_exec.thinking_budget)),
        };

        let (delta_tx, mut delta_rx) = mpsc::unbounded_channel::<UpstreamDelta>();
        let call_params = ModelCallParams {
            endpoint: route_exec.endpoint.clone(),
            system: combined_system.clone(),
            messages: history.clone(),
            tools,
            temperature: route_exec.temperature,
            max_tokens: effective_max_tokens,
            reasoning_effort: route_exec.reasoning_effort.clone(),
            anthropic_thinking_budget: effective_thinking_budget,
        };

        let upstream_c = Arc::clone(&upstream);
        let step_cancel_c = step_cancel.clone();
        let mut call_handle = tokio::spawn(async move {
            upstream_c
                .stream_step(call_params, delta_tx, step_cancel_c)
                .await
        });

        let mut reasoning_buf = String::new();
        let mut turn_text = String::new();
        let mut turn_streamed_chars: usize = 0;
        let mut live_usage = ProUsage::default();
        let mut flush_tick = tokio::time::interval(Duration::from_millis(REASONING_BATCH_MS));
        flush_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let _ = flush_tick.tick().await;

        let step_res = loop {
            tokio::select! {
                res = &mut call_handle => {
                    while let Ok(d) = delta_rx.try_recv() {
                        match d {
                            UpstreamDelta::Reasoning(r) => {
                                turn_streamed_chars += r.chars().count();
                                if route_exec.communication_mode != CommunicationMode::Draft {
                                    reasoning_buf.push_str(&r);
                                }
                            }
                            UpstreamDelta::Text(t) => {
                                turn_streamed_chars += t.chars().count();
                                if route_exec.communication_mode == CommunicationMode::Draft {
                                    reasoning_buf.push_str(&t);
                                } else {
                                    turn_text.push_str(&t);
                                }
                            }
                            UpstreamDelta::Usage(u) => {
                                live_usage = u;
                            }
                        }
                    }
                    break res;
                }
                Some(d) = delta_rx.recv() => {
                    match d {
                        UpstreamDelta::Reasoning(r) => {
                            turn_streamed_chars += r.chars().count();
                            if route_exec.communication_mode != CommunicationMode::Draft {
                                reasoning_buf.push_str(&r);
                            }
                        }
                        UpstreamDelta::Text(t) => {
                            turn_streamed_chars += t.chars().count();
                            if route_exec.communication_mode == CommunicationMode::Draft {
                                reasoning_buf.push_str(&t);
                            } else {
                                turn_text.push_str(&t);
                            }
                        }
                        UpstreamDelta::Usage(u) => {
                            live_usage = u;
                        }
                    }
                    if reasoning_buf.len() >= REASONING_BATCH_CHARS {
                        flush_reasoning_buffer(route, step_index, &mut reasoning_buf, &shared, &runtime_tx).await;
                    }
                }
                _ = flush_tick.tick() => {
                    if !reasoning_buf.is_empty() {
                        flush_reasoning_buffer(route, step_index, &mut reasoning_buf, &shared, &runtime_tx).await;
                    }
                }
            }
        };

        flush_reasoning_buffer(route, step_index, &mut reasoning_buf, &shared, &runtime_tx).await;

        let completion = match step_res {
            Ok(Ok(comp)) => comp,
            Ok(Err(e)) => {
                if live_usage != ProUsage::default() || turn_streamed_chars > 0 {
                    if live_usage.output_tokens == 0 && turn_streamed_chars > 0 {
                        live_usage.output_tokens = (turn_streamed_chars as u64).div_ceil(4);
                    }
                    shared
                        .add_usage(
                            &route_exec.endpoint.wire_model,
                            live_usage,
                            &event_tx,
                            &runtime_tx,
                        )
                        .await;
                }
                step_error = Some(e);
                break;
            }
            Err(join_err) => {
                if live_usage != ProUsage::default() || turn_streamed_chars > 0 {
                    if live_usage.output_tokens == 0 && turn_streamed_chars > 0 {
                        live_usage.output_tokens = (turn_streamed_chars as u64).div_ceil(4);
                    }
                    shared
                        .add_usage(
                            &route_exec.endpoint.wire_model,
                            live_usage,
                            &event_tx,
                            &runtime_tx,
                        )
                        .await;
                }
                step_error = Some(format!("Route task join error: {join_err}"));
                break;
            }
        };

        if !turn_text.trim().is_empty() {
            collected_text = turn_text;
        } else if !completion.final_text.trim().is_empty() {
            collected_text = completion.final_text.clone();
        }

        shared
            .add_usage(
                &route_exec.endpoint.wire_model,
                completion.usage,
                &event_tx,
                &runtime_tx,
            )
            .await;
        history.push(completion.assistant_message);

        if completion.tool_calls.is_empty() {
            break;
        }

        let (tool_results, candidate_accepted) = execute_route_tool_calls(
            route,
            step_index,
            &completion.tool_calls,
            route_exec.tools_enabled,
            &step_cancel,
            &outer_cancel,
            &shared,
            &tool_executor,
            &runtime_tx,
        )
        .await;

        history.push(ProMessage {
            role: Role::Tool,
            content: tool_results,
        });

        if candidate_accepted {
            break;
        }
    }

    shared
        .step_cancels
        .lock()
        .await
        .remove(&(route, step_index));

    if step_cancel.is_cancelled()
        || outer_cancel.is_cancelled()
        || shared.coordinator.lock().await.is_cancelled()
    {
        return;
    }

    let outcome = match step_error {
        Some(err) => Err(err),
        None => Ok(collected_text),
    };
    let _ = runtime_tx.send(RuntimeEvent::StepFinished {
        route,
        step_index,
        updated_history: history,
        outcome,
    });
}

async fn flush_reasoning_buffer(
    route: RouteId,
    step_index: u32,
    buf: &mut String,
    shared: &Arc<TurnSharedState>,
    runtime_tx: &mpsc::UnboundedSender<RuntimeEvent>,
) {
    if buf.is_empty() {
        return;
    }
    let chunk = std::mem::take(buf);
    let actions = {
        let mut coord = shared.coordinator.lock().await;
        coord.push_reasoning_batch(route, step_index, &chunk, shared.now_ms())
    };
    if !actions.is_empty() {
        let _ = runtime_tx.send(RuntimeEvent::Actions(actions));
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_route_tool_calls(
    route: RouteId,
    step_index: u32,
    calls: &[ToolCallItem],
    external_tools_enabled: bool,
    step_cancel: &CancellationToken,
    outer_cancel: &CancellationToken,
    shared: &Arc<TurnSharedState>,
    tool_executor: &SharedToolExecutor,
    runtime_tx: &mpsc::UnboundedSender<RuntimeEvent>,
) -> (Vec<ContentBlock>, bool) {
    let mut results = Vec::with_capacity(calls.len());
    let mut candidate_accepted = false;

    for call in calls {
        let (parsed_args, canonical) = canonicalize_json_str(&call.arguments_json);

        if call.name == "update_peer_status" {
            let text = parsed_args
                .get("text")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let out = shared
                .coordinator
                .lock()
                .await
                .update_peer_status(route, step_index, text);
            results.push(ContentBlock::ToolResult {
                tool_call_id: call.id.clone(),
                content: out,
                is_error: false,
            });
            continue;
        }

        if call.name == "send_peer_message" {
            let to = parsed_args
                .get("to")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("all");
            let kind = parsed_args
                .get("kind")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("evidence");
            let body = parsed_args
                .get("body")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let res = {
                let mut coord = shared.coordinator.lock().await;
                coord.send_peer_message(route, step_index, to, kind, body, shared.now_ms())
            };
            if !res.actions.is_empty() {
                let _ = runtime_tx.send(RuntimeEvent::Actions(res.actions));
            }
            results.push(ContentBlock::ToolResult {
                tool_call_id: call.id.clone(),
                content: res.output,
                is_error: false,
            });
            continue;
        }

        if call.name == "propose_claim" {
            let statement = parsed_args
                .get("statement")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let depends_on = parsed_args
                .get("depends_on")
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(serde_json::Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let blocking = parsed_args
                .get("blocking")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            let evidence = parsed_args
                .get("evidence")
                .and_then(serde_json::Value::as_str)
                .map(ToOwned::to_owned);
            let verifier_ref = parsed_args
                .get("verifier_ref")
                .and_then(serde_json::Value::as_str)
                .map(ToOwned::to_owned);
            let res = {
                let mut coord = shared.coordinator.lock().await;
                coord.propose_claim_tool(
                    route,
                    step_index,
                    statement,
                    depends_on,
                    blocking,
                    evidence,
                    verifier_ref,
                    shared.now_ms(),
                )
            };
            if !res.actions.is_empty() {
                let _ = runtime_tx.send(RuntimeEvent::Actions(res.actions));
            }
            results.push(ContentBlock::ToolResult {
                tool_call_id: call.id.clone(),
                content: res.output,
                is_error: false,
            });
            continue;
        }

        if call.name == "refute_claim" {
            let claim_id = parsed_args
                .get("claim_id")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let counterexample = parsed_args
                .get("counterexample")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            let verifier_ref = parsed_args
                .get("verifier_ref")
                .and_then(serde_json::Value::as_str)
                .map(ToOwned::to_owned);
            let res = {
                let mut coord = shared.coordinator.lock().await;
                coord.refute_claim_tool(
                    route,
                    step_index,
                    claim_id,
                    counterexample,
                    verifier_ref,
                    shared.now_ms(),
                )
            };
            if !res.actions.is_empty() {
                let _ = runtime_tx.send(RuntimeEvent::Actions(res.actions));
            }
            results.push(ContentBlock::ToolResult {
                tool_call_id: call.id.clone(),
                content: res.output,
                is_error: false,
            });
            continue;
        }

        let resolution = {
            let mut coord = shared.coordinator.lock().await;
            coord.resolve_tool_call(route, step_index, &call.name, &canonical)
        };

        match resolution {
            ToolResolution::Immediate {
                output,
                candidate_accepted: accepted,
            } => {
                if accepted {
                    candidate_accepted = true;
                }
                results.push(ContentBlock::ToolResult {
                    tool_call_id: call.id.clone(),
                    content: output,
                    is_error: false,
                });
            }
            ToolResolution::Cached { output, .. } => {
                results.push(ContentBlock::ToolResult {
                    tool_call_id: call.id.clone(),
                    content: output,
                    is_error: false,
                });
            }
            ToolResolution::Inflight { dedup_key } => {
                let maybe_rx = shared.singleflight.subscribe_waiter(&dedup_key).await;
                let Some(mut rx) = maybe_rx else {
                    shared
                        .coordinator
                        .lock()
                        .await
                        .release_inflight_tool(route, None, false);
                    results.push(ContentBlock::ToolResult {
                        tool_call_id: call.id.clone(),
                        content: "In-flight tool finished before attach; retry if needed"
                            .to_owned(),
                        is_error: true,
                    });
                    continue;
                };

                let waited = tokio::select! {
                    _ = step_cancel.cancelled() => None,
                    res = rx.wait_for(Option::is_some) => res.ok().and_then(|r| r.clone()),
                };
                shared.singleflight.release_waiter(&dedup_key).await;
                shared
                    .coordinator
                    .lock()
                    .await
                    .release_inflight_tool(route, None, false);

                match waited {
                    Some(Ok(shared_out)) => {
                        let appendix = shared
                            .coordinator
                            .lock()
                            .await
                            .drain_route_inbox_appendix(route);
                        let content = if appendix.is_empty() {
                            shared_out
                        } else {
                            format!("{shared_out}\n\n{appendix}")
                        };
                        results.push(ContentBlock::ToolResult {
                            tool_call_id: call.id.clone(),
                            content,
                            is_error: false,
                        });
                    }
                    Some(Err(err)) => {
                        results.push(ContentBlock::ToolResult {
                            tool_call_id: call.id.clone(),
                            content: err,
                            is_error: true,
                        });
                    }
                    None => break,
                }
            }
            ToolResolution::Execute { dedup_key } => {
                if !external_tools_enabled {
                    shared.coordinator.lock().await.release_inflight_tool(
                        route,
                        dedup_key.as_deref(),
                        true,
                    );
                    results.push(ContentBlock::ToolResult {
                        tool_call_id: call.id.clone(),
                        content: "External tools are disabled on this route.".to_owned(),
                        is_error: true,
                    });
                    continue;
                }

                let flight_info = if let Some(ref key) = dedup_key {
                    Some(shared.singleflight.register_leader(key, outer_cancel).await)
                } else {
                    None
                };

                let exec_cancel = flight_info
                    .as_ref()
                    .map(|(tok, _)| tok.clone())
                    .unwrap_or_else(|| step_cancel.clone());

                let args_preview = summarize_tool_args(&parsed_args);
                let exec_res = if let Some((ref flight_tok, ref broadcast_tx)) = flight_info {
                    let tool_exec_c = Arc::clone(tool_executor);
                    let tool_name = call.name.clone();
                    let args_clone = parsed_args.clone();
                    let flight_tok_c = flight_tok.clone();
                    let mut handle = tokio::spawn(async move {
                        tool_exec_c
                            .execute(&tool_name, args_clone, flight_tok_c)
                            .await
                    });

                    tokio::select! {
                        _ = step_cancel.cancelled() => {
                            shared
                                .coordinator
                                .lock()
                                .await
                                .release_inflight_tool(route, None, false);
                            if let Some(ref key) = dedup_key {
                                shared.singleflight.release_waiter(key).await;
                            }
                            if flight_tok.is_cancelled() {
                                handle.abort();
                                if let Some(ref key) = dedup_key {
                                    shared
                                        .coordinator
                                        .lock()
                                        .await
                                        .clear_inflight_dedup_slot(key);
                                    shared.singleflight.finish_leader(key).await;
                                }
                            } else {
                                // Another route is still waiting on this flight — let it finish in background without touching the cancelled leader's active_external_tools!
                                let shared_bg = Arc::clone(shared);
                                let key_bg = dedup_key.clone().unwrap();
                                let tx_bg = broadcast_tx.clone();
                                let name_bg = call.name.clone();
                                tokio::spawn(async move {
                                    match handle.await {
                                        Ok(Ok(raw)) => {
                                            let now = shared_bg.now_ms();
                                            let published = shared_bg
                                                .coordinator
                                                .lock()
                                                .await
                                                .complete_background_singleflight_tool(
                                                    route,
                                                    &key_bg,
                                                    &name_bg,
                                                    &args_preview,
                                                    &raw,
                                                    false,
                                                    now,
                                                );
                                            let _ = tx_bg.send(Some(Ok(published)));
                                        }
                                        Ok(Err(e)) => {
                                            let now = shared_bg.now_ms();
                                            let _ = shared_bg
                                                .coordinator
                                                .lock()
                                                .await
                                                .complete_background_singleflight_tool(
                                                    route,
                                                    &key_bg,
                                                    &name_bg,
                                                    &args_preview,
                                                    &e,
                                                    true,
                                                    now,
                                                );
                                            let _ = tx_bg.send(Some(Err(e)));
                                        }
                                        Err(join_err) => {
                                            shared_bg
                                                .coordinator
                                                .lock()
                                                .await
                                                .clear_inflight_dedup_slot(&key_bg);
                                            let _ = tx_bg.send(Some(Err(format!(
                                                "Tool task aborted: {join_err}"
                                            ))));
                                        }
                                    }
                                    shared_bg.singleflight.finish_leader(&key_bg).await;
                                });
                            }
                            break;
                        }
                        join_res = &mut handle => {
                            join_res.unwrap_or_else(|e| Err(format!("Tool task panicked: {e}")))
                        }
                    }
                } else {
                    tool_executor
                        .execute(&call.name, parsed_args, exec_cancel.clone())
                        .await
                };

                if exec_cancel.is_cancelled() || outer_cancel.is_cancelled() {
                    shared.coordinator.lock().await.release_inflight_tool(
                        route,
                        dedup_key.as_deref(),
                        true,
                    );
                    if let Some((_, tx)) = flight_info {
                        let _ = tx.send(Some(Err("Cancelled".to_owned())));
                    }
                    if let Some(ref key) = dedup_key {
                        shared.singleflight.finish_leader(key).await;
                    }
                    break;
                }

                let now = shared.now_ms();
                match exec_res {
                    Ok(raw_out) => {
                        let formatted = shared.coordinator.lock().await.complete_external_tool(
                            route,
                            dedup_key.as_deref(),
                            &call.name,
                            &summarize_tool_args(
                                &serde_json::from_str(&canonical).unwrap_or_default(),
                            ),
                            &raw_out,
                            false,
                            now,
                        );
                        if let Some((_, tx)) = flight_info {
                            let _ = tx.send(Some(Ok(formatted.clone())));
                        }
                        if let Some(ref key) = dedup_key {
                            shared.singleflight.finish_leader(key).await;
                        }
                        let appendix = shared
                            .coordinator
                            .lock()
                            .await
                            .drain_route_inbox_appendix(route);
                        let content = if appendix.is_empty() {
                            formatted
                        } else {
                            format!("{formatted}\n\n{appendix}")
                        };
                        results.push(ContentBlock::ToolResult {
                            tool_call_id: call.id.clone(),
                            content,
                            is_error: false,
                        });
                    }
                    Err(err_msg) => {
                        let _ = shared.coordinator.lock().await.complete_external_tool(
                            route,
                            dedup_key.as_deref(),
                            &call.name,
                            "",
                            &err_msg,
                            true,
                            now,
                        );
                        if let Some((_, tx)) = flight_info {
                            let _ = tx.send(Some(Err(err_msg.clone())));
                        }
                        if let Some(ref key) = dedup_key {
                            shared.singleflight.finish_leader(key).await;
                        }
                        results.push(ContentBlock::ToolResult {
                            tool_call_id: call.id.clone(),
                            content: err_msg,
                            is_error: true,
                        });
                    }
                }
            }
        }
    }

    (results, candidate_accepted)
}

#[allow(clippy::too_many_arguments)]
async fn run_summary_step(
    summary_seq: u32,
    prompt: String,
    timeout_ms: u64,
    sum_cancel: CancellationToken,
    shared: Arc<TurnSharedState>,
    summary_endpoint: crate::config::ResolvedEndpoint,
    upstream: Arc<dyn UpstreamClient>,
    event_tx: mpsc::UnboundedSender<ProStreamEvent>,
    runtime_tx: mpsc::UnboundedSender<RuntimeEvent>,
) {
    let mut summary_text = String::new();
    let sum_model = summary_endpoint.wire_model.clone();
    let gen_fut = upstream.generate_text(
        summary_endpoint,
        prompt,
        PRO_SUMMARY_MAX_TOKENS,
        sum_cancel.clone(),
    );

    if let Ok(Ok((text, usage))) =
        tokio::time::timeout(Duration::from_millis(timeout_ms), gen_fut).await
        && !sum_cancel.is_cancelled()
    {
        shared
            .add_usage(&sum_model, usage, &event_tx, &runtime_tx)
            .await;
        summary_text = text;
    }

    shared.summary_cancels.lock().await.remove(&summary_seq);
    if shared.coordinator.lock().await.is_cancelled() {
        return;
    }

    let (publication, fallback_summary) = {
        let mut coord = shared.coordinator.lock().await;
        (
            coord.complete_summary(summary_seq, &summary_text, shared.now_ms()),
            coord.fallback_summary_markdown(),
        )
    };

    let section = publication.markdown.or_else(|| {
        publication
            .unavailable_interaction_kind
            .map(|_| fallback_summary.to_owned())
    });

    if let Some(sec) = section {
        let mut has_pub = shared.has_published_summary.lock().await;
        let delta = if *has_pub {
            format!("\n\n{sec}")
        } else {
            *has_pub = true;
            sec
        };
        let _ = event_tx.send(ProStreamEvent::SummaryDelta(delta));
    }

    let next_actions = {
        let mut coord = shared.coordinator.lock().await;
        coord.poll_next_actions(shared.now_ms())
    };
    if !next_actions.is_empty() {
        let _ = runtime_tx.send(RuntimeEvent::Actions(next_actions));
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_synthesis_step(
    synthesis_prompt: String,
    syn_cancel: CancellationToken,
    shared: Arc<TurnSharedState>,
    plan: ResolvedTurnPlan,
    outer_system: Option<String>,
    mut messages: Vec<ProMessage>,
    upstream: Arc<dyn UpstreamClient>,
    event_tx: mpsc::UnboundedSender<ProStreamEvent>,
    runtime_tx: mpsc::UnboundedSender<RuntimeEvent>,
) {
    messages.push(ProMessage::user_text(synthesis_prompt));

    let syn_model = plan.synthesis_endpoint.wire_model.clone();
    let (delta_tx, mut delta_rx) = mpsc::unbounded_channel::<UpstreamDelta>();
    let call_params = ModelCallParams {
        endpoint: plan.synthesis_endpoint,
        system: outer_system,
        messages,
        tools: Vec::new(),
        temperature: plan.synthesis_temperature,
        max_tokens: plan.synthesis_max_tokens,
        reasoning_effort: plan.synthesis_reasoning_effort,
        anthropic_thinking_budget: plan.synthesis_thinking_budget,
    };

    let syn_cancel_c = syn_cancel.clone();
    let mut handle = tokio::spawn(async move {
        upstream
            .stream_step(call_params, delta_tx, syn_cancel_c)
            .await
    });

    let mut answer_started = false;
    let res = loop {
        tokio::select! {
            r = &mut handle => {
                while let Ok(d) = delta_rx.try_recv() {
                    if let UpstreamDelta::Text(t) = d {
                        if !t.trim().is_empty() {
                            answer_started = true;
                        }
                        let _ = event_tx.send(ProStreamEvent::AnswerDelta(t));
                    }
                }
                break r;
            }
            Some(d) = delta_rx.recv() => {
                if let UpstreamDelta::Text(t) = d {
                    if !t.trim().is_empty() {
                        answer_started = true;
                    }
                    let _ = event_tx.send(ProStreamEvent::AnswerDelta(t));
                }
            }
        }
    };

    *shared.synthesis_cancel.lock().await = None;
    if syn_cancel.is_cancelled() || shared.coordinator.lock().await.is_cancelled() {
        return;
    }

    match res {
        Ok(Ok(comp)) => {
            shared
                .add_usage(&syn_model, comp.usage, &event_tx, &runtime_tx)
                .await;
            *shared.synthesis_stop_reason.lock().await = comp.stop_reason;
            if !answer_started && comp.final_text.trim().is_empty() {
                *shared.fatal_error.lock().await =
                    Some("Synthesis model returned an empty final response.".to_owned());
                *shared.turn_completed.lock().await = true;
                shared.wake.notify_waiters();
                return;
            }
            let done_action = shared.coordinator.lock().await.complete_synthesis();
            let _ = runtime_tx.send(RuntimeEvent::Actions(vec![done_action]));
        }
        Ok(Err(err)) => {
            *shared.fatal_error.lock().await = Some(err);
            *shared.turn_completed.lock().await = true;
            shared.wake.notify_waiters();
        }
        Err(join_err) => {
            *shared.fatal_error.lock().await = Some(format!("Synthesis join error: {join_err}"));
            *shared.turn_completed.lock().await = true;
            shared.wake.notify_waiters();
        }
    }
}
