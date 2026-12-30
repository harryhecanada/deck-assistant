use std::str::FromStr;
use std::sync::Arc;

use anyhow::Result;
use deck_audio_in::ChimeKind;
use deck_core::{
    decode_ndjson_line, encode_ndjson_line, AssistantState, IpcRequest, IpcResponse, StateEvent,
};
use deck_harness::HarnessEvent;
use deck_session::{detect_current_session, execute_switch_plan, plan_switch, SessionMode};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

use crate::state::AppState;

pub async fn handle_client(stream: UnixStream, state: Arc<AppState>) -> Result<()> {
    let (reader, mut writer) = stream.into_split();
    let mut lines = BufReader::new(reader).lines();

    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let resp = match decode_ndjson_line::<IpcRequest>(&line) {
            Ok(req) => process_request(req, &state).await,
            Err(err) => IpcResponse::Error {
                message: format!("invalid request: {err}"),
            },
        };
        let encoded = encode_ndjson_line(&resp)?;
        writer.write_all(encoded.as_bytes()).await?;
        writer.flush().await?;
    }
    Ok(())
}

async fn process_request(req: IpcRequest, state: &Arc<AppState>) -> IpcResponse {
    match req {
        IpcRequest::Status => {
            let hub = state.hub.read().await;
            let session = detect_current_session()
                .map(|m| m.as_str().to_string())
                .unwrap_or_else(|| "unknown".into());
            IpcResponse::Status {
                state: hub.assistant_state,
                session,
                uptime_secs: state.started_at.elapsed().as_secs(),
            }
        }
        IpcRequest::GetState => {
            let hub = state.hub.read().await;
            IpcResponse::State {
                state: hub.assistant_state,
            }
        }
        IpcRequest::TriggerWake => {
            let resp = {
                let mut hub = state.hub.write().await;
                match hub.assistant_state.transition(&StateEvent::WakeDetected) {
                    Ok(next) => {
                        hub.assistant_state = next;
                        Ok(next)
                    }
                    Err(err) => Err(err.to_string()),
                }
            };
            match resp {
                Ok(next) => {
                    state.play_chime(ChimeKind::Wake);
                    state.duck_media().await;
                    state.broadcast_snapshot().await;
                    IpcResponse::Ack {
                        message: format!("transitioned to {next:?}"),
                    }
                }
                Err(message) => IpcResponse::Error { message },
            }
        }
        IpcRequest::SwitchMode { mode, dry_run } => match SessionMode::from_str(&mode) {
            Ok(target) => {
                let current = detect_current_session();
                let plan = plan_switch(current, target);
                match execute_switch_plan(&plan, dry_run) {
                    Ok(()) => {
                        let cmds: Vec<String> =
                            plan.steps.iter().map(|s| s.to_shell_string()).collect();
                        IpcResponse::Ack {
                            message: if dry_run {
                                format!("dry-run plan: {}", cmds.join(" && "))
                            } else {
                                format!("switched to {target}")
                            },
                        }
                    }
                    Err(err) => IpcResponse::Error {
                        message: err.to_string(),
                    },
                }
            }
            Err(err) => IpcResponse::Error {
                message: err.to_string(),
            },
        },
        IpcRequest::SendPrompt { prompt } => {
            state.push_turn("user", prompt.clone(), "ipc").await;

            {
                let mut hub = state.hub.write().await;
                if hub.assistant_state == AssistantState::Idle {
                    if let Ok(s) = hub.assistant_state.transition(&StateEvent::WakeDetected) {
                        hub.assistant_state = s;
                    }
                }
                if hub.assistant_state == AssistantState::Listening {
                    if let Ok(s) = hub.assistant_state.transition(&StateEvent::SpeechEnded) {
                        hub.assistant_state = s;
                    }
                }
            }
            state.duck_media().await;
            state.broadcast_snapshot().await;

            let resp = match state.harness.send_turn(&prompt).await {
                Ok(mut rx) => {
                    let mut chunks = Vec::new();
                    let mut err_msg = None;
                    while let Some(ev) = rx.recv().await {
                        match ev {
                            HarnessEvent::Delta(text) => chunks.push(text),
                            HarnessEvent::SegmentBoundary => {}
                            HarnessEvent::ToolCall { name, args } => {
                                chunks.push(format!("[tool:{name} {args}]"));
                            }
                            HarnessEvent::ApprovalRequest(req) => {
                                tracing::debug!(
                                    request_id = %req.request_id,
                                    command = %req.command,
                                    "ignoring approval request on ipc turn"
                                );
                            }
                            HarnessEvent::ApprovalCancelled { request_id } => {
                                tracing::debug!(
                                    request_id = %request_id,
                                    "ignoring approval cancelled on ipc turn"
                                );
                            }
                            HarnessEvent::Done => break,
                            HarnessEvent::Error(msg) => {
                                err_msg = Some(msg);
                                break;
                            }
                        }
                    }
                    let mut hub = state.hub.write().await;
                    if let Some(msg) = err_msg {
                        hub.assistant_state = AssistantState::Error;
                        IpcResponse::Error { message: msg }
                    } else {
                        hub.assistant_state = AssistantState::Idle;
                        drop(hub);
                        state
                            .push_turn("assistant", chunks.join("\n"), "harness")
                            .await;
                        state.play_chime(ChimeKind::Done);
                        IpcResponse::PromptResult { chunks }
                    }
                }
                Err(err) => {
                    let mut hub = state.hub.write().await;
                    hub.assistant_state = AssistantState::Error;
                    IpcResponse::Error {
                        message: err.to_string(),
                    }
                }
            };

            state.unduck_media().await;
            state.broadcast_snapshot().await;
            resp
        }
    }
}
