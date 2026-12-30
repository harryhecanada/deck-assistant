use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use deck_core::{
    decode_ndjson_line, encode_ndjson_line, AppConfig, AssistantState, IpcRequest, IpcResponse,
    StateEvent,
};
use deck_harness::{build_harness, AgentHarness, HarnessEvent};
use deck_session::{detect_current_session, execute_switch_plan, plan_switch, SessionMode};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::process::Command;
use tokio::signal::unix::{signal, SignalKind};
use tokio::sync::Mutex;
use tracing::{error, info, warn};

#[derive(Debug, Parser)]
#[command(name = "deck-assistantd", about = "Deck Assistant background daemon")]
struct Args {
    #[arg(short, long)]
    config: Option<PathBuf>,
    #[arg(long)]
    socket: Option<PathBuf>,
}

struct DaemonState {
    assistant_state: AssistantState,
    started_at: Instant,
    harness: Box<dyn AgentHarness>,
    duck_media_cmd: Option<String>,
    unduck_media_cmd: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "deck_daemon=info,deck_session=info".into()),
        )
        .init();

    let args = Args::parse();
    let mut cfg = match &args.config {
        Some(path) => AppConfig::load_from_path(path)?,
        None => AppConfig::default(),
    };
    if let Some(sock) = args.socket {
        cfg.ipc.socket_path = sock;
    }

    let harness = build_harness(&cfg.harness)?;
    let state = Arc::new(Mutex::new(DaemonState {
        assistant_state: AssistantState::Idle,
        started_at: Instant::now(),
        harness,
        duck_media_cmd: cfg.audio.duck_media_cmd.clone(),
        unduck_media_cmd: cfg.audio.unduck_media_cmd.clone(),
    }));

    let socket_path = cfg.ipc.socket_path.clone();
    if let Some(parent) = socket_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if socket_path.exists() {
        std::fs::remove_file(&socket_path)?;
    }

    let listener = UnixListener::bind(&socket_path)?;
    info!(
        socket = %socket_path.display(),
        audio_device = %cfg.audio.device,
        "deck-assistantd listening"
    );

    let mut sigterm = signal(SignalKind::terminate())?;

    loop {
        tokio::select! {
            accept = listener.accept() => {
                match accept {
                    Ok((stream, _)) => {
                        let st = Arc::clone(&state);
                        tokio::spawn(async move {
                            if let Err(err) = handle_client(stream, st).await {
                                warn!(error = %err, "IPC client error");
                            }
                        });
                    }
                    Err(err) => {
                        error!(error = %err, "IPC accept error");
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                info!("received SIGINT, shutting down");
                break;
            }
            _ = sigterm.recv() => {
                info!("received SIGTERM, shutting down");
                break;
            }
        }
    }

    let _ = std::fs::remove_file(&socket_path);
    Ok(())
}

async fn run_media_hook(cmd: Option<&str>) {
    let Some(raw) = cmd else { return };
    if raw.trim().is_empty() {
        return;
    }
    if let Err(err) = Command::new("sh").arg("-c").arg(raw).status().await {
        warn!(cmd = raw, error = %err, "media ducking hook failed");
    }
}

async fn handle_client(stream: UnixStream, state: Arc<Mutex<DaemonState>>) -> Result<()> {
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

async fn process_request(req: IpcRequest, state: &Arc<Mutex<DaemonState>>) -> IpcResponse {
    match req {
        IpcRequest::Status => {
            let guard = state.lock().await;
            let session = detect_current_session()
                .map(|m| m.as_str().to_string())
                .unwrap_or_else(|| "unknown".into());
            IpcResponse::Status {
                state: guard.assistant_state,
                session,
                uptime_secs: guard.started_at.elapsed().as_secs(),
            }
        }
        IpcRequest::GetState => {
            let guard = state.lock().await;
            IpcResponse::State {
                state: guard.assistant_state,
            }
        }
        IpcRequest::TriggerWake => {
            let (resp, duck_cmd) = {
                let mut guard = state.lock().await;
                match guard.assistant_state.transition(&StateEvent::WakeDetected) {
                    Ok(next) => {
                        guard.assistant_state = next;
                        (
                            IpcResponse::Ack {
                                message: format!("transitioned to {next:?}"),
                            },
                            guard.duck_media_cmd.clone(),
                        )
                    }
                    Err(err) => (
                        IpcResponse::Error {
                            message: err.to_string(),
                        },
                        None,
                    ),
                }
            };
            run_media_hook(duck_cmd.as_deref()).await;
            resp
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
            let (rx_result, duck_cmd, unduck_cmd) = {
                let mut guard = state.lock().await;
                if guard.assistant_state == AssistantState::Idle {
                    if let Ok(s) = guard.assistant_state.transition(&StateEvent::WakeDetected) {
                        guard.assistant_state = s;
                    }
                }
                if guard.assistant_state == AssistantState::Listening {
                    if let Ok(s) = guard.assistant_state.transition(&StateEvent::SpeechEnded) {
                        guard.assistant_state = s;
                    }
                }
                let duck = guard.duck_media_cmd.clone();
                let unduck = guard.unduck_media_cmd.clone();
                (guard.harness.send_turn(&prompt).await, duck, unduck)
            };

            run_media_hook(duck_cmd.as_deref()).await;

            let resp = match rx_result {
                Ok(mut rx) => {
                    let mut chunks = Vec::new();
                    let mut err_msg = None;
                    while let Some(ev) = rx.recv().await {
                        match ev {
                            HarnessEvent::Delta(text) => chunks.push(text),
                            HarnessEvent::ToolCall { name, args } => {
                                chunks.push(format!("[tool:{name} {args}]"));
                            }
                            HarnessEvent::Done => break,
                            HarnessEvent::Error(msg) => {
                                err_msg = Some(msg);
                                break;
                            }
                        }
                    }
                    let mut guard = state.lock().await;
                    if let Some(msg) = err_msg {
                        guard.assistant_state = AssistantState::Error;
                        IpcResponse::Error { message: msg }
                    } else {
                        guard.assistant_state = AssistantState::Idle;
                        IpcResponse::PromptResult { chunks }
                    }
                }
                Err(err) => {
                    let mut guard = state.lock().await;
                    guard.assistant_state = AssistantState::Error;
                    IpcResponse::Error {
                        message: err.to_string(),
                    }
                }
            };

            run_media_hook(unduck_cmd.as_deref()).await;
            resp
        }
    }
}
