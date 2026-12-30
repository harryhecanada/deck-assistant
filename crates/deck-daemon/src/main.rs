mod audio_loop;
mod hardware;
mod hs_services;
mod ipc;
mod plans;
mod smarthome;
mod state;
mod tts_cache;
mod voice_feedback;
mod web;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use clap::Parser;
use deck_core::{AppConfig, HarnessKind};
use deck_harness::{build_harness, OllamaHarness};
use tokio::net::{TcpListener, UnixListener};
use tokio::signal::unix::{signal, SignalKind};
use tracing::{error, info, warn};

use crate::state::AppState;

#[derive(Debug, Parser)]
#[command(name = "deck-assistantd", about = "Deck Assistant background daemon")]
struct Args {
    #[arg(short, long)]
    config: Option<PathBuf>,
    #[arg(long)]
    socket: Option<PathBuf>,
    #[arg(long)]
    bind: Option<String>,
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
    if let Some(bind) = args.bind {
        cfg.web.bind = bind;
    }

    let harness = build_harness(&cfg.harness)?;
    if cfg.harness.effective_kinds().contains(&HarnessKind::Ollama) {
        if let Ok(ollama) = OllamaHarness::from_config(&cfg.harness) {
            tokio::spawn(async move {
                match ollama.warmup().await {
                    Ok(()) => info!("ollama model warmup succeeded"),
                    Err(err) => warn!(error = %err, "ollama model warmup failed"),
                }
            });
        }
    }
    let state = AppState::new(&cfg, harness, true);
    state.refresh_ambient_light().await;
    if cfg.display.enabled {
        Arc::clone(&state.screen_power).spawn_loop();
    }

    let lux_state = Arc::clone(&state);
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(10));
        interval.tick().await;
        loop {
            interval.tick().await;
            lux_state.refresh_ambient_light().await;
        }
    });

    smarthome::sync_home_assistant_states(&state).await;
    audio_loop::spawn_audio_listener(Arc::clone(&state), cfg.clone());

    let timer_state = Arc::clone(&state);
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(1));
        loop {
            interval.tick().await;
            timer_state.tick_timers_once().await;
        }
    });

    let socket_path = cfg.ipc.socket_path.clone();
    if let Some(parent) = socket_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if socket_path.exists() {
        std::fs::remove_file(&socket_path)?;
    }
    let unix_listener = UnixListener::bind(&socket_path)?;

    let tcp_listener = TcpListener::bind(&cfg.web.bind).await?;
    let router = web::build_router(Arc::clone(&state));
    let web_handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(tcp_listener, router).await {
            error!(error = %err, "HTTP/WS server error");
        }
    });

    info!(
        socket = %socket_path.display(),
        web_bind = %cfg.web.bind,
        audio_device = %cfg.audio.device,
        "deck-assistantd listening"
    );

    let mut sigterm = signal(SignalKind::terminate())?;

    loop {
        tokio::select! {
            accept = unix_listener.accept() => {
                match accept {
                    Ok((stream, _)) => {
                        let st = Arc::clone(&state);
                        tokio::spawn(async move {
                            if let Err(err) = ipc::handle_client(stream, st).await {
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

    web_handle.abort();
    let _ = std::fs::remove_file(&socket_path);
    Ok(())
}
