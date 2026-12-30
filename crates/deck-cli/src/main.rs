use std::path::PathBuf;
use std::str::FromStr;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use deck_audio_in::{record_mono_samples, AlsaDeviceSpec, MonoCaptureStats};
use deck_core::{decode_ndjson_line, encode_ndjson_line, AppConfig, IpcRequest, IpcResponse};
use deck_harness::{build_harness, HarnessEvent};
use deck_session::{
    detect_current_session, detect_display_manager, execute_switch_plan, plan_switch, SessionMode,
};
use deck_wake::KwsWatchdog;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

#[derive(Debug, Parser)]
#[command(name = "deck-assistant", about = "Steam Deck Home Assistant Mode CLI")]
struct Cli {
    #[arg(short, long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Switch Steam Deck session mode (assistant | gamescope | plasma)
    Switch {
        mode: String,
        #[arg(long)]
        dry_run: bool,
    },
    /// Query daemon status over Unix domain socket
    Status {
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Verify generic Linux ALSA/PipeWire mono input and KWS stream health
    AudioCheck {
        #[arg(long)]
        device: Option<String>,
        #[arg(long, default_value_t = 2)]
        duration_secs: u64,
    },
    /// Send a test prompt directly through the configured agent harness
    TestHarness {
        #[arg(long)]
        prompt: String,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = match &cli.config {
        Some(path) => AppConfig::load_from_path(path)?,
        None => AppConfig::default(),
    };

    match cli.command {
        Commands::Switch { mode, dry_run } => {
            let target = SessionMode::from_str(&mode)?;
            let current = detect_current_session();
            let dm = detect_display_manager();
            let plan = plan_switch(current, target);

            println!(
                "Display manager: {:?} | Current session: {:?} -> Target: {}",
                dm, current, target
            );
            if plan.steps.is_empty() {
                println!("Already in target session mode.");
                return Ok(());
            }
            for (idx, step) in plan.steps.iter().enumerate() {
                println!("  {}. {}", idx + 1, step.to_shell_string());
            }
            execute_switch_plan(&plan, dry_run)?;
            if dry_run {
                println!("Dry-run complete (no commands executed).");
            }
        }
        Commands::Status { socket } => {
            let sock_path = socket.unwrap_or(cfg.ipc.socket_path);
            let stream = UnixStream::connect(&sock_path)
                .await
                .with_context(|| format!("failed to connect to {}", sock_path.display()))?;
            let (reader, mut writer) = stream.into_split();
            let line = encode_ndjson_line(&IpcRequest::Status)?;
            writer.write_all(line.as_bytes()).await?;
            writer.flush().await?;

            let mut buf = String::new();
            let mut br = BufReader::new(reader);
            br.read_line(&mut buf).await?;
            let resp: IpcResponse = decode_ndjson_line(&buf)?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }
        Commands::AudioCheck {
            device,
            duration_secs,
        } => {
            let spec = AlsaDeviceSpec {
                device: device.unwrap_or_else(|| cfg.audio.device.clone()),
                sample_rate: cfg.audio.sample_rate,
                channels: cfg.audio.channels,
                frame_samples: 160,
            };
            let duration = Duration::from_secs(duration_secs.max(1));
            match record_mono_samples(&spec, duration) {
                Ok((sr, samples)) => {
                    let stats = MonoCaptureStats::from_samples(sr, &samples);
                    let mut wd = KwsWatchdog::new(
                        Duration::from_secs(cfg.wake.watchdog_stall_secs),
                        cfg.wake.watchdog_silent_frames,
                    );
                    let now = Instant::now();
                    let mut health = deck_wake::StreamHealth::Healthy;
                    for chunk in samples.chunks(spec.frame_samples) {
                        health = wd.observe_frame(chunk, now);
                    }
                    println!(
                        "Device `{}` | Captured {} samples @ {} Hz | RMS: {:.1} dBFS | Watchdog: {:?}",
                        spec.device, stats.samples_captured, stats.sample_rate, stats.rms_db, health
                    );
                }
                Err(err) => {
                    println!("Live audio input unavailable for `{}`: {err}", spec.device);
                    println!(
                        "Hint: rebuild on target hardware with `--features deck-cli/live-audio`."
                    );
                }
            }
        }
        Commands::TestHarness { prompt } => {
            let harness = build_harness(&cfg.harness)?;
            let mut rx = harness.send_turn(&prompt).await?;
            while let Some(ev) = rx.recv().await {
                match ev {
                    HarnessEvent::Delta(text) => println!("{text}"),
                    HarnessEvent::SegmentBoundary => {}
                    HarnessEvent::ToolCall { name, args } => {
                        println!("[tool:{name}] {args}");
                    }
                    HarnessEvent::ApprovalRequest(req) => {
                        println!("[approval:{}] {}", req.request_id, req.command);
                    }
                    HarnessEvent::ApprovalCancelled { request_id } => {
                        println!("[approval_cancelled:{request_id}]");
                    }
                    HarnessEvent::Done => break,
                    HarnessEvent::Error(msg) => {
                        anyhow::bail!("harness error: {msg}");
                    }
                }
            }
        }
    }

    Ok(())
}
