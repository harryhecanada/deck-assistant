use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use deck_audio_in::{
    AlsaDeviceSpec, AudioBackend, ChimeKind, MonoFrameSource, SubprocessMonoCapture,
};
use deck_core::{AppConfig, AssistantState, StateEvent};
use deck_wake::{EnergyVad, KwsWatchdog, StreamHealth, StubEnergyWakeDetector, WakeDetector};
use tracing::{info, warn};

use crate::state::AppState;

pub fn spawn_audio_listener(state: Arc<AppState>, cfg: AppConfig) {
    let handle = tokio::runtime::Handle::current();
    std::thread::spawn(move || {
        let backend = AudioBackend::from_str(&cfg.audio.backend).unwrap_or(AudioBackend::Auto);
        let spec = AlsaDeviceSpec {
            device: cfg.audio.device.clone(),
            sample_rate: cfg.audio.sample_rate,
            channels: cfg.audio.channels,
            frame_samples: 160,
        };

        let mut capture = match SubprocessMonoCapture::spawn(&spec, backend) {
            Ok(cap) => {
                info!(
                    backend = cap.backend_program(),
                    device = %spec.device,
                    "audio capture started"
                );
                cap
            }
            Err(err) => {
                warn!(error = %err, "audio capture unavailable; running without live mic");
                handle.block_on(async {
                    let mut hub = state.hub.write().await;
                    hub.watchdog_health = "unavailable".into();
                });
                return;
            }
        };

        let mut vad = EnergyVad::new(cfg.wake.vad_energy_db, cfg.wake.vad_hangover_frames);
        let mut detector =
            StubEnergyWakeDetector::new(&cfg.wake.keyword, cfg.wake.vad_energy_db + 10.0, 12);
        let mut watchdog = KwsWatchdog::new(
            Duration::from_secs(cfg.wake.watchdog_stall_secs),
            cfg.wake.watchdog_silent_frames,
        );

        let mut frame = vec![0.0f32; spec.frame_samples];
        let mut frame_counter = 0u64;

        loop {
            match capture.next_frame(&mut frame) {
                Ok(0) => {
                    warn!("audio capture stream ended (EOF)");
                    handle.block_on(async {
                        let mut hub = state.hub.write().await;
                        hub.watchdog_health = "stalled".into();
                        hub.audio_rms_db = -60.0;
                        hub.audio_level = 0.0;
                    });
                    break;
                }
                Ok(n) => {
                    let slice = &frame[..n];
                    let now = Instant::now();
                    let health = watchdog.observe_frame(slice, now);
                    let _vad_decision = vad.process_frame(slice);

                    let energy: f32 = slice.iter().map(|s| s * s).sum();
                    let rms = (energy / n.max(1) as f32).sqrt().max(1e-7);
                    let rms_db = 20.0 * rms.log10();
                    let level = ((rms_db + 75.0) / 45.0).clamp(0.0, 1.0);

                    let health_str = match health {
                        StreamHealth::Healthy => "healthy",
                        StreamHealth::SilentStream => "silent",
                        StreamHealth::StalledStream => "stalled",
                    };

                    frame_counter += 1;
                    let is_muted = if frame_counter % 5 == 0 {
                        handle.block_on(async {
                            let mut hub = state.hub.write().await;
                            hub.audio_rms_db = rms_db;
                            hub.audio_level = if hub.device.mic_muted { 0.0 } else { level };
                            hub.watchdog_health = health_str.into();
                            hub.device.mic_muted
                        })
                    } else {
                        false
                    };

                    if !is_muted {
                        if let Some(hit) = detector.process_frame(slice) {
                            handle.block_on(async {
                                let triggered = {
                                    let mut hub = state.hub.write().await;
                                    if hub.device.mic_muted {
                                        false
                                    } else if hub.assistant_state == AssistantState::Idle {
                                        if let Ok(next) = hub
                                            .assistant_state
                                            .transition(&StateEvent::WakeDetected)
                                        {
                                            hub.assistant_state = next;
                                            true
                                        } else {
                                            false
                                        }
                                    } else {
                                        false
                                    }
                                };
                                if triggered {
                                    info!(keyword = %hit.keyword, score = hit.score, "wake detected");
                                    state.play_chime(ChimeKind::Wake);
                                    state.duck_media().await;
                                    state.broadcast_snapshot().await;
                                }
                            });
                        }
                    }
                }
                Err(err) => {
                    warn!(error = %err, "audio frame read error");
                    handle.block_on(async {
                        let mut hub = state.hub.write().await;
                        hub.watchdog_health = "stalled".into();
                    });
                    break;
                }
            }
        }
    });
}
