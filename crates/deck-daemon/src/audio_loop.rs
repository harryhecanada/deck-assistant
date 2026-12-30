use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use deck_audio_in::{
    AlsaDeviceSpec, AudioBackend, ChimeKind, MonoFrameSource, SubprocessMonoCapture,
};
use deck_core::{AppConfig, AssistantState, StateEvent, WakeMode};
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
        let mut detector = (cfg.wake.mode == WakeMode::Builtin).then(|| {
            StubEnergyWakeDetector::new(&cfg.wake.keyword, cfg.wake.vad_energy_db + 10.0, 12)
        });
        info!(mode = ?cfg.wake.mode, "wake detector configured");
        let mut watchdog = KwsWatchdog::new(
            Duration::from_secs(cfg.wake.watchdog_stall_secs),
            cfg.wake.watchdog_silent_frames,
        );

        let mut frame = vec![0.0f32; spec.frame_samples];
        let mut meter = AutoScaleMeter::new();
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
                    let level = meter.update(rms_db);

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
                        if let Some(hit) = detector.as_mut().and_then(|d| d.process_frame(slice)) {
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

struct AutoScaleMeter {
    initialized: bool,
    noise_floor_db: f32,
    peak_db: f32,
    smoothed_level: f32,
}

impl AutoScaleMeter {
    fn new() -> Self {
        Self {
            initialized: false,
            noise_floor_db: -65.0,
            peak_db: -40.0,
            smoothed_level: 0.05,
        }
    }

    fn update(&mut self, rms_db: f32) -> f32 {
        // Ignore pure digital-zero frames (e.g. PipeWire buffer gaps) so they do not pull the floor down.
        if rms_db <= -100.0 {
            self.smoothed_level *= 0.85;
            return self.smoothed_level;
        }
        let clamped = rms_db.clamp(-95.0, 0.0);
        if !self.initialized {
            self.initialized = true;
            self.noise_floor_db = clamped;
            self.peak_db = clamped + 18.0;
            self.smoothed_level = 0.08;
            return self.smoothed_level;
        }
        let floor_alpha = if clamped < self.noise_floor_db { 0.04 } else { 0.0015 };
        self.noise_floor_db += floor_alpha * (clamped - self.noise_floor_db);

        let peak_alpha = if clamped > self.peak_db { 0.25 } else { 0.002 };
        self.peak_db += peak_alpha * (clamped - self.peak_db);

        let ceil_db = self.peak_db.max(self.noise_floor_db + 18.0);
        let raw = ((clamped - self.noise_floor_db) / (ceil_db - self.noise_floor_db)).clamp(0.0, 1.0);
        let smooth_alpha = if raw > self.smoothed_level { 0.5 } else { 0.2 };
        self.smoothed_level += smooth_alpha * (raw - self.smoothed_level);
        self.smoothed_level
    }
}

#[cfg(test)]
mod tests {
    use super::AutoScaleMeter;

    #[test]
    fn auto_scale_meter_adapts_to_quiet_and_hot_mics() {
        let mut quiet = AutoScaleMeter::new();
        for _ in 0..200 {
            let _ = quiet.update(-65.0);
        }
        let _ = quiet.update(-140.0);
        let idle = quiet.update(-65.0);
        for _ in 0..5 {
            let _ = quiet.update(-45.0);
        }
        let speech = quiet.update(-45.0);
        assert!(idle < 0.15, "quiet idle should be low, got {idle}");
        assert!(speech > 0.75, "quiet mic speech should fill bar, got {speech}");

        let mut hot = AutoScaleMeter::new();
        for _ in 0..200 {
            let _ = hot.update(-32.0);
        }
        let hot_idle = hot.update(-32.0);
        for _ in 0..5 {
            let _ = hot.update(-12.0);
        }
        let hot_speech = hot.update(-12.0);
        assert!(hot_idle < 0.15, "hot mic idle should be low, got {hot_idle}");
        assert!(hot_speech > 0.75, "hot mic speech should fill bar, got {hot_speech}");
    }
}
