use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamHealth {
    Healthy,
    SilentStream,
    StalledStream,
}

/// Monitors KWS audio stream liveness to catch dead/muted ALSA or PipeWire captures
/// (e.g. after suspend/resume or PipeWire graph restarts).
#[derive(Debug, Clone)]
pub struct KwsWatchdog {
    stall_timeout: Duration,
    max_silent_frames: usize,
    silence_eps: f32,
    silent_frames: usize,
    last_frame_at: Instant,
}

impl KwsWatchdog {
    pub fn new(stall_timeout: Duration, max_silent_frames: usize) -> Self {
        Self::with_start(stall_timeout, max_silent_frames, Instant::now())
    }

    pub fn with_start(stall_timeout: Duration, max_silent_frames: usize, now: Instant) -> Self {
        Self {
            stall_timeout,
            max_silent_frames: max_silent_frames.max(1),
            silence_eps: 1e-6,
            silent_frames: 0,
            last_frame_at: now,
        }
    }

    pub fn observe_frame(&mut self, samples: &[f32], now: Instant) -> StreamHealth {
        self.last_frame_at = now;
        let peak = samples
            .iter()
            .fold(0.0f32, |acc, &s| acc.max(s.abs()));

        if samples.is_empty() || peak <= self.silence_eps {
            self.silent_frames += 1;
            if self.silent_frames >= self.max_silent_frames {
                return StreamHealth::SilentStream;
            }
        } else {
            self.silent_frames = 0;
        }
        StreamHealth::Healthy
    }

    pub fn check_stall(&self, now: Instant) -> StreamHealth {
        if now.saturating_duration_since(self.last_frame_at) >= self.stall_timeout {
            StreamHealth::StalledStream
        } else if self.silent_frames >= self.max_silent_frames {
            StreamHealth::SilentStream
        } else {
            StreamHealth::Healthy
        }
    }

    pub fn reset(&mut self, now: Instant) {
        self.silent_frames = 0;
        self.last_frame_at = now;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watchdog_detects_silent_and_stalled_streams() {
        let t0 = Instant::now();
        let mut wd = KwsWatchdog::with_start(Duration::from_secs(5), 3, t0);
        let zeros = vec![0.0f32; 160];
        let live = vec![0.02f32; 160];

        assert_eq!(wd.observe_frame(&zeros, t0), StreamHealth::Healthy);
        assert_eq!(wd.observe_frame(&zeros, t0), StreamHealth::Healthy);
        assert_eq!(wd.observe_frame(&zeros, t0), StreamHealth::SilentStream);

        assert_eq!(wd.observe_frame(&live, t0), StreamHealth::Healthy);
        assert_eq!(
            wd.check_stall(t0 + Duration::from_secs(6)),
            StreamHealth::StalledStream
        );
    }
}
