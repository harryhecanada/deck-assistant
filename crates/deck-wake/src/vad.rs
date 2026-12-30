#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadTransition {
    SpeechStart,
    SpeechEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VadDecision {
    pub is_speech: bool,
    pub transition: Option<VadTransition>,
}

#[derive(Debug, Clone)]
pub struct EnergyVad {
    threshold_db: f32,
    hangover_frames: usize,
    in_speech: bool,
    silent_streak: usize,
}

impl EnergyVad {
    pub fn new(threshold_db: f32, hangover_frames: usize) -> Self {
        Self {
            threshold_db,
            hangover_frames,
            in_speech: false,
            silent_streak: 0,
        }
    }

    pub fn process_frame(&mut self, mono_frame: &[f32]) -> VadDecision {
        let rms = frame_rms(mono_frame);
        let db = 20.0 * rms.max(1e-7).log10();
        let active = db >= self.threshold_db;

        let mut transition = None;
        if active {
            self.silent_streak = 0;
            if !self.in_speech {
                self.in_speech = true;
                transition = Some(VadTransition::SpeechStart);
            }
        } else if self.in_speech {
            self.silent_streak += 1;
            if self.silent_streak > self.hangover_frames {
                self.in_speech = false;
                self.silent_streak = 0;
                transition = Some(VadTransition::SpeechEnd);
            }
        }

        VadDecision {
            is_speech: self.in_speech,
            transition,
        }
    }

    pub fn reset(&mut self) {
        self.in_speech = false;
        self.silent_streak = 0;
    }
}

fn frame_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let energy: f32 = samples.iter().map(|&s| s * s).sum();
    (energy / samples.len() as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vad_tracks_start_hangover_and_end() {
        let mut vad = EnergyVad::new(-30.0, 2);
        let loud = vec![0.2f32; 160];
        let quiet = vec![0.0001f32; 160];

        assert_eq!(
            vad.process_frame(&quiet),
            VadDecision {
                is_speech: false,
                transition: None
            }
        );
        assert_eq!(
            vad.process_frame(&loud),
            VadDecision {
                is_speech: true,
                transition: Some(VadTransition::SpeechStart)
            }
        );
        assert!(vad.process_frame(&quiet).is_speech);
        assert!(vad.process_frame(&quiet).is_speech);
        assert_eq!(
            vad.process_frame(&quiet),
            VadDecision {
                is_speech: false,
                transition: Some(VadTransition::SpeechEnd)
            }
        );
    }
}
