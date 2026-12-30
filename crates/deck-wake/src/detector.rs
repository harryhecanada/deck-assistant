use thiserror::Error;

use crate::vad::EnergyVad;

#[derive(Debug, Error)]
pub enum WakeError {
    #[error("model error: {0}")]
    Model(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct WakeDetection {
    pub score: f32,
    pub keyword: String,
}

pub trait WakeDetector: Send {
    fn process_frame(&mut self, mono_16k: &[f32]) -> Option<WakeDetection>;
}

pub struct StubEnergyWakeDetector {
    keyword: String,
    vad: EnergyVad,
    required_frames: usize,
    active_frames: usize,
    cooldown_frames: usize,
    cooldown_remaining: usize,
}

impl StubEnergyWakeDetector {
    pub fn new(keyword: impl Into<String>, threshold_db: f32, required_frames: usize) -> Self {
        Self {
            keyword: keyword.into(),
            vad: EnergyVad::new(threshold_db, 3),
            required_frames: required_frames.max(1),
            active_frames: 0,
            cooldown_frames: 50,
            cooldown_remaining: 0,
        }
    }
}

impl WakeDetector for StubEnergyWakeDetector {
    fn process_frame(&mut self, mono_16k: &[f32]) -> Option<WakeDetection> {
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            return None;
        }
        let decision = self.vad.process_frame(mono_16k);
        if decision.is_speech {
            self.active_frames += 1;
            if self.active_frames >= self.required_frames {
                self.active_frames = 0;
                self.cooldown_remaining = self.cooldown_frames;
                return Some(WakeDetection {
                    score: 1.0,
                    keyword: self.keyword.clone(),
                });
            }
        } else {
            self.active_frames = 0;
        }
        None
    }
}

#[cfg(feature = "onnx")]
pub struct OnnxWakeDetector {
    keyword: String,
    threshold: f32,
    window_frames: usize,
    extractor: crate::features::MonoFeatures,
    frame_ring: std::collections::VecDeque<crate::features::MonoFeatureFrame>,
    session: ort::session::Session,
}

#[cfg(feature = "onnx")]
impl OnnxWakeDetector {
    pub fn load(
        model_path: &std::path::Path,
        keyword: impl Into<String>,
        threshold: f32,
        window_frames: usize,
    ) -> Result<Self, WakeError> {
        let session = ort::session::Session::builder()
            .map_err(|e| WakeError::Model(e.to_string()))?
            .commit_from_file(model_path)
            .map_err(|e| WakeError::Model(e.to_string()))?;

        Ok(Self {
            keyword: keyword.into(),
            threshold,
            window_frames,
            extractor: crate::features::MonoFeatures::new(),
            frame_ring: std::collections::VecDeque::with_capacity(window_frames),
            session,
        })
    }
}

#[cfg(feature = "onnx")]
impl WakeDetector for OnnxWakeDetector {
    fn process_frame(&mut self, mono_16k: &[f32]) -> Option<WakeDetection> {
        use crate::features::N_MELS;

        let frames = self.extractor.extract_frames(mono_16k);
        for frame in frames {
            if self.frame_ring.len() == self.window_frames {
                self.frame_ring.pop_front();
            }
            self.frame_ring.push_back(frame);
        }
        if self.frame_ring.len() < self.window_frames {
            return None;
        }

        // Shape: [1, 1, N_MELS, window_frames]
        let t = self.window_frames;
        let mut flat = vec![0.0f32; N_MELS * t];
        for (ti, frame) in self.frame_ring.iter().enumerate() {
            for m in 0..N_MELS {
                flat[m * t + ti] = frame.mel[m];
            }
        }

        let input = ort::value::Tensor::from_array(([1usize, 1, N_MELS, t], flat)).ok()?;
        let outputs = self.session.run(ort::inputs![input]).ok()?;
        let (_shape, logits) = outputs[0].try_extract_tensor::<f32>().ok()?;
        let score = if logits.len() >= 2 {
            let max_l = logits[0].max(logits[1]);
            let e0 = (logits[0] - max_l).exp();
            let e1 = (logits[1] - max_l).exp();
            e1 / (e0 + e1)
        } else {
            1.0 / (1.0 + (-logits[0]).exp())
        };

        if score >= self.threshold {
            Some(WakeDetection {
                score,
                keyword: self.keyword.clone(),
            })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stub_detector_fires_after_consecutive_loud_frames() {
        let mut det = StubEnergyWakeDetector::new("hey deck", -25.0, 3);
        let loud = vec![0.3f32; 160];

        assert!(det.process_frame(&loud).is_none());
        assert!(det.process_frame(&loud).is_none());
        let hit = det.process_frame(&loud).unwrap();
        assert_eq!(hit.keyword, "hey deck");
        assert!(hit.score >= 0.99);
        assert!(det.process_frame(&loud).is_none());
    }
}
