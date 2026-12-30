use std::f32::consts::PI;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 512;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 40;
pub const F_MIN: f32 = 80.0;
pub const F_MAX: f32 = 7600.0;

const N_BINS: usize = N_FFT / 2 + 1;
const EPS: f32 = 1e-6;

#[derive(Debug, Clone)]
pub struct MonoFeatureFrame {
    pub mel: [f32; N_MELS],
}

pub struct MonoFeatures {
    fft: Arc<dyn Fft<f32>>,
    window: [f32; N_FFT],
    mel_filters: Vec<[f32; N_BINS]>,
    buf: Vec<Complex<f32>>,
}

impl MonoFeatures {
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(N_FFT);

        let mut window = [0.0f32; N_FFT];
        for (i, w) in window.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * i as f32 / N_FFT as f32).cos());
        }

        let mel_filters = build_mel_filterbank(SAMPLE_RATE, N_FFT, N_MELS, F_MIN, F_MAX);

        Self {
            fft,
            window,
            mel_filters,
            buf: vec![Complex::new(0.0, 0.0); N_FFT],
        }
    }

    pub fn extract_frames(&mut self, mono_16k: &[f32]) -> Vec<MonoFeatureFrame> {
        if mono_16k.len() < N_FFT {
            return Vec::new();
        }
        let num_frames = (mono_16k.len() - N_FFT) / HOP_LENGTH + 1;
        let mut out = Vec::with_capacity(num_frames);

        for f in 0..num_frames {
            let start = f * HOP_LENGTH;
            for i in 0..N_FFT {
                self.buf[i] = Complex::new(mono_16k[start + i] * self.window[i], 0.0);
            }
            self.fft.process(&mut self.buf);

            let mut mel = [0.0f32; N_MELS];
            for (m, filter) in self.mel_filters.iter().enumerate() {
                let mut power = 0.0f32;
                for k in 0..N_BINS {
                    let w = filter[k];
                    if w != 0.0 {
                        power += w * self.buf[k].norm_sqr();
                    }
                }
                mel[m] = (power + EPS).ln();
            }
            out.push(MonoFeatureFrame { mel });
        }
        out
    }
}

impl Default for MonoFeatures {
    fn default() -> Self {
        Self::new()
    }
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0f32.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filterbank(
    sample_rate: usize,
    n_fft: usize,
    n_mels: usize,
    f_min: f32,
    f_max: f32,
) -> Vec<[f32; N_BINS]> {
    let mel_min = hz_to_mel(f_min);
    let mel_max = hz_to_mel(f_max);
    let mut mel_points = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let frac = i as f32 / (n_mels + 1) as f32;
        mel_points.push(mel_to_hz(mel_min + frac * (mel_max - mel_min)));
    }

    let bin_hz = sample_rate as f32 / n_fft as f32;
    let mut filters = vec![[0.0f32; N_BINS]; n_mels];
    for m in 0..n_mels {
        let f_left = mel_points[m];
        let f_center = mel_points[m + 1];
        let f_right = mel_points[m + 2];

        for k in 0..N_BINS {
            let freq = k as f32 * bin_hz;
            if freq >= f_left && freq <= f_center && f_center > f_left {
                filters[m][k] = (freq - f_left) / (f_center - f_left);
            } else if freq > f_center && freq <= f_right && f_right > f_center {
                filters[m][k] = (f_right - freq) / (f_right - f_center);
            }
        }
    }
    filters
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_expected_mono_log_mel_frames() {
        let mut extractor = MonoFeatures::new();
        let n = 1600;
        let tone: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 1000.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();

        let frames = extractor.extract_frames(&tone);
        assert_eq!(frames.len(), (n - N_FFT) / HOP_LENGTH + 1);
        let mid = &frames[frames.len() / 2].mel;
        let peak = mid.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let floor = mid.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(peak - floor > 5.0, "expected strong 1 kHz peak over floor");
    }
}
