use std::io::{self, Read};
use std::time::Duration;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AudioInError {
    #[error("I/O error reading PCM stream: {0}")]
    Io(#[from] io::Error),
    #[error("live audio capture is not enabled in this build (compile with --features live-audio)")]
    LiveAudioDisabled,
    #[error("audio device error: {0}")]
    Device(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlsaDeviceSpec {
    pub device: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub frame_samples: usize,
}

impl Default for AlsaDeviceSpec {
    fn default() -> Self {
        Self {
            device: "default".into(),
            sample_rate: 16_000,
            channels: 1,
            frame_samples: 160,
        }
    }
}

impl AlsaDeviceSpec {
    pub fn with_device(device: impl Into<String>) -> Self {
        Self {
            device: device.into(),
            ..Self::default()
        }
    }

    pub fn is_default(&self) -> bool {
        let d = self.device.trim();
        d.is_empty() || d.eq_ignore_ascii_case("default")
    }
}

pub trait MonoFrameSource {
    fn next_frame(&mut self, buf: &mut [f32]) -> Result<usize, AudioInError>;
}

/// Reads raw 16 kHz mono signed 16-bit little-endian PCM from stdin (or any `Read`).
pub struct PcmStdinReader<R: Read = io::Stdin> {
    reader: R,
    raw_buf: Vec<u8>,
}

impl PcmStdinReader<io::Stdin> {
    pub fn stdin() -> Self {
        Self::new(io::stdin())
    }
}

impl<R: Read> PcmStdinReader<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            raw_buf: Vec::new(),
        }
    }
}

impl<R: Read> MonoFrameSource for PcmStdinReader<R> {
    fn next_frame(&mut self, buf: &mut [f32]) -> Result<usize, AudioInError> {
        let needed_bytes = buf.len() * 2;
        if self.raw_buf.len() < needed_bytes {
            self.raw_buf.resize(needed_bytes, 0);
        }

        let mut filled = 0usize;
        while filled < needed_bytes {
            match self.reader.read(&mut self.raw_buf[filled..needed_bytes])? {
                0 => break,
                n => filled += n,
            }
        }

        let samples = filled / 2;
        for (i, sample) in buf.iter_mut().take(samples).enumerate() {
            let raw = i16::from_le_bytes([self.raw_buf[2 * i], self.raw_buf[2 * i + 1]]);
            *sample = raw as f32 / i16::MAX as f32;
        }
        Ok(samples)
    }
}

#[derive(Debug, Clone)]
pub struct MonoCaptureStats {
    pub sample_rate: u32,
    pub samples_captured: usize,
    pub rms_db: f32,
}

impl MonoCaptureStats {
    pub fn from_samples(sample_rate: u32, samples: &[f32]) -> Self {
        let n = samples.len().max(1) as f32;
        let energy: f32 = samples.iter().map(|s| s * s).sum();
        let rms = (energy / n).sqrt().max(1e-7);
        Self {
            sample_rate,
            samples_captured: samples.len(),
            rms_db: 20.0 * rms.log10(),
        }
    }
}

#[cfg(feature = "live-audio")]
pub fn record_mono_samples(
    spec: &AlsaDeviceSpec,
    duration: Duration,
) -> Result<(u32, Vec<f32>), AudioInError> {
    use std::sync::{Arc, Mutex};

    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

    let host = cpal::default_host();
    let device = if spec.is_default() {
        host.default_input_device()
    } else {
        host.input_devices()
            .map_err(|e| AudioInError::Device(e.to_string()))?
            .find(|d| d.name().map(|n| n.contains(&spec.device)).unwrap_or(false))
            .or_else(|| host.default_input_device())
    }
    .ok_or_else(|| AudioInError::Device("no input audio device found".into()))?;

    let config = device
        .default_input_config()
        .map_err(|e| AudioInError::Device(e.to_string()))?;
    let sample_rate = config.sample_rate().0;
    let channels = (config.channels() as usize).max(1);
    let collected: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::new()));
    let collected_cb = Arc::clone(&collected);

    let err_fn = |err| eprintln!("audio input stream error: {err}");
    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => device.build_input_stream(
            &config.into(),
            move |data: &[f32], _| {
                if let Ok(mut guard) = collected_cb.lock() {
                    for frame in data.chunks(channels) {
                        let sum: f32 = frame.iter().copied().sum();
                        guard.push(sum / frame.len() as f32);
                    }
                }
            },
            err_fn,
            None,
        ),
        cpal::SampleFormat::I16 => device.build_input_stream(
            &config.into(),
            move |data: &[i16], _| {
                if let Ok(mut guard) = collected_cb.lock() {
                    for frame in data.chunks(channels) {
                        let sum: f32 = frame.iter().map(|&v| v as f32 / i16::MAX as f32).sum();
                        guard.push(sum / frame.len() as f32);
                    }
                }
            },
            err_fn,
            None,
        ),
        other => {
            return Err(AudioInError::Device(format!(
                "unsupported sample format: {other:?}"
            )))
        }
    }
    .map_err(|e| AudioInError::Device(e.to_string()))?;

    stream
        .play()
        .map_err(|e| AudioInError::Device(e.to_string()))?;
    std::thread::sleep(duration);
    drop(stream);

    let samples = collected
        .lock()
        .map_err(|_| AudioInError::Device("capture buffer lock poisoned".into()))?
        .clone();
    Ok((sample_rate, samples))
}

#[cfg(not(feature = "live-audio"))]
pub fn record_mono_samples(
    _spec: &AlsaDeviceSpec,
    _duration: Duration,
) -> Result<(u32, Vec<f32>), AudioInError> {
    Err(AudioInError::LiveAudioDisabled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm_stdin_reader_decodes_s16le_frames() {
        let samples_i16: [i16; 4] = [0, i16::MAX, -i16::MAX, 16384];
        let mut bytes = Vec::new();
        for s in samples_i16 {
            bytes.extend_from_slice(&s.to_le_bytes());
        }

        let mut reader = PcmStdinReader::new(io::Cursor::new(bytes));
        let mut frame = [0.0f32; 4];
        let n = reader.next_frame(&mut frame).unwrap();
        assert_eq!(n, 4);
        assert_eq!(frame[0], 0.0);
        assert!((frame[1] - 1.0).abs() < 1e-4);
        assert!((frame[2] + 1.0).abs() < 1e-4);
        assert!((frame[3] - 0.5).abs() < 1e-3);
    }

    #[test]
    fn device_spec_defaults_and_custom_names() {
        let def = AlsaDeviceSpec::default();
        assert!(def.is_default());
        assert_eq!(def.sample_rate, 16_000);
        assert_eq!(def.channels, 1);

        let custom = AlsaDeviceSpec::with_device("deck-farfield-mic");
        assert!(!custom.is_default());
        assert_eq!(custom.device, "deck-farfield-mic");
    }
}
