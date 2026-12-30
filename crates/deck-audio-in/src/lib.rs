use std::f32::consts::PI;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::str::FromStr;
use std::time::{Duration, Instant};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioBackend {
    Auto,
    PipeWire,
    Alsa,
}

impl FromStr for AudioBackend {
    type Err = AudioInError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "pipewire" | "pw" | "pw-record" => Ok(Self::PipeWire),
            "alsa" | "arecord" => Ok(Self::Alsa),
            other => Err(AudioInError::Device(format!(
                "unknown audio backend: {other}"
            ))),
        }
    }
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

fn binary_in_path(name: &str) -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path_var).any(|dir| {
        let candidate = dir.join(name);
        Path::new(&candidate).is_file()
    })
}

pub fn build_capture_command(spec: &AlsaDeviceSpec, backend: AudioBackend) -> (String, Vec<String>) {
    let resolved = match backend {
        AudioBackend::Auto => {
            if binary_in_path("pw-record") {
                AudioBackend::PipeWire
            } else {
                AudioBackend::Alsa
            }
        }
        other => other,
    };

    match resolved {
        AudioBackend::PipeWire | AudioBackend::Auto => {
            let mut args = Vec::new();
            if !spec.is_default() {
                args.push("--target".into());
                args.push(spec.device.clone());
            }
            args.extend([
                "--raw".into(),
                "--format".into(),
                "s16".into(),
                "--rate".into(),
                spec.sample_rate.to_string(),
                "--channels".into(),
                spec.channels.to_string(),
                "-".into(),
            ]);
            ("pw-record".into(), args)
        }
        AudioBackend::Alsa => {
            let mut args = Vec::new();
            if !spec.is_default() {
                args.push("-D".into());
                args.push(spec.device.clone());
            }
            args.extend([
                "-f".into(),
                "S16_LE".into(),
                "-r".into(),
                spec.sample_rate.to_string(),
                "-c".into(),
                spec.channels.to_string(),
                "-t".into(),
                "raw".into(),
                "-".into(),
            ]);
            ("arecord".into(), args)
        }
    }
}

pub struct SubprocessMonoCapture {
    child: Child,
    reader: PcmStdinReader<ChildStdout>,
    backend_program: String,
}

impl SubprocessMonoCapture {
    pub fn spawn(spec: &AlsaDeviceSpec, backend: AudioBackend) -> Result<Self, AudioInError> {
        let (program, args) = build_capture_command(spec, backend);
        let mut child = Command::new(&program)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| AudioInError::Device(format!("failed to spawn {program}: {e}")))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AudioInError::Device(format!("{program} stdout unavailable")))?;

        Ok(Self {
            child,
            reader: PcmStdinReader::new(stdout),
            backend_program: program,
        })
    }

    pub fn backend_program(&self) -> &str {
        &self.backend_program
    }
}

impl MonoFrameSource for SubprocessMonoCapture {
    fn next_frame(&mut self, buf: &mut [f32]) -> Result<usize, AudioInError> {
        self.reader.next_frame(buf)
    }
}

impl Drop for SubprocessMonoCapture {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChimeKind {
    Wake,
    Done,
    TimerAlarm,
}

pub fn synthesize_chime(kind: ChimeKind) -> Vec<u8> {
    const SR: f32 = 16_000.0;
    let notes: &[(f32, f32, f32, f32)] = match kind {
        ChimeKind::Wake => &[
            (523.25, 1046.5, 0.11, 0.28),
            (783.99, 1567.98, 0.15, 0.30),
        ],
        ChimeKind::Done => &[
            (783.99, 1174.66, 0.10, 0.24),
            (659.25, 987.77, 0.14, 0.22),
        ],
        ChimeKind::TimerAlarm => &[
            (880.0, 1320.0, 0.14, 0.36),
            (0.0, 0.0, 0.08, 0.0),
            (880.0, 1320.0, 0.14, 0.36),
            (0.0, 0.0, 0.08, 0.0),
            (1046.5, 1567.98, 0.22, 0.38),
        ],
    };

    let total_samples: usize = notes.iter().map(|(_, _, dur, _)| (*dur * SR) as usize).sum();
    let mut pcm = Vec::with_capacity(total_samples * 2);

    for &(f1, f2, dur, amp) in notes {
        let count = (dur * SR) as usize;
        for i in 0..count {
            let t = i as f32 / SR;
            let progress = i as f32 / count.max(1) as f32;
            let attack = (progress * 12.0).min(1.0);
            let release = ((1.0 - progress) * 4.0).min(1.0);
            let env = attack * release;
            let sample = if f1 <= 0.0 {
                0.0
            } else {
                let fundamental = (2.0 * PI * f1 * t).sin();
                let harmonic = 0.25 * (2.0 * PI * f2 * t).sin();
                (fundamental + harmonic) * amp * env
            };
            let s16 = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
            pcm.extend_from_slice(&s16.to_le_bytes());
        }
    }

    pcm
}

#[derive(Debug, Clone, Default)]
pub struct ChimePlayer {
    enabled: bool,
}

impl ChimePlayer {
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    pub fn play(&self, kind: ChimeKind) {
        if !self.enabled {
            return;
        }
        let pcm = synthesize_chime(kind);
        std::thread::spawn(move || {
            let _ = play_pcm_blocking(&pcm);
        });
    }
}

fn play_pcm_blocking(pcm: &[u8]) -> io::Result<()> {
    let (program, args): (&str, &[&str]) = if binary_in_path("pw-cat") {
        (
            "pw-cat",
            &[
                "--playback",
                "--raw",
                "--format",
                "s16",
                "--rate",
                "16000",
                "--channels",
                "1",
                "-",
            ],
        )
    } else if binary_in_path("aplay") {
        ("aplay", &["-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw", "-"])
    } else {
        return Ok(());
    };

    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(pcm);
    }
    let _ = child.wait();
    Ok(())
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
    spec: &AlsaDeviceSpec,
    duration: Duration,
) -> Result<(u32, Vec<f32>), AudioInError> {
    let mut cap = SubprocessMonoCapture::spawn(spec, AudioBackend::Auto)?;
    let target_samples = (spec.sample_rate as f64 * duration.as_secs_f64()) as usize;
    let mut out = Vec::with_capacity(target_samples);
    let mut frame = vec![0.0f32; spec.frame_samples.max(160)];
    let deadline = Instant::now() + duration + Duration::from_secs(2);

    while out.len() < target_samples && Instant::now() < deadline {
        let n = cap.next_frame(&mut frame)?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&frame[..n]);
    }
    Ok((spec.sample_rate, out))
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

    #[test]
    fn capture_command_builds_pipewire_and_alsa_args() {
        let custom = AlsaDeviceSpec::with_device("deck-farfield-mic");
        let (pw_bin, pw_args) = build_capture_command(&custom, AudioBackend::PipeWire);
        assert_eq!(pw_bin, "pw-record");
        assert_eq!(
            pw_args,
            vec![
                "--target",
                "deck-farfield-mic",
                "--raw",
                "--format",
                "s16",
                "--rate",
                "16000",
                "--channels",
                "1",
                "-"
            ]
        );

        let (alsa_bin, alsa_args) = build_capture_command(&custom, AudioBackend::Alsa);
        assert_eq!(alsa_bin, "arecord");
        assert_eq!(
            alsa_args,
            vec![
                "-D",
                "deck-farfield-mic",
                "-f",
                "S16_LE",
                "-r",
                "16000",
                "-c",
                "1",
                "-t",
                "raw",
                "-"
            ]
        );

        let def = AlsaDeviceSpec::default();
        let (_, def_pw_args) = build_capture_command(&def, AudioBackend::PipeWire);
        assert!(!def_pw_args.contains(&"--target".to_string()));
    }

    #[test]
    fn chime_synthesis_generates_nonzero_s16le_pcm() {
        for kind in [ChimeKind::Wake, ChimeKind::Done, ChimeKind::TimerAlarm] {
            let pcm = synthesize_chime(kind);
            assert!(pcm.len() > 2000);
            assert_eq!(pcm.len() % 2, 0);
            let peak = pcm
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]).abs())
                .max()
                .unwrap_or(0);
            assert!(peak > 1000, "chime {kind:?} should have audible peak");
        }
    }
}
