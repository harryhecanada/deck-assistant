use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use deck_core::TtsConfig;
use tokio::process::Command;
use tracing::info;

pub const DEFAULT_EDGE_VOICE: &str = "zh-CN-XiaoxiaoNeural";
pub const TTS_SAMPLE_RATE: u32 = 24_000;

const SILENCE_THRESHOLD: i16 = 250;
const LEAD_PAD_SAMPLES: usize = 240; // 10ms @ 24kHz
const TRAIL_PAD_SAMPLES: usize = 720; // 30ms @ 24kHz
const TARGET_PEAK: f32 = 27_852.0; // ~0.85 * 32767
const MAX_GAIN: f32 = 8.0;

const EDGE_TTS_TIMEOUT: Duration = Duration::from_secs(20);
const FFMPEG_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Clone)]
pub struct TtsAudioResult {
    pub pcm: Vec<u8>,
    pub cache_hit: bool,
}

pub fn resolve_edge_tts_bin(cfg: &TtsConfig) -> PathBuf {
    if let Some(raw) = cfg.edge_tts_bin.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(raw);
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".local/share/deck-assistant/tts-venv/bin/edge-tts")
}

pub fn resolve_edge_cache_dir(cfg: &TtsConfig) -> PathBuf {
    if let Some(raw) = cfg.edge_cache_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(raw);
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        return home.join(".cache/deck-tts");
    }
    PathBuf::from("/tmp/deck-tts")
}

pub fn resolve_edge_voice<'a>(cfg: &'a TtsConfig, requested: Option<&'a str>) -> &'a str {
    if let Some(v) = requested.map(str::trim).filter(|s| !s.is_empty()) {
        return v;
    }
    cfg.edge_voice
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_EDGE_VOICE)
}

pub fn is_safe_voice_name(voice: &str) -> bool {
    !voice.is_empty()
        && voice.len() <= 128
        && voice
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

pub fn cache_key(voice: &str, text: &str) -> String {
    let combined = format!("{voice}|{text}");
    sha256_hex(combined.as_bytes())
}

pub async fn get_or_synthesize_edge_pcm(
    cfg: &TtsConfig,
    voice: &str,
    text: &str,
) -> Result<TtsAudioResult, String> {
    if text.trim().is_empty() {
        return Err("text cannot be empty".into());
    }
    if !is_safe_voice_name(voice) {
        return Err(format!("invalid voice name '{voice}'"));
    }

    let cache_dir = resolve_edge_cache_dir(cfg);
    let key = cache_key(voice, text);
    let mp3_path = cache_dir.join(format!("{key}.mp3"));
    let pcm_path = cache_dir.join(format!("{key}.pcm"));

    if let Ok(bytes) = tokio::fs::read(&pcm_path).await {
        if !bytes.is_empty() {
            return Ok(TtsAudioResult {
                pcm: bytes,
                cache_hit: true,
            });
        }
    }

    tokio::fs::create_dir_all(&cache_dir)
        .await
        .map_err(|e| format!("failed to create cache dir {}: {e}", cache_dir.display()))?;

    let mp3_ready = tokio::fs::metadata(&mp3_path)
        .await
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false);

    if !mp3_ready {
        let edge_bin = resolve_edge_tts_bin(cfg);
        let tmp_mp3 = unique_temp_path(&cache_dir, &key, "mp3");
        let tmp_mp3_str = tmp_mp3.to_string_lossy().into_owned();

        let run_edge = Command::new(&edge_bin)
            .args([
                "--voice",
                voice,
                "--text",
                text,
                "--write-media",
                &tmp_mp3_str,
            ])
            .kill_on_drop(true)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output();

        let output = match tokio::time::timeout(EDGE_TTS_TIMEOUT, run_edge).await {
            Ok(Ok(out)) => out,
            Ok(Err(err)) => {
                let _ = tokio::fs::remove_file(&tmp_mp3).await;
                return Err(format!(
                    "failed to spawn edge-tts ({}): {err}",
                    edge_bin.display()
                ));
            }
            Err(_) => {
                let _ = tokio::fs::remove_file(&tmp_mp3).await;
                return Err("edge-tts synthesis timed out".into());
            }
        };

        if !output.status.success() {
            let _ = tokio::fs::remove_file(&tmp_mp3).await;
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "edge-tts exited with {}: {}",
                output.status,
                stderr.trim()
            ));
        }

        if let Err(err) = tokio::fs::rename(&tmp_mp3, &mp3_path).await {
            let _ = tokio::fs::remove_file(&tmp_mp3).await;
            return Err(format!("failed to move synthesized mp3 into cache: {err}"));
        }
    }

    let mp3_str = mp3_path.to_string_lossy().into_owned();
    let run_ffmpeg = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            &mp3_str,
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            &TTS_SAMPLE_RATE.to_string(),
            "pipe:1",
        ])
        .kill_on_drop(true)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output();

    let ff_out = match tokio::time::timeout(FFMPEG_TIMEOUT, run_ffmpeg).await {
        Ok(Ok(out)) => out,
        Ok(Err(err)) => return Err(format!("failed to spawn ffmpeg: {err}")),
        Err(_) => return Err("ffmpeg pcm decode timed out".into()),
    };

    if !ff_out.status.success() {
        let stderr = String::from_utf8_lossy(&ff_out.stderr);
        return Err(format!(
            "ffmpeg exited with {}: {}",
            ff_out.status,
            stderr.trim()
        ));
    }

    let pcm = trim_and_normalize_s16le(&ff_out.stdout);
    let tmp_pcm = unique_temp_path(&cache_dir, &key, "pcm");
    if tokio::fs::write(&tmp_pcm, &pcm).await.is_ok() {
        let _ = tokio::fs::rename(&tmp_pcm, &pcm_path).await;
    }

    info!(
        voice = %voice,
        key = %&key[..12.min(key.len())],
        bytes = pcm.len(),
        "edge-tts synthesized and cached pcm"
    );

    Ok(TtsAudioResult {
        pcm,
        cache_hit: false,
    })
}

fn unique_temp_path(dir: &Path, key: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    dir.join(format!("{key}.{}.{nanos}.tmp.{ext}", std::process::id()))
}

pub fn trim_and_normalize_s16le(raw: &[u8]) -> Vec<u8> {
    let sample_count = raw.len() / 2;
    if sample_count == 0 {
        return Vec::new();
    }

    let samples: Vec<i16> = raw
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();

    let first_non_silent = samples.iter().position(|s| s.unsigned_abs() as i32 > SILENCE_THRESHOLD as i32);
    let Some(first) = first_non_silent else {
        return Vec::new();
    };
    let last = samples
        .iter()
        .rposition(|s| s.unsigned_abs() as i32 > SILENCE_THRESHOLD as i32)
        .unwrap_or(first);

    let start = first.saturating_sub(LEAD_PAD_SAMPLES);
    let end = (last + 1 + TRAIL_PAD_SAMPLES).min(samples.len());
    let slice = &samples[start..end];

    let peak = slice
        .iter()
        .map(|s| s.unsigned_abs() as f32)
        .fold(0.0f32, f32::max);

    let gain = if peak > 100.0 {
        (TARGET_PEAK / peak).min(MAX_GAIN)
    } else {
        1.0
    };

    let mut out = Vec::with_capacity(slice.len() * 2);
    for &s in slice {
        let scaled = (s as f32 * gain).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        out.extend_from_slice(&scaled.to_le_bytes());
    }
    out
}

/// FIPS 180-4 SHA-256 hex digest (zero external dependencies).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.chunks_exact(64) {
        for (i, slot) in w[..16].iter_mut().enumerate() {
            let b = &chunk[i * 4..i * 4 + 4];
            *slot = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors_and_cache_key_format() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            cache_key("zh-CN-XiaoxiaoNeural", "你好"),
            sha256_hex("zh-CN-XiaoxiaoNeural|你好".as_bytes())
        );
    }

    #[test]
    fn voice_name_validation_rejects_traversal_and_flags() {
        assert!(is_safe_voice_name("zh-CN-XiaoxiaoNeural"));
        assert!(is_safe_voice_name("en_US-Jenny"));
        assert!(!is_safe_voice_name(""));
        assert!(!is_safe_voice_name("../etc/passwd"));
        assert!(!is_safe_voice_name("a b"));
        assert!(!is_safe_voice_name("voice;rm"));
    }

    #[test]
    fn trim_and_normalize_trims_silence_and_normalizes_peak() {
        let mut samples = vec![0i16; 1000];
        samples.extend([5000i16, -5000i16, 10000i16]);
        samples.extend(vec![0i16; 2000]);

        let raw: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let processed = trim_and_normalize_s16le(&raw);
        let out: Vec<i16> = processed
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();

        // Trimmed to pad + active + pad (240 + 3 + 720 = 963 samples)
        assert_eq!(out.len(), LEAD_PAD_SAMPLES + 3 + TRAIL_PAD_SAMPLES);
        let max_abs = out.iter().map(|s| s.unsigned_abs()).max().unwrap();
        assert!((max_abs as i32 - TARGET_PEAK as i32).abs() <= 2, "max_abs={max_abs}");

        // Pure silence trims to empty
        let silent = vec![0u8; 400];
        assert!(trim_and_normalize_s16le(&silent).is_empty());
    }

    #[tokio::test]
    async fn edge_tts_serves_existing_pcm_cache_hit() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("deck-tts-cache-test-{unique}"));
        std::fs::create_dir_all(&dir).unwrap();

        let voice = "zh-CN-XiaoxiaoNeural";
        let text = "你好";
        let key = cache_key(voice, text);
        let fake_pcm = vec![1u8, 2, 3, 4, 5, 6];
        std::fs::write(dir.join(format!("{key}.pcm")), &fake_pcm).unwrap();

        let cfg = TtsConfig {
            edge_tts_bin: Some("/nonexistent/edge-tts".into()),
            edge_voice: Some(voice.into()),
            edge_cache_dir: Some(dir.to_string_lossy().into_owned()),
            ..TtsConfig::default()
        };

        let res = get_or_synthesize_edge_pcm(&cfg, voice, text).await.unwrap();
        assert!(res.cache_hit);
        assert_eq!(res.pcm, fake_pcm);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
