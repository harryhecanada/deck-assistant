use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse config TOML: {0}")]
    Parse(#[from] toml::de::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AppConfig {
    pub audio: AudioConfig,
    pub wake: WakeConfig,
    pub harness: HarnessConfig,
    pub session: SessionConfig,
    pub ipc: IpcConfig,
    pub web: WebConfig,
    pub home_assistant: HomeAssistantConfig,
    #[serde(default)]
    pub training: TrainingConfig,
    #[serde(default)]
    pub tts: TtsConfig,
    #[serde(default)]
    pub display: DisplayConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            audio: AudioConfig::default(),
            wake: WakeConfig::default(),
            harness: HarnessConfig::default(),
            session: SessionConfig::default(),
            ipc: IpcConfig::default(),
            web: WebConfig::default(),
            home_assistant: HomeAssistantConfig::default(),
            training: TrainingConfig::default(),
            tts: TtsConfig::default(),
            display: DisplayConfig::default(),
        }
    }
}

impl AppConfig {
    pub fn from_toml_str(raw: &str) -> Result<Self, ConfigError> {
        Ok(toml::from_str(raw)?)
    }

    pub fn load_from_path(path: &Path) -> Result<Self, ConfigError> {
        let content = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_toml_str(&content)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AudioConfig {
    pub backend: String,
    pub device: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub pre_roll_ms: u32,
    pub duck_media_cmd: Option<String>,
    pub unduck_media_cmd: Option<String>,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            backend: "auto".into(),
            device: "default".into(),
            sample_rate: 16_000,
            channels: 1,
            pre_roll_ms: 1500,
            duck_media_cmd: None,
            unduck_media_cmd: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum WakeMode {
    #[default]
    Builtin,
    External,
    Disabled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct WakeConfig {
    pub mode: WakeMode,
    pub keyword: String,
    pub model_path: PathBuf,
    pub threshold: f32,
    pub vad_energy_db: f32,
    pub vad_hangover_frames: usize,
    pub watchdog_stall_secs: u64,
    pub watchdog_silent_frames: usize,
    pub vad_sensitivity_pct: u8,
}

impl Default for WakeConfig {
    fn default() -> Self {
        Self {
            mode: WakeMode::Builtin,
            keyword: "hey deck".into(),
            model_path: PathBuf::from("/usr/share/deck-assistant/models/wake_mono.onnx"),
            threshold: 0.65,
            vad_energy_db: -38.0,
            vad_hangover_frames: 15,
            watchdog_stall_secs: 5,
            watchdog_silent_frames: 500,
            vad_sensitivity_pct: 60,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct VadSensitivityParams {
    pub sensitivity_pct: u8,
    pub start_threshold: f32,
    pub keep_threshold: f32,
    pub speech_rms_threshold: f32,
    pub vad_energy_db: f32,
    pub wake_threshold: f32,
    pub min_speech_ms: u32,
    pub hangover_ms: u32,
}

pub fn vad_params_from_sensitivity(pct: u8) -> VadSensitivityParams {
    let clamped = pct.min(100);
    let s = clamped as f32 / 100.0;
    VadSensitivityParams {
        sensitivity_pct: clamped,
        start_threshold: 0.85 - 0.50 * s,
        keep_threshold: 0.45 - 0.30 * s,
        speech_rms_threshold: 0.008 - 0.007 * s,
        vad_energy_db: -26.0 - 22.0 * s,
        wake_threshold: 0.20 - 0.18 * s,
        min_speech_ms: (300.0 - 160.0 * s).round() as u32,
        hangover_ms: (450.0 + 450.0 * s).round() as u32,
    }
}

pub const DEFAULT_TTS_GAIN: f32 = 1.10;
pub const DEFAULT_NIGHT_TTS_GAIN: f32 = 0.55;

fn default_asr_hotwords() -> Vec<String> {
    [
        "花花",
        "开灯",
        "关灯",
        "看看灯",
        "天气",
        "Home Assistant",
        "Steam Deck",
        "Wi-Fi",
        "客厅",
        "卧室",
        "厨房",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

fn clean_asr_hotwords(words: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(words.len());
    for word in words {
        let trimmed = word.trim();
        if trimmed.is_empty() || out.iter().any(|existing: &String| existing == trimmed) {
            continue;
        }
        out.push(trimmed.to_string());
    }
    out
}

fn deserialize_double_option_u32<'de, D>(deserializer: D) -> Result<Option<Option<u32>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<u32>::deserialize(deserializer).map(Some)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct AudioSettings {
    pub vad_sensitivity_pct: u8,
    pub wake_sensitivity_pct: u8,
    pub hangover_ms_override: Option<u32>,
    pub barge_in_enabled: bool,
    pub barge_in_sensitivity_pct: u8,
    pub follow_up_window_secs: u8,
    pub asr_hotwords: Vec<String>,
    pub tts_gain: f32,
    pub night_volume_cap_enabled: bool,
    pub night_tts_gain: f32,
    pub night_start_hour: u8,
    pub night_end_hour: u8,
}

impl Default for AudioSettings {
    fn default() -> Self {
        Self {
            vad_sensitivity_pct: 60,
            wake_sensitivity_pct: 60,
            hangover_ms_override: None,
            barge_in_enabled: true,
            barge_in_sensitivity_pct: 50,
            follow_up_window_secs: 0,
            asr_hotwords: default_asr_hotwords(),
            tts_gain: DEFAULT_TTS_GAIN,
            night_volume_cap_enabled: false,
            night_tts_gain: DEFAULT_NIGHT_TTS_GAIN,
            night_start_hour: 22,
            night_end_hour: 7,
        }
    }
}

impl AudioSettings {
    pub fn clamp_in_place(&mut self) {
        self.vad_sensitivity_pct = self.vad_sensitivity_pct.min(100);
        self.wake_sensitivity_pct = self.wake_sensitivity_pct.min(100);
        self.hangover_ms_override = self.hangover_ms_override.map(|h| h.clamp(300, 1500));
        self.barge_in_sensitivity_pct = self.barge_in_sensitivity_pct.min(100);
        self.follow_up_window_secs = self.follow_up_window_secs.min(15);
        self.asr_hotwords = clean_asr_hotwords(&self.asr_hotwords);
        self.tts_gain = if self.tts_gain.is_finite() {
            self.tts_gain.clamp(0.2, 2.0)
        } else {
            DEFAULT_TTS_GAIN
        };
        self.night_tts_gain = if self.night_tts_gain.is_finite() {
            self.night_tts_gain.clamp(0.1, 1.5)
        } else {
            DEFAULT_NIGHT_TTS_GAIN
        };
        self.night_start_hour = self.night_start_hour.min(23);
        self.night_end_hour = self.night_end_hour.min(23);
    }

    pub fn apply_patch(&mut self, patch: AudioSettingsPatch) {
        if let Some(v) = patch.vad_sensitivity_pct {
            self.vad_sensitivity_pct = v;
        }
        if let Some(v) = patch.wake_sensitivity_pct {
            self.wake_sensitivity_pct = v;
        }
        if let Some(v) = patch.hangover_ms_override {
            self.hangover_ms_override = v;
        }
        if let Some(v) = patch.barge_in_enabled {
            self.barge_in_enabled = v;
        }
        if let Some(v) = patch.barge_in_sensitivity_pct {
            self.barge_in_sensitivity_pct = v;
        }
        if let Some(v) = patch.follow_up_window_secs {
            self.follow_up_window_secs = v;
        }
        if let Some(v) = patch.asr_hotwords {
            self.asr_hotwords = v;
        }
        if let Some(v) = patch.tts_gain {
            self.tts_gain = v;
        }
        if let Some(v) = patch.night_volume_cap_enabled {
            self.night_volume_cap_enabled = v;
        }
        if let Some(v) = patch.night_tts_gain {
            self.night_tts_gain = v;
        }
        if let Some(v) = patch.night_start_hour {
            self.night_start_hour = v;
        }
        if let Some(v) = patch.night_end_hour {
            self.night_end_hour = v;
        }
        self.clamp_in_place();
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct AudioSettingsPatch {
    pub vad_sensitivity_pct: Option<u8>,
    pub wake_sensitivity_pct: Option<u8>,
    #[serde(default, deserialize_with = "deserialize_double_option_u32")]
    pub hangover_ms_override: Option<Option<u32>>,
    pub barge_in_enabled: Option<bool>,
    pub barge_in_sensitivity_pct: Option<u8>,
    pub follow_up_window_secs: Option<u8>,
    pub asr_hotwords: Option<Vec<String>>,
    pub tts_gain: Option<f32>,
    pub night_volume_cap_enabled: Option<bool>,
    pub night_tts_gain: Option<f32>,
    pub night_start_hour: Option<u8>,
    pub night_end_hour: Option<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WakeSensitivityParams {
    pub sensitivity_pct: u8,
    pub wake_threshold: f32,
    pub bias_prob: f32,
    pub min_rms: f32,
    pub loose_threshold: f32,
    pub loose_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BargeInParams {
    pub enabled: bool,
    pub sensitivity_pct: u8,
    pub barge_in_rms: f32,
    pub barge_in_chunks: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResolvedAudioParams {
    pub vad: VadSensitivityParams,
    pub wake: WakeSensitivityParams,
    pub barge_in: BargeInParams,
    pub follow_up_window_secs: u8,
    pub asr_prompt: String,
    pub tts_gain: f32,
    pub night_volume_cap_enabled: bool,
    pub night_tts_gain: f32,
    pub night_start_hour: u8,
    pub night_end_hour: u8,
}

pub fn resolve_audio_params(settings: &AudioSettings) -> ResolvedAudioParams {
    let mut clamped = settings.clone();
    clamped.clamp_in_place();

    let mut vad = vad_params_from_sensitivity(clamped.vad_sensitivity_pct);
    if let Some(h) = clamped.hangover_ms_override {
        vad.hangover_ms = h;
    }

    let ws = clamped.wake_sensitivity_pct as f32 / 100.0;
    let wake = WakeSensitivityParams {
        sensitivity_pct: clamped.wake_sensitivity_pct,
        wake_threshold: 0.16 - 0.14 * ws,
        bias_prob: 0.40 - 0.34 * ws,
        min_rms: 0.005 - 0.0042 * ws,
        loose_threshold: 0.05 - 0.035 * ws,
        loose_score: 2.6 + 1.4 * ws,
    };

    let bs = clamped.barge_in_sensitivity_pct as f32 / 100.0;
    let barge_in = BargeInParams {
        enabled: clamped.barge_in_enabled,
        sensitivity_pct: clamped.barge_in_sensitivity_pct,
        barge_in_rms: 0.060 - 0.054 * bs,
        barge_in_chunks: (20.0 - 14.0 * bs).round() as usize,
    };

    let asr_prompt = clamped.asr_hotwords.join("，");

    ResolvedAudioParams {
        vad,
        wake,
        barge_in,
        follow_up_window_secs: clamped.follow_up_window_secs,
        asr_prompt,
        tts_gain: clamped.tts_gain,
        night_volume_cap_enabled: clamped.night_volume_cap_enabled,
        night_tts_gain: clamped.night_tts_gain,
        night_start_hour: clamped.night_start_hour,
        night_end_hour: clamped.night_end_hour,
    }
}

pub fn effective_tts_gain_at_hour(settings: &AudioSettings, hour: u8) -> f32 {
    let mut clamped = settings.clone();
    clamped.clamp_in_place();
    if !clamped.night_volume_cap_enabled || clamped.night_start_hour == clamped.night_end_hour {
        return clamped.tts_gain;
    }
    let h = hour % 24;
    let in_night = if clamped.night_start_hour < clamped.night_end_hour {
        h >= clamped.night_start_hour && h < clamped.night_end_hour
    } else {
        h >= clamped.night_start_hour || h < clamped.night_end_hour
    };
    if in_night {
        clamped.tts_gain.min(clamped.night_tts_gain)
    } else {
        clamped.tts_gain
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HarnessKind {
    StdioCli,
    OpenAiCompat,
    Ollama,
    HomeAssistant,
    HermesGateway,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum KindOrKinds {
    Single(HarnessKind),
    Multiple(Vec<HarnessKind>),
}

#[derive(Deserialize)]
#[serde(default)]
struct RawHarnessConfig {
    kind: KindOrKinds,
    kinds: Vec<HarnessKind>,
    command: Option<String>,
    args: Vec<String>,
    env: BTreeMap<String, String>,
    base_url: Option<String>,
    model: Option<String>,
    api_key_env: Option<String>,
    system_prompt: Option<String>,
    max_history_turns: Option<usize>,
    think: Option<bool>,
    keep_alive: Option<String>,
    fast_turn_timeout_ms: u64,
    background_delegation: bool,
    hermes_home: Option<String>,
    session_idle_secs: Option<u64>,
    adapter_options: BTreeMap<String, toml::Value>,
}

impl Default for RawHarnessConfig {
    fn default() -> Self {
        let d = HarnessConfig::default();
        Self {
            kind: KindOrKinds::Single(d.kind),
            kinds: d.kinds,
            command: d.command,
            args: d.args,
            env: d.env,
            base_url: d.base_url,
            model: d.model,
            api_key_env: d.api_key_env,
            system_prompt: d.system_prompt,
            max_history_turns: d.max_history_turns,
            think: d.think,
            keep_alive: d.keep_alive,
            fast_turn_timeout_ms: d.fast_turn_timeout_ms,
            background_delegation: d.background_delegation,
            hermes_home: d.hermes_home,
            session_idle_secs: d.session_idle_secs,
            adapter_options: d.adapter_options,
        }
    }
}

impl TryFrom<RawHarnessConfig> for HarnessConfig {
    type Error = &'static str;

    fn try_from(raw: RawHarnessConfig) -> Result<Self, Self::Error> {
        let (kind, kinds) = match raw.kind {
            KindOrKinds::Single(k) => {
                if raw.kinds.is_empty() {
                    (k, Vec::new())
                } else {
                    (raw.kinds[0], raw.kinds)
                }
            }
            KindOrKinds::Multiple(list) => {
                let first = *list.first().ok_or("harness.kind array cannot be empty")?;
                let kinds = if list.len() > 1 { list } else { Vec::new() };
                (first, kinds)
            }
        };
        Ok(Self {
            kind,
            kinds,
            command: raw.command,
            args: raw.args,
            env: raw.env,
            base_url: raw.base_url,
            model: raw.model,
            api_key_env: raw.api_key_env,
            system_prompt: raw.system_prompt,
            max_history_turns: raw.max_history_turns,
            think: raw.think,
            keep_alive: raw.keep_alive,
            fast_turn_timeout_ms: raw.fast_turn_timeout_ms,
            background_delegation: raw.background_delegation,
            hermes_home: raw.hermes_home,
            session_idle_secs: raw.session_idle_secs,
            adapter_options: raw.adapter_options,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(try_from = "RawHarnessConfig")]
pub struct HarnessConfig {
    pub kind: HarnessKind,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kinds: Vec<HarnessKind>,
    pub command: Option<String>,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub api_key_env: Option<String>,
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub max_history_turns: Option<usize>,
    #[serde(default)]
    pub think: Option<bool>,
    #[serde(default)]
    pub keep_alive: Option<String>,
    pub fast_turn_timeout_ms: u64,
    pub background_delegation: bool,
    #[serde(default)]
    pub hermes_home: Option<String>,
    #[serde(default)]
    pub session_idle_secs: Option<u64>,
    #[serde(default)]
    pub adapter_options: BTreeMap<String, toml::Value>,
}

impl HarnessConfig {
    pub fn effective_kinds(&self) -> Vec<HarnessKind> {
        if self.kinds.is_empty() {
            vec![self.kind]
        } else {
            self.kinds.clone()
        }
    }
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            kind: HarnessKind::StdioCli,
            kinds: Vec::new(),
            command: Some("cat".into()),
            args: Vec::new(),
            env: BTreeMap::new(),
            base_url: None,
            model: None,
            api_key_env: None,
            system_prompt: None,
            max_history_turns: None,
            think: None,
            keep_alive: None,
            fast_turn_timeout_ms: 2500,
            background_delegation: true,
            hermes_home: None,
            session_idle_secs: None,
            adapter_options: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SessionConfig {
    pub default_exit_mode: String,
    pub steam_set_session_bin: PathBuf,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            default_exit_mode: "gamescope".into(),
            steam_set_session_bin: PathBuf::from("/usr/lib/steamos/steam-set-session"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct IpcConfig {
    pub socket_path: PathBuf,
}

impl Default for IpcConfig {
    fn default() -> Self {
        let runtime_dir = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into());
        Self {
            socket_path: PathBuf::from(runtime_dir).join("deck-assistant.sock"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct WebConfig {
    pub bind: String,
    pub ui_dir: Option<String>,
    pub avatars_dir: Option<String>,
}

impl Default for WebConfig {
    fn default() -> Self {
        Self {
            // Localhost-only by default; use a reverse proxy / Tailscale / auth token if exposing on LAN.
            bind: "127.0.0.1:8930".into(),
            ui_dir: None,
            avatars_dir: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct HomeAssistantConfig {
    pub url: Option<String>,
    pub token: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TrainingConfig {
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    pub inbox_dir: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TtsConfig {
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub ack_delay_ms: Option<u64>,
    #[serde(default)]
    pub edge_tts_bin: Option<String>,
    #[serde(default)]
    pub edge_voice: Option<String>,
    #[serde(default)]
    pub edge_cache_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct DisplayConfig {
    pub enabled: bool,
    pub idle_blackout_secs: u64,
    pub day_brightness_pct: u8,
    pub night_brightness_pct: u8,
    pub day_start_hour: u8,
    pub night_start_hour: u8,
    pub touch_file: Option<String>,
}

impl Default for DisplayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            idle_blackout_secs: 60,
            day_brightness_pct: 35,
            night_brightness_pct: 10,
            day_start_hour: 6,
            night_start_hour: 21,
            touch_file: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_default_config_toml() {
        let raw = include_str!("../../../config/default.toml");
        let cfg = AppConfig::from_toml_str(raw).unwrap();
        assert_eq!(cfg.audio.backend, "auto");
        assert_eq!(cfg.audio.device, "default");
        assert_eq!(cfg.audio.sample_rate, 16_000);
        assert_eq!(cfg.audio.channels, 1);
        assert_eq!(cfg.wake.mode, WakeMode::Builtin);
        assert_eq!(cfg.wake.keyword, "hey deck");
        assert_eq!(cfg.wake.watchdog_stall_secs, 5);
        assert_eq!(cfg.harness.kind, HarnessKind::StdioCli);
        assert!(cfg.harness.background_delegation);
        assert_eq!(cfg.session.default_exit_mode, "gamescope");
        assert_eq!(cfg.web.bind, "127.0.0.1:8930");
        assert_eq!(cfg.web.ui_dir, None);
    }

    #[test]
    fn parses_external_and_disabled_wake_modes() {
        let ext = AppConfig::from_toml_str("[wake]\nmode = \"external\"\n").unwrap();
        assert_eq!(ext.wake.mode, WakeMode::External);

        let off = AppConfig::from_toml_str("[wake]\nmode = \"disabled\"\n").unwrap();
        assert_eq!(off.wake.mode, WakeMode::Disabled);
    }

    #[test]
    fn parses_hermes_gateway_and_adapter_options() {
        let raw = r#"
[harness]
kind = "hermes_gateway"
hermes_home = "/tmp/hermes"
session_idle_secs = 600

[harness.adapter_options]
surface = "voice-live"
"#;
        let cfg = AppConfig::from_toml_str(raw).unwrap();
        assert_eq!(cfg.harness.kind, HarnessKind::HermesGateway);
        assert_eq!(cfg.harness.hermes_home.as_deref(), Some("/tmp/hermes"));
        assert_eq!(cfg.harness.session_idle_secs, Some(600));
        assert_eq!(
            cfg.harness
                .adapter_options
                .get("surface")
                .and_then(|v| v.as_str()),
            Some("voice-live")
        );
    }

    #[test]
    fn parses_single_and_multiple_harness_kinds() {
        let single = AppConfig::from_toml_str("[harness]\nkind = \"stdio_cli\"\n").unwrap();
        assert_eq!(single.harness.kind, HarnessKind::StdioCli);
        assert!(single.harness.kinds.is_empty());
        assert_eq!(
            single.harness.effective_kinds(),
            vec![HarnessKind::StdioCli]
        );
        let serialized_single = toml::to_string(&single.harness).unwrap();
        assert!(serialized_single.contains("kind = \"stdio_cli\""));
        assert!(!serialized_single.contains("kinds ="));

        let multi = AppConfig::from_toml_str(
            "[harness]\nkind = [\"hermes_gateway\", \"stdio_cli\"]\n",
        )
        .unwrap();
        assert_eq!(multi.harness.kind, HarnessKind::HermesGateway);
        assert_eq!(
            multi.harness.effective_kinds(),
            vec![HarnessKind::HermesGateway, HarnessKind::StdioCli]
        );

        let explicit_kinds = AppConfig::from_toml_str(
            "[harness]\nkinds = [\"hermes_gateway\", \"stdio_cli\"]\n",
        )
        .unwrap();
        assert_eq!(explicit_kinds.harness.kind, HarnessKind::HermesGateway);
        assert_eq!(
            explicit_kinds.harness.effective_kinds(),
            vec![HarnessKind::HermesGateway, HarnessKind::StdioCli]
        );

        assert!(AppConfig::from_toml_str("[harness]\nkind = []\n").is_err());
    }

    #[test]
    fn parses_ollama_harness_and_display_config() {
        let raw = r#"
[harness]
kind = "ollama"
base_url = "http://127.0.0.1:11434"
model = "Spark-X2.6-4B-GGUF:Q4_K_M"
system_prompt = "Be concise."
max_history_turns = 8
think = false
keep_alive = "-1"

[display]
enabled = true
idle_blackout_secs = 45
day_brightness_pct = 40
night_brightness_pct = 12
day_start_hour = 7
night_start_hour = 22
touch_file = "/run/user/1000/huahua-touch"
"#;
        let cfg = AppConfig::from_toml_str(raw).unwrap();
        assert_eq!(cfg.harness.kind, HarnessKind::Ollama);
        assert_eq!(
            cfg.harness.base_url.as_deref(),
            Some("http://127.0.0.1:11434")
        );
        assert_eq!(
            cfg.harness.model.as_deref(),
            Some("Spark-X2.6-4B-GGUF:Q4_K_M")
        );
        assert_eq!(cfg.harness.max_history_turns, Some(8));
        assert_eq!(cfg.harness.think, Some(false));
        assert_eq!(cfg.harness.keep_alive.as_deref(), Some("-1"));

        assert!(cfg.display.enabled);
        assert_eq!(cfg.display.idle_blackout_secs, 45);
        assert_eq!(cfg.display.day_brightness_pct, 40);
        assert_eq!(cfg.display.night_brightness_pct, 12);
        assert_eq!(cfg.display.day_start_hour, 7);
        assert_eq!(cfg.display.night_start_hour, 22);
        assert_eq!(
            cfg.display.touch_file.as_deref(),
            Some("/run/user/1000/huahua-touch")
        );

        let defaults = AppConfig::default();
        assert!(!defaults.display.enabled);
        assert_eq!(defaults.display.idle_blackout_secs, 60);
        assert_eq!(defaults.display.day_brightness_pct, 35);
        assert_eq!(defaults.display.night_brightness_pct, 10);
        assert_eq!(defaults.display.day_start_hour, 6);
        assert_eq!(defaults.display.night_start_hour, 21);
        assert_eq!(defaults.display.touch_file, None);
    }

    #[test]
    fn vad_params_from_sensitivity_endpoints_clamping_and_monotonicity() {
        assert_eq!(WakeConfig::default().vad_sensitivity_pct, 60);

        let p0 = vad_params_from_sensitivity(0);
        assert_eq!(p0.sensitivity_pct, 0);
        assert!((p0.start_threshold - 0.85).abs() < 1e-6);
        assert!((p0.keep_threshold - 0.45).abs() < 1e-6);
        assert!((p0.speech_rms_threshold - 0.008).abs() < 1e-6);
        assert!((p0.vad_energy_db - (-26.0)).abs() < 1e-6);
        assert!((p0.wake_threshold - 0.20).abs() < 1e-6);
        assert_eq!(p0.min_speech_ms, 300);
        assert_eq!(p0.hangover_ms, 450);

        let p50 = vad_params_from_sensitivity(50);
        assert_eq!(p50.sensitivity_pct, 50);
        assert!((p50.start_threshold - 0.60).abs() < 1e-6);
        assert!((p50.keep_threshold - 0.30).abs() < 1e-6);
        assert!((p50.speech_rms_threshold - 0.0045).abs() < 1e-6);
        assert!((p50.vad_energy_db - (-37.0)).abs() < 1e-6);
        assert!((p50.wake_threshold - 0.11).abs() < 1e-6);
        assert_eq!(p50.min_speech_ms, 220);
        assert_eq!(p50.hangover_ms, 675);

        let p100 = vad_params_from_sensitivity(100);
        assert_eq!(p100.sensitivity_pct, 100);
        assert!((p100.start_threshold - 0.35).abs() < 1e-6);
        assert!((p100.keep_threshold - 0.15).abs() < 1e-6);
        assert!((p100.speech_rms_threshold - 0.001).abs() < 1e-6);
        assert!((p100.vad_energy_db - (-48.0)).abs() < 1e-6);
        assert!((p100.wake_threshold - 0.02).abs() < 1e-6);
        assert_eq!(p100.min_speech_ms, 140);
        assert_eq!(p100.hangover_ms, 900);

        assert_eq!(vad_params_from_sensitivity(150), p100);

        let mut prev = p0;
        assert!(prev.start_threshold > prev.keep_threshold);
        for pct in 1..=100 {
            let cur = vad_params_from_sensitivity(pct);
            assert!(
                cur.start_threshold > cur.keep_threshold,
                "pct={pct}: start={} keep={}",
                cur.start_threshold,
                cur.keep_threshold
            );
            assert!(cur.start_threshold < prev.start_threshold);
            assert!(cur.keep_threshold < prev.keep_threshold);
            assert!(cur.speech_rms_threshold < prev.speech_rms_threshold);
            assert!(cur.vad_energy_db < prev.vad_energy_db);
            assert!(cur.wake_threshold < prev.wake_threshold);
            assert!(cur.min_speech_ms < prev.min_speech_ms);
            assert!(cur.hangover_ms > prev.hangover_ms);
            prev = cur;
        }
    }

    #[test]
    fn audio_settings_defaults_and_clamping() {
        let defaults = AudioSettings::default();
        assert_eq!(defaults.vad_sensitivity_pct, 60);
        assert_eq!(defaults.wake_sensitivity_pct, 60);
        assert_eq!(defaults.hangover_ms_override, None);
        assert!(defaults.barge_in_enabled);
        assert_eq!(defaults.barge_in_sensitivity_pct, 50);
        assert_eq!(defaults.follow_up_window_secs, 0);
        assert_eq!(
            defaults.asr_hotwords,
            vec![
                "花花",
                "开灯",
                "关灯",
                "看看灯",
                "天气",
                "Home Assistant",
                "Steam Deck",
                "Wi-Fi",
                "客厅",
                "卧室",
                "厨房",
            ]
        );
        assert!((defaults.tts_gain - 1.10).abs() < 1e-6);
        assert!(!defaults.night_volume_cap_enabled);
        assert!((defaults.night_tts_gain - 0.55).abs() < 1e-6);
        assert_eq!(defaults.night_start_hour, 22);
        assert_eq!(defaults.night_end_hour, 7);

        let mut dirty = AudioSettings {
            vad_sensitivity_pct: 140,
            wake_sensitivity_pct: 200,
            hangover_ms_override: Some(50),
            barge_in_enabled: false,
            barge_in_sensitivity_pct: 180,
            follow_up_window_secs: 45,
            asr_hotwords: vec![
                "  花花 ".into(),
                "".into(),
                "   ".into(),
                "开灯".into(),
                "花花".into(),
                "  客厅  ".into(),
            ],
            tts_gain: f32::NAN,
            night_volume_cap_enabled: true,
            night_tts_gain: f32::INFINITY,
            night_start_hour: 29,
            night_end_hour: 24,
        };
        dirty.clamp_in_place();
        assert_eq!(dirty.vad_sensitivity_pct, 100);
        assert_eq!(dirty.wake_sensitivity_pct, 100);
        assert_eq!(dirty.hangover_ms_override, Some(300));
        assert_eq!(dirty.barge_in_sensitivity_pct, 100);
        assert_eq!(dirty.follow_up_window_secs, 15);
        assert_eq!(dirty.asr_hotwords, vec!["花花", "开灯", "客厅"]);
        assert!((dirty.tts_gain - 1.10).abs() < 1e-6);
        assert!((dirty.night_tts_gain - 0.55).abs() < 1e-6);
        assert_eq!(dirty.night_start_hour, 23);
        assert_eq!(dirty.night_end_hour, 23);

        dirty.hangover_ms_override = Some(2500);
        dirty.tts_gain = 3.5;
        dirty.night_tts_gain = 0.01;
        dirty.clamp_in_place();
        assert_eq!(dirty.hangover_ms_override, Some(1500));
        assert!((dirty.tts_gain - 2.0).abs() < 1e-6);
        assert!((dirty.night_tts_gain - 0.1).abs() < 1e-6);

        dirty.tts_gain = 0.05;
        dirty.night_tts_gain = 2.5;
        dirty.clamp_in_place();
        assert!((dirty.tts_gain - 0.2).abs() < 1e-6);
        assert!((dirty.night_tts_gain - 1.5).abs() < 1e-6);
    }

    #[test]
    fn resolve_audio_params_endpoints_monotonicity_hangover_and_prompt() {
        let s0 = AudioSettings {
            vad_sensitivity_pct: 0,
            wake_sensitivity_pct: 0,
            hangover_ms_override: None,
            barge_in_enabled: true,
            barge_in_sensitivity_pct: 0,
            asr_hotwords: vec!["  花花 ".into(), "".into(), "开灯".into(), "花花".into()],
            ..AudioSettings::default()
        };
        let p0 = resolve_audio_params(&s0);
        assert!((p0.wake.wake_threshold - 0.16).abs() < 1e-6);
        assert!((p0.wake.bias_prob - 0.40).abs() < 1e-6);
        assert!((p0.wake.min_rms - 0.005).abs() < 1e-6);
        assert!((p0.wake.loose_threshold - 0.05).abs() < 1e-6);
        assert!((p0.wake.loose_score - 2.6).abs() < 1e-6);
        assert!((p0.barge_in.barge_in_rms - 0.060).abs() < 1e-6);
        assert_eq!(p0.barge_in.barge_in_chunks, 20);
        assert_eq!(p0.vad.hangover_ms, 450);
        assert_eq!(p0.asr_prompt, "花花，开灯");

        let s100 = AudioSettings {
            vad_sensitivity_pct: 100,
            wake_sensitivity_pct: 100,
            hangover_ms_override: Some(1234),
            barge_in_enabled: false,
            barge_in_sensitivity_pct: 100,
            ..AudioSettings::default()
        };
        let p100 = resolve_audio_params(&s100);
        assert!((p100.wake.wake_threshold - 0.02).abs() < 1e-6);
        assert!((p100.wake.bias_prob - 0.06).abs() < 1e-6);
        assert!((p100.wake.min_rms - 0.0008).abs() < 1e-6);
        assert!((p100.wake.loose_threshold - 0.015).abs() < 1e-6);
        assert!((p100.wake.loose_score - 4.0).abs() < 1e-6);
        assert!(!p100.barge_in.enabled);
        assert!((p100.barge_in.barge_in_rms - 0.006).abs() < 1e-6);
        assert_eq!(p100.barge_in.barge_in_chunks, 6);
        assert_eq!(p100.vad.hangover_ms, 1234);

        let mut prev = p0;
        for pct in 1..=100 {
            let cur = resolve_audio_params(&AudioSettings {
                wake_sensitivity_pct: pct,
                barge_in_sensitivity_pct: pct,
                ..AudioSettings::default()
            });
            assert!(cur.wake.wake_threshold < prev.wake.wake_threshold);
            assert!(cur.wake.bias_prob < prev.wake.bias_prob);
            assert!(cur.wake.min_rms < prev.wake.min_rms);
            assert!(cur.wake.loose_threshold < prev.wake.loose_threshold);
            assert!(cur.wake.loose_score > prev.wake.loose_score);
            assert!(cur.barge_in.barge_in_rms < prev.barge_in.barge_in_rms);
            assert!(cur.barge_in.barge_in_chunks <= prev.barge_in.barge_in_chunks);
            prev = cur;
        }
    }

    #[test]
    fn effective_tts_gain_at_hour_handles_wrapping_non_wrapping_and_disabled() {
        let mut s = AudioSettings {
            tts_gain: 1.20,
            night_volume_cap_enabled: false,
            night_tts_gain: 0.55,
            night_start_hour: 22,
            night_end_hour: 7,
            ..AudioSettings::default()
        };
        assert!((effective_tts_gain_at_hour(&s, 23) - 1.20).abs() < 1e-6);
        assert!((effective_tts_gain_at_hour(&s, 2) - 1.20).abs() < 1e-6);

        // Wrapping window 22..7
        s.night_volume_cap_enabled = true;
        assert!((effective_tts_gain_at_hour(&s, 21) - 1.20).abs() < 1e-6);
        assert!((effective_tts_gain_at_hour(&s, 22) - 0.55).abs() < 1e-6);
        assert!((effective_tts_gain_at_hour(&s, 0) - 0.55).abs() < 1e-6);
        assert!((effective_tts_gain_at_hour(&s, 6) - 0.55).abs() < 1e-6);
        assert!((effective_tts_gain_at_hour(&s, 7) - 1.20).abs() < 1e-6);

        // Cap never boosts quieter daytime tts_gain
        s.tts_gain = 0.40;
        assert!((effective_tts_gain_at_hour(&s, 23) - 0.40).abs() < 1e-6);

        // Non-wrapping window 1..6
        s.tts_gain = 1.10;
        s.night_start_hour = 1;
        s.night_end_hour = 6;
        assert!((effective_tts_gain_at_hour(&s, 0) - 1.10).abs() < 1e-6);
        assert!((effective_tts_gain_at_hour(&s, 1) - 0.55).abs() < 1e-6);
        assert!((effective_tts_gain_at_hour(&s, 5) - 0.55).abs() < 1e-6);
        assert!((effective_tts_gain_at_hour(&s, 6) - 1.10).abs() < 1e-6);

        // Equal start/end disables cap window
        s.night_start_hour = 22;
        s.night_end_hour = 22;
        assert!((effective_tts_gain_at_hour(&s, 22) - 1.10).abs() < 1e-6);
    }
}
