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
        speech_rms_threshold: 0.012 - 0.010 * s,
        vad_energy_db: -26.0 - 22.0 * s,
        wake_threshold: 0.20 - 0.18 * s,
        min_speech_ms: (300.0 - 160.0 * s).round() as u32,
        hangover_ms: (450.0 + 450.0 * s).round() as u32,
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
        assert!((p0.speech_rms_threshold - 0.012).abs() < 1e-6);
        assert!((p0.vad_energy_db - (-26.0)).abs() < 1e-6);
        assert!((p0.wake_threshold - 0.20).abs() < 1e-6);
        assert_eq!(p0.min_speech_ms, 300);
        assert_eq!(p0.hangover_ms, 450);

        let p50 = vad_params_from_sensitivity(50);
        assert_eq!(p50.sensitivity_pct, 50);
        assert!((p50.start_threshold - 0.60).abs() < 1e-6);
        assert!((p50.keep_threshold - 0.30).abs() < 1e-6);
        assert!((p50.speech_rms_threshold - 0.007).abs() < 1e-6);
        assert!((p50.vad_energy_db - (-37.0)).abs() < 1e-6);
        assert!((p50.wake_threshold - 0.11).abs() < 1e-6);
        assert_eq!(p50.min_speech_ms, 220);
        assert_eq!(p50.hangover_ms, 675);

        let p100 = vad_params_from_sensitivity(100);
        assert_eq!(p100.sensitivity_pct, 100);
        assert!((p100.start_threshold - 0.35).abs() < 1e-6);
        assert!((p100.keep_threshold - 0.15).abs() < 1e-6);
        assert!((p100.speech_rms_threshold - 0.002).abs() < 1e-6);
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
}
