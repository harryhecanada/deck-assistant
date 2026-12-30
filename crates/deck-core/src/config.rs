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
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HarnessKind {
    StdioCli,
    OpenAiCompat,
    HomeAssistant,
    HermesGateway,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HarnessConfig {
    pub kind: HarnessKind,
    pub command: Option<String>,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub api_key_env: Option<String>,
    pub system_prompt: Option<String>,
    pub fast_turn_timeout_ms: u64,
    pub background_delegation: bool,
    #[serde(default)]
    pub hermes_home: Option<String>,
    #[serde(default)]
    pub session_idle_secs: Option<u64>,
    #[serde(default)]
    pub adapter_options: BTreeMap<String, toml::Value>,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            kind: HarnessKind::StdioCli,
            command: Some("cat".into()),
            args: Vec::new(),
            env: BTreeMap::new(),
            base_url: None,
            model: None,
            api_key_env: None,
            system_prompt: None,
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
}

impl Default for WebConfig {
    fn default() -> Self {
        Self {
            bind: "0.0.0.0:8930".into(),
            ui_dir: None,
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
        assert_eq!(cfg.web.bind, "0.0.0.0:8930");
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
}
