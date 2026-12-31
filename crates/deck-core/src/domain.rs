use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::HarnessKind;
use crate::state::AssistantState;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimerStatus {
    Running,
    Paused,
    Ringing,
    Dismissed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Timer {
    pub id: String,
    pub label: String,
    pub duration_secs: u64,
    pub remaining_secs: u64,
    pub status: TimerStatus,
    pub created_at_unix: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Alarm {
    pub id: String,
    pub label: String,
    pub hour: u8,
    pub minute: u8,
    pub enabled: bool,
    pub days: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceState {
    pub brightness_pct: u8,
    pub volume_pct: u8,
    pub speaker_muted: bool,
    pub mic_muted: bool,
    pub dnd: bool,
    pub night_mode: bool,
}

impl Default for DeviceState {
    fn default() -> Self {
        Self {
            brightness_pct: 75,
            volume_pct: 60,
            speaker_muted: false,
            mic_muted: false,
            dnd: false,
            night_mode: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmartDomain {
    Light,
    Climate,
    Switch,
    MediaPlayer,
    Vacuum,
    Weather,
    Calendar,
    Script,
}

impl SmartDomain {
    pub fn as_ha_domain(self) -> &'static str {
        match self {
            Self::Light => "light",
            Self::Climate => "climate",
            Self::Switch => "switch",
            Self::MediaPlayer => "media_player",
            Self::Vacuum => "vacuum",
            Self::Weather => "weather",
            Self::Calendar => "calendar",
            Self::Script => "script",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmartEntity {
    pub entity_id: String,
    pub domain: SmartDomain,
    pub name: String,
    pub room: String,
    pub state: String,
    pub attributes: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConversationTurn {
    pub id: u64,
    pub role: String,
    pub text: String,
    pub source: String,
    pub timestamp_unix: u64,
}

pub const API_VERSION: u32 = 1;

fn default_api_version() -> u32 {
    API_VERSION
}

fn default_active_avatar() -> String {
    "orb".into()
}

fn default_avatar_emotion() -> String {
    "neutral".into()
}

fn default_avatar_fps_cap() -> u32 {
    30
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct AvatarLayers {
    pub idle: Option<String>,
    pub listening: Option<String>,
    pub speaking: Option<String>,
    pub working: Option<String>,
    #[serde(default)]
    pub emotions: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AvatarManifest {
    pub id: String,
    pub name: String,
    pub kind: String,
    #[serde(default)]
    pub builtin: bool,
    #[serde(default)]
    pub entry: Option<String>,
    #[serde(default = "default_avatar_fps_cap")]
    pub fps_cap: u32,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub layers: Option<AvatarLayers>,
}

pub type AvatarInfo = AvatarManifest;

pub const ALLOWED_EMOTIONS: &[&str] = &[
    "neutral",
    "happy",
    "curious",
    "working",
    "sad",
    "surprised",
    "thinking",
    "excited",
];

pub const ALLOWED_VOCAL_CUES: &[&str] = &["sigh", "laugh"];

pub fn is_safe_avatar_id(id: &str) -> bool {
    !id.is_empty()
        && id != "."
        && !id.contains('/')
        && !id.contains('\\')
        && !id.contains("..")
        && !id.contains('\0')
}

pub fn extract_emotion_tag(text: &str) -> (Option<String>, String) {
    let mut rest = text.trim_start();
    let mut first_tag: Option<String> = None;

    loop {
        let (close_ch, after_open) = if let Some(s) = rest.strip_prefix('[') {
            (']', s)
        } else if let Some(s) = rest.strip_prefix('【') {
            ('】', s)
        } else {
            break;
        };

        let Some(end_idx) = after_open.find(close_ch) else {
            break;
        };
        let tag = after_open[..end_idx].trim().to_ascii_lowercase();
        if !ALLOWED_EMOTIONS.contains(&tag.as_str()) {
            break;
        }
        if first_tag.is_none() {
            first_tag = Some(tag);
        }
        rest = after_open[end_idx + close_ch.len_utf8()..].trim_start();
    }

    match first_tag {
        Some(tag) => (Some(tag), rest.trim().to_string()),
        None => (None, text.to_string()),
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TrainingStatus {
    pub available: bool,
    pub enabled: bool,
    pub clips_count: usize,
    pub disk_mb: f32,
    pub inbox_dir: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiSnapshot {
    #[serde(default = "default_api_version")]
    pub api_version: u32,
    pub assistant_state: AssistantState,
    pub audio_rms_db: f32,
    pub audio_level: f32,
    pub watchdog_health: String,
    pub device: DeviceState,
    pub timers: Vec<Timer>,
    pub alarms: Vec<Alarm>,
    pub entities: Vec<SmartEntity>,
    pub conversation: Vec<ConversationTurn>,
    pub session: String,
    pub uptime_secs: u64,
    pub harness_kind: HarnessKind,
    pub ha_connected: bool,
    pub ha_url: Option<String>,
    pub media_ducked: bool,
    #[serde(default)]
    pub training: TrainingStatus,
    #[serde(default)]
    pub followup_until_unix: Option<u64>,
    #[serde(default = "default_active_avatar")]
    pub active_avatar: String,
    #[serde(default = "default_avatar_emotion")]
    pub avatar_emotion: String,
    #[serde(default)]
    pub ambient_lux: Option<f32>,
    #[serde(default)]
    pub suggested_theme: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ui_snapshot_serializes_cleanly() {
        let snap = UiSnapshot {
            api_version: API_VERSION,
            assistant_state: AssistantState::Idle,
            audio_rms_db: -48.0,
            audio_level: 0.1,
            watchdog_health: "healthy".into(),
            device: DeviceState::default(),
            timers: vec![Timer {
                id: "t1".into(),
                label: "Tea".into(),
                duration_secs: 180,
                remaining_secs: 120,
                status: TimerStatus::Running,
                created_at_unix: 1_700_000_000,
            }],
            alarms: vec![Alarm {
                id: "a1".into(),
                label: "Morning".into(),
                hour: 7,
                minute: 30,
                enabled: true,
                days: vec!["mon".into(), "tue".into()],
            }],
            entities: vec![SmartEntity {
                entity_id: "light.living_room".into(),
                domain: SmartDomain::Light,
                name: "Living Room".into(),
                room: "Living Room".into(),
                state: "on".into(),
                attributes: json!({ "brightness_pct": 80 }),
            }],
            conversation: vec![],
            session: "assistant".into(),
            uptime_secs: 10,
            harness_kind: HarnessKind::StdioCli,
            ha_connected: false,
            ha_url: None,
            media_ducked: false,
            training: TrainingStatus::default(),
            followup_until_unix: None,
            active_avatar: "orb".into(),
            avatar_emotion: "neutral".into(),
            ambient_lux: None,
            suggested_theme: None,
        };
        let raw = serde_json::to_string(&snap).unwrap();
        let parsed: UiSnapshot = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed.api_version, API_VERSION);
        assert_eq!(parsed.timers[0].status, TimerStatus::Running);
        assert_eq!(parsed.entities[0].domain, SmartDomain::Light);
        assert_eq!(parsed.active_avatar, "orb");
        assert_eq!(parsed.avatar_emotion, "neutral");
    }

    #[test]
    fn extract_emotion_tag_parses_allowed_leading_tags() {
        assert_eq!(
            extract_emotion_tag("[happy] Good morning!"),
            (Some("happy".into()), "Good morning!".into())
        );
        assert_eq!(
            extract_emotion_tag("  [EXCITED]   Let's go!  "),
            (Some("excited".into()), "Let's go!".into())
        );
        assert_eq!(
            extract_emotion_tag("[Thinking] Let me check."),
            (Some("thinking".into()), "Let me check.".into())
        );
        assert_eq!(
            extract_emotion_tag("[unknown] Keep this text."),
            (None, "[unknown] Keep this text.".into())
        );
        assert_eq!(
            extract_emotion_tag("No tag here [happy]"),
            (None, "No tag here [happy]".into())
        );
        assert_eq!(
            extract_emotion_tag("[happy]"),
            (Some("happy".into()), "".into())
        );
        assert_eq!(
            extract_emotion_tag("Plain reply."),
            (None, "Plain reply.".into())
        );
        assert_eq!(
            extract_emotion_tag("【happy】 Hello!"),
            (Some("happy".into()), "Hello!".into())
        );
        assert_eq!(
            extract_emotion_tag("[happy] [curious] Double tag!"),
            (Some("happy".into()), "Double tag!".into())
        );
        assert_eq!(
            extract_emotion_tag("[excited]【thinking】Mixed brackets."),
            (Some("excited".into()), "Mixed brackets.".into())
        );
        assert_eq!(
            extract_emotion_tag("[happy】 Mismatched."),
            (None, "[happy】 Mismatched.".into())
        );
        assert_eq!(
            extract_emotion_tag("[unknown] [happy] Keep both."),
            (None, "[unknown] [happy] Keep both.".into())
        );
        assert_eq!(
            extract_emotion_tag("[happy] [unknown] Keep second."),
            (Some("happy".into()), "[unknown] Keep second.".into())
        );
    }

    #[test]
    fn is_safe_avatar_id_rejects_traversal() {
        assert!(is_safe_avatar_id("neko"));
        assert!(is_safe_avatar_id("my-bot_2"));
        assert!(!is_safe_avatar_id(""));
        assert!(!is_safe_avatar_id("."));
        assert!(!is_safe_avatar_id(".."));
        assert!(!is_safe_avatar_id("a/b"));
        assert!(!is_safe_avatar_id("a\\b"));
        assert!(!is_safe_avatar_id("a..b"));
        assert!(!is_safe_avatar_id("a\0b"));
    }

    #[test]
    fn avatar_manifest_defaults_optional_fields() {
        let raw = r#"{"id":"my-bot","name":"My Bot","kind":"iframe","entry":"index.html"}"#;
        let manifest: AvatarManifest = serde_json::from_str(raw).unwrap();
        assert_eq!(manifest.id, "my-bot");
        assert_eq!(manifest.name, "My Bot");
        assert_eq!(manifest.kind, "iframe");
        assert!(!manifest.builtin);
        assert_eq!(manifest.entry.as_deref(), Some("index.html"));
        assert_eq!(manifest.fps_cap, 30);
        assert_eq!(manifest.description, "");
        assert!(manifest.layers.is_none());
    }

    #[test]
    fn avatar_layers_deserializes_with_and_without_emotions() {
        let without_emotions = r#"{"idle":"idle.png","speaking":"speak.gif"}"#;
        let parsed: AvatarLayers = serde_json::from_str(without_emotions).unwrap();
        assert_eq!(parsed.idle.as_deref(), Some("idle.png"));
        assert_eq!(parsed.speaking.as_deref(), Some("speak.gif"));
        assert!(parsed.emotions.is_empty());

        let with_emotions = r#"{
            "idle": "idle.png",
            "emotions": {
                "happy": "happy.png",
                "curious": "curious.png",
                "surprised": "surprised.png",
                "sad": "sad.png"
            }
        }"#;
        let parsed_with: AvatarLayers = serde_json::from_str(with_emotions).unwrap();
        assert_eq!(parsed_with.idle.as_deref(), Some("idle.png"));
        assert_eq!(parsed_with.emotions.len(), 4);
        assert_eq!(
            parsed_with.emotions.get("happy").map(String::as_str),
            Some("happy.png")
        );
        assert_eq!(
            parsed_with.emotions.get("sad").map(String::as_str),
            Some("sad.png")
        );
    }
}
