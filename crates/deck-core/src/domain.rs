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
        };
        let raw = serde_json::to_string(&snap).unwrap();
        let parsed: UiSnapshot = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed.api_version, API_VERSION);
        assert_eq!(parsed.timers[0].status, TimerStatus::Running);
        assert_eq!(parsed.entities[0].domain, SmartDomain::Light);
    }
}
