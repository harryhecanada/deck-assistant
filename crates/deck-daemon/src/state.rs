use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use deck_audio_in::{ChimeKind, ChimePlayer};
use deck_core::{
    Alarm, AppConfig, AssistantState, ConversationTurn, DeviceState, HarnessKind, SmartDomain,
    SmartEntity, Timer, TimerStatus, TrainingConfig, TrainingStatus, TtsConfig, UiSnapshot,
    API_VERSION,
};
use deck_harness::AgentHarness;
use deck_session::detect_current_session;
use serde::Serialize;
use serde_json::json;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, Mutex, Notify, RwLock};

use crate::hardware;

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsMessage {
    Snapshot {
        snapshot: UiSnapshot,
    },
    AudioTick {
        audio_rms_db: f32,
        audio_level: f32,
        assistant_state: AssistantState,
        watchdog_health: String,
    },
    HarnessDelta {
        turn_id: u64,
        delta: String,
    },
    HarnessDone {
        turn_id: u64,
        reply: String,
    },
    TimerRinging {
        timer: Timer,
    },
}

pub struct HubState {
    pub assistant_state: AssistantState,
    pub audio_rms_db: f32,
    pub audio_level: f32,
    pub watchdog_health: String,
    pub device: DeviceState,
    pub timers: Vec<Timer>,
    pub alarms: Vec<Alarm>,
    pub entities: Vec<SmartEntity>,
    pub conversation: Vec<ConversationTurn>,
    pub ha_url: Option<String>,
    pub ha_token: Option<String>,
    pub media_ducked: bool,
    pub followup_until_unix: Option<u64>,
    pub next_timer_id: u64,
    pub next_turn_id: u64,
}

pub struct AppState {
    pub hub: RwLock<HubState>,
    pub started_at: Instant,
    pub harness: Arc<dyn AgentHarness>,
    pub harness_kind: HarnessKind,
    pub duck_media_cmd: Option<String>,
    pub unduck_media_cmd: Option<String>,
    pub chimes: ChimePlayer,
    pub http: reqwest::Client,
    pub ws_tx: broadcast::Sender<WsMessage>,
    pub hardware_enabled: bool,
    pub ui_dir: Option<String>,
    pub training_cfg: TrainingConfig,
    pub training_child: Mutex<Option<Child>>,
    pub tts_cfg: TtsConfig,
    pub tts_gen: AtomicU64,
    pub tts_cancel: Notify,
}

impl AppState {
    pub fn new(
        cfg: &AppConfig,
        harness: Box<dyn AgentHarness>,
        hardware_enabled: bool,
    ) -> Arc<Self> {
        let (ws_tx, _) = broadcast::channel(128);
        let ha_url = cfg
            .home_assistant
            .url
            .clone()
            .filter(|s| !s.trim().is_empty());
        let ha_token = cfg
            .home_assistant
            .token
            .clone()
            .filter(|s| !s.trim().is_empty());

        let hub = HubState {
            assistant_state: AssistantState::Idle,
            audio_rms_db: -60.0,
            audio_level: 0.0,
            watchdog_health: "healthy".into(),
            device: DeviceState::default(),
            timers: Vec::new(),
            alarms: demo_alarms(),
            entities: demo_entities(),
            conversation: vec![ConversationTurn {
                id: 1,
                role: "assistant".into(),
                text: "Deck Assistant ready. Say \"Hey Deck\" or tap below to ask anything.".into(),
                source: "local".into(),
                timestamp_unix: unix_now(),
            }],
            ha_url,
            ha_token,
            media_ducked: false,
            followup_until_unix: None,
            next_timer_id: 1,
            next_turn_id: 2,
        };

        let ui_dir = cfg
            .web
            .ui_dir
            .clone()
            .filter(|s| !s.trim().is_empty());

        Arc::new(Self {
            hub: RwLock::new(hub),
            started_at: Instant::now(),
            harness: Arc::from(harness),
            harness_kind: cfg.harness.kind,
            duck_media_cmd: cfg.audio.duck_media_cmd.clone(),
            unduck_media_cmd: cfg.audio.unduck_media_cmd.clone(),
            chimes: ChimePlayer::new(hardware_enabled),
            http: reqwest::Client::new(),
            ws_tx,
            hardware_enabled,
            ui_dir,
            training_cfg: cfg.training.clone(),
            training_child: Mutex::new(None),
            tts_cfg: cfg.tts.clone(),
            tts_gen: AtomicU64::new(0),
            tts_cancel: Notify::new(),
        })
    }

    pub async fn training_status(&self) -> TrainingStatus {
        let available = self
            .training_cfg
            .command
            .as_deref()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);

        let enabled = {
            let mut guard = self.training_child.lock().await;
            match guard.as_mut() {
                Some(child) => match child.try_wait() {
                    Ok(None) => true,
                    _ => {
                        *guard = None;
                        false
                    }
                },
                None => false,
            }
        };

        let mut clips_count = 0usize;
        let mut total_bytes = 0u64;
        if let Some(dir) = self
            .training_cfg
            .inbox_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if !path.is_file() {
                        continue;
                    }
                    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                        continue;
                    };
                    if name.starts_with("utt_") && name.ends_with(".wav") {
                        clips_count += 1;
                        if let Ok(meta) = entry.metadata() {
                            total_bytes += meta.len();
                        }
                    } else if name.starts_with("utt_") && name.ends_with(".json") {
                        if let Ok(meta) = entry.metadata() {
                            total_bytes += meta.len();
                        }
                    }
                }
            }
        }

        let disk_mb = (total_bytes as f64 / (1024.0 * 1024.0)) as f32;
        TrainingStatus {
            available,
            enabled,
            clips_count,
            disk_mb,
            inbox_dir: self.training_cfg.inbox_dir.clone(),
        }
    }

    pub async fn set_training_enabled(&self, enabled: bool) -> Result<TrainingStatus, String> {
        if enabled {
            let cmd = self
                .training_cfg
                .command
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "training mode is not configured".to_string())?;

            {
                let mut guard = self.training_child.lock().await;
                if let Some(child) = guard.as_mut() {
                    if matches!(child.try_wait(), Ok(None)) {
                        drop(guard);
                        return Ok(self.training_status().await);
                    }
                    *guard = None;
                }

                if let Some(dir) = self
                    .training_cfg
                    .inbox_dir
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    std::fs::create_dir_all(dir)
                        .map_err(|e| format!("failed to create training inbox_dir {dir}: {e}"))?;
                }

                let child = Command::new(cmd)
                    .args(&self.training_cfg.args)
                    .kill_on_drop(true)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .map_err(|e| format!("failed to spawn training command '{cmd}': {e}"))?;
                *guard = Some(child);
            }
        } else {
            let maybe_child = {
                let mut guard = self.training_child.lock().await;
                guard.take()
            };
            if let Some(mut child) = maybe_child {
                let _ = child.kill().await;
                let _ = child.wait().await;
            }
        }

        Ok(self.training_status().await)
    }

    pub async fn snapshot(&self) -> UiSnapshot {
        let training = self.training_status().await;
        let hub = self.hub.read().await;
        let session = detect_current_session()
            .map(|m| m.as_str().to_string())
            .unwrap_or_else(|| "unknown".into());
        let ha_connected = hub
            .ha_url
            .as_deref()
            .map(|u| !u.is_empty())
            .unwrap_or(false)
            && hub
                .ha_token
                .as_deref()
                .map(|t| !t.is_empty())
                .unwrap_or(false);

        UiSnapshot {
            api_version: API_VERSION,
            assistant_state: hub.assistant_state,
            audio_rms_db: hub.audio_rms_db,
            audio_level: hub.audio_level,
            watchdog_health: hub.watchdog_health.clone(),
            device: hub.device.clone(),
            timers: hub.timers.clone(),
            alarms: hub.alarms.clone(),
            entities: hub.entities.clone(),
            conversation: hub.conversation.clone(),
            session,
            uptime_secs: self.started_at.elapsed().as_secs(),
            harness_kind: self.harness_kind,
            ha_connected,
            ha_url: hub.ha_url.clone(),
            media_ducked: hub.media_ducked,
            training,
            followup_until_unix: hub.followup_until_unix,
        }
    }

    pub async fn broadcast_snapshot(&self) {
        let snap = self.snapshot().await;
        let _ = self.ws_tx.send(WsMessage::Snapshot { snapshot: snap });
    }

    pub async fn push_turn(&self, role: &str, text: String, source: &str) -> u64 {
        let mut hub = self.hub.write().await;
        let id = hub.next_turn_id;
        hub.next_turn_id += 1;
        hub.conversation.push(ConversationTurn {
            id,
            role: role.into(),
            text,
            source: source.into(),
            timestamp_unix: unix_now(),
        });
        if hub.conversation.len() > 40 {
            let overflow = hub.conversation.len() - 40;
            hub.conversation.drain(0..overflow);
        }
        id
    }

    pub async fn create_timer(&self, label: String, duration_secs: u64) -> Timer {
        let mut hub = self.hub.write().await;
        let id = format!("timer-{}", hub.next_timer_id);
        hub.next_timer_id += 1;
        let dur = duration_secs.max(1);
        let timer = Timer {
            id,
            label: if label.trim().is_empty() {
                "Timer".into()
            } else {
                label.trim().to_string()
            },
            duration_secs: dur,
            remaining_secs: dur,
            status: TimerStatus::Running,
            created_at_unix: unix_now(),
        };
        hub.timers.push(timer.clone());
        timer
    }

    pub async fn duck_media(&self) {
        {
            let mut hub = self.hub.write().await;
            hub.media_ducked = true;
        }
        if self.hardware_enabled {
            hardware::run_media_hook(self.duck_media_cmd.as_deref()).await;
        }
    }

    pub async fn unduck_media(&self) {
        {
            let mut hub = self.hub.write().await;
            hub.media_ducked = false;
        }
        if self.hardware_enabled {
            hardware::run_media_hook(self.unduck_media_cmd.as_deref()).await;
        }
    }

    pub fn play_chime(&self, kind: ChimeKind) {
        self.chimes.play(kind);
    }

    pub async fn stop_speaking(&self) {
        self.tts_gen.fetch_add(1, Ordering::SeqCst);
        self.tts_cancel.notify_waiters();
    }

    pub async fn speak_text(self: &Arc<Self>, text: String) {
        if !self.hardware_enabled || text.trim().is_empty() {
            return;
        }
        let Some(cmd) = self
            .tts_cfg
            .command
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
        else {
            return;
        };
        {
            let hub = self.hub.read().await;
            if hub.device.speaker_muted || hub.device.dnd {
                return;
            }
        }
        self.stop_speaking().await;
        let gen = self.tts_gen.load(Ordering::SeqCst);
        let clauses = split_into_clauses(&text);
        if clauses.is_empty() {
            return;
        }
        let args = self.tts_cfg.args.clone();
        let state = Arc::clone(self);
        tokio::spawn(async move {
            for clause in clauses {
                let notified = state.tts_cancel.notified();
                tokio::pin!(notified);
                if state.tts_gen.load(Ordering::SeqCst) != gen {
                    break;
                }
                let mut child = match Command::new(&cmd)
                    .args(&args)
                    .kill_on_drop(true)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                {
                    Ok(c) => c,
                    Err(e) => {
                        tracing::warn!(command = %cmd, error = %e, "failed to spawn TTS command");
                        return;
                    }
                };
                if let Some(mut stdin) = child.stdin.take() {
                    if let Err(e) = stdin.write_all(clause.as_bytes()).await {
                        tracing::warn!(command = %cmd, error = %e, "failed to write TTS text to stdin");
                    }
                    let _ = stdin.shutdown().await;
                    drop(stdin);
                }
                tokio::select! {
                    res = child.wait() => {
                        match res {
                            Ok(status) if !status.success() => {
                                tracing::warn!(command = %cmd, status = %status, "TTS command exited non-zero");
                            }
                            Ok(_) => {}
                            Err(e) => {
                                tracing::warn!(command = %cmd, error = %e, "failed waiting for TTS command");
                            }
                        }
                    }
                    _ = &mut notified => {
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                        break;
                    }
                }
            }
        });
    }

    pub async fn tick_timers_once(&self) {
        let mut newly_ringing = Vec::new();
        let mut changed = false;
        {
            let mut hub = self.hub.write().await;
            for t in &mut hub.timers {
                if t.status == TimerStatus::Running {
                    changed = true;
                    if t.remaining_secs > 1 {
                        t.remaining_secs -= 1;
                    } else {
                        t.remaining_secs = 0;
                        t.status = TimerStatus::Ringing;
                        newly_ringing.push(t.clone());
                    }
                }
            }
        }
        for timer in &newly_ringing {
            self.play_chime(ChimeKind::TimerAlarm);
            let _ = self.ws_tx.send(WsMessage::TimerRinging {
                timer: timer.clone(),
            });
        }
        if changed {
            self.broadcast_snapshot().await;
        }
    }
}

pub fn split_into_clauses(text: &str) -> Vec<String> {
    let mut clauses = Vec::new();
    let mut buf = String::new();

    for ch in text.chars() {
        match ch {
            '\n' => {
                let trimmed = buf.trim();
                if !trimmed.is_empty() {
                    clauses.push(trimmed.to_string());
                }
                buf.clear();
            }
            '。' | '！' | '？' | '；' | '.' | '!' | '?' | ';' => {
                buf.push(ch);
                let trimmed = buf.trim();
                if !trimmed.is_empty() {
                    clauses.push(trimmed.to_string());
                }
                buf.clear();
            }
            ',' | '，' => {
                buf.push(ch);
                if buf.chars().count() >= 12 {
                    let trimmed = buf.trim();
                    if !trimmed.is_empty() {
                        clauses.push(trimmed.to_string());
                    }
                    buf.clear();
                }
            }
            _ => buf.push(ch),
        }
    }

    let trimmed = buf.trim();
    if !trimmed.is_empty() {
        clauses.push(trimmed.to_string());
    }

    clauses
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn demo_alarms() -> Vec<Alarm> {
    vec![
        Alarm {
            id: "alarm-1".into(),
            label: "Weekday Wakeup".into(),
            hour: 7,
            minute: 30,
            enabled: true,
            days: vec![
                "mon".into(),
                "tue".into(),
                "wed".into(),
                "thu".into(),
                "fri".into(),
            ],
        },
        Alarm {
            id: "alarm-2".into(),
            label: "Weekend".into(),
            hour: 9,
            minute: 0,
            enabled: false,
            days: vec!["sat".into(), "sun".into()],
        },
    ]
}

fn demo_entities() -> Vec<SmartEntity> {
    vec![
        SmartEntity {
            entity_id: "light.living_room".into(),
            domain: SmartDomain::Light,
            name: "Living Room".into(),
            room: "Living Room".into(),
            state: "on".into(),
            attributes: json!({ "brightness_pct": 80, "color_temp": 3200 }),
        },
        SmartEntity {
            entity_id: "light.kitchen".into(),
            domain: SmartDomain::Light,
            name: "Kitchen Counter".into(),
            room: "Kitchen".into(),
            state: "on".into(),
            attributes: json!({ "brightness_pct": 65, "color_temp": 4000 }),
        },
        SmartEntity {
            entity_id: "light.bedroom".into(),
            domain: SmartDomain::Light,
            name: "Bedroom Strip".into(),
            room: "Bedroom".into(),
            state: "off".into(),
            attributes: json!({ "brightness_pct": 40, "color_temp": 2700 }),
        },
        SmartEntity {
            entity_id: "light.desk".into(),
            domain: SmartDomain::Light,
            name: "Desk Lamp".into(),
            room: "Office".into(),
            state: "on".into(),
            attributes: json!({ "brightness_pct": 90, "color_temp": 4500 }),
        },
        SmartEntity {
            entity_id: "climate.home".into(),
            domain: SmartDomain::Climate,
            name: "Home Thermostat".into(),
            room: "Living Room".into(),
            state: "heat".into(),
            attributes: json!({
                "current_temperature": 21.5,
                "temperature": 22.0,
                "unit": "°C",
                "hvac_modes": ["off", "heat", "cool", "auto"]
            }),
        },
        SmartEntity {
            entity_id: "switch.coffee_maker".into(),
            domain: SmartDomain::Switch,
            name: "Coffee Maker".into(),
            room: "Kitchen".into(),
            state: "off".into(),
            attributes: json!({}),
        },
        SmartEntity {
            entity_id: "switch.air_purifier".into(),
            domain: SmartDomain::Switch,
            name: "Air Purifier".into(),
            room: "Living Room".into(),
            state: "on".into(),
            attributes: json!({}),
        },
        SmartEntity {
            entity_id: "switch.desk_fan".into(),
            domain: SmartDomain::Switch,
            name: "Desk Fan".into(),
            room: "Office".into(),
            state: "off".into(),
            attributes: json!({}),
        },
        SmartEntity {
            entity_id: "media_player.living_room".into(),
            domain: SmartDomain::MediaPlayer,
            name: "Living Room Speaker".into(),
            room: "Living Room".into(),
            state: "playing".into(),
            attributes: json!({
                "media_title": "Midnight Synthwave",
                "media_artist": "Deck Radio",
                "volume_level": 0.60,
                "track_index": 0,
                "playlist": [
                    { "title": "Midnight Synthwave", "artist": "Deck Radio" },
                    { "title": "Rainy Kyoto Lofi", "artist": "Ambient Flow" },
                    { "title": "Neon Horizon", "artist": "Analog Drift" }
                ]
            }),
        },
        SmartEntity {
            entity_id: "media_player.bedroom".into(),
            domain: SmartDomain::MediaPlayer,
            name: "Bedroom Display".into(),
            room: "Bedroom".into(),
            state: "paused".into(),
            attributes: json!({
                "media_title": "Soft Rain on Glass",
                "media_artist": "Sleep Collective",
                "volume_level": 0.40,
                "track_index": 0,
                "playlist": [
                    { "title": "Soft Rain on Glass", "artist": "Sleep Collective" },
                    { "title": "Deep Forest Wind", "artist": "Nature Tape" }
                ]
            }),
        },
        SmartEntity {
            entity_id: "vacuum.roborock".into(),
            domain: SmartDomain::Vacuum,
            name: "RoboVac".into(),
            room: "Hallway".into(),
            state: "docked".into(),
            attributes: json!({ "battery_level": 94, "fan_speed": "Balanced" }),
        },
        SmartEntity {
            entity_id: "weather.home".into(),
            domain: SmartDomain::Weather,
            name: "Local Weather".into(),
            room: "Outside".into(),
            state: "partlycloudy".into(),
            attributes: json!({
                "condition_label": "Partly Cloudy",
                "temperature": 19,
                "unit": "°C",
                "humidity": 58,
                "wind_kmh": 11,
                "high": 22,
                "low": 14,
                "forecast": [
                    { "day": "Today", "high": 22, "low": 14, "cond": "Partly Cloudy" },
                    { "day": "Thu", "high": 24, "low": 15, "cond": "Sunny" },
                    { "day": "Fri", "high": 18, "low": 12, "cond": "Showers" }
                ]
            }),
        },
        SmartEntity {
            entity_id: "calendar.personal".into(),
            domain: SmartDomain::Calendar,
            name: "Schedule".into(),
            room: "Home".into(),
            state: "on".into(),
            attributes: json!({
                "events": [
                    { "time": "10:00", "title": "Daily Standup", "location": "Desk" },
                    { "time": "13:30", "title": "Design Review", "location": "Office" },
                    { "time": "18:30", "title": "Dinner Prep", "location": "Kitchen" }
                ]
            }),
        },
        SmartEntity {
            entity_id: "script.good_morning".into(),
            domain: SmartDomain::Script,
            name: "Good Morning".into(),
            room: "Scene".into(),
            state: "off".into(),
            attributes: json!({ "description": "Warm lights 80%, coffee on, read weather" }),
        },
        SmartEntity {
            entity_id: "script.movie_night".into(),
            domain: SmartDomain::Script,
            name: "Movie Night".into(),
            room: "Scene".into(),
            state: "off".into(),
            attributes: json!({ "description": "Dim living room to 20%, kitchen off" }),
        },
        SmartEntity {
            entity_id: "script.goodnight".into(),
            domain: SmartDomain::Script,
            name: "Goodnight".into(),
            room: "Scene".into(),
            state: "off".into(),
            attributes: json!({ "description": "All lights off, thermostat 19°C, DND on" }),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_into_clauses_handles_punctuation_newlines_and_short_commas() {
        assert!(split_into_clauses("").is_empty());
        assert!(split_into_clauses("   \n  ").is_empty());

        assert_eq!(
            split_into_clauses("好的，没问题。下一句！真的吗？"),
            vec!["好的，没问题。", "下一句！", "真的吗？"]
        );

        assert_eq!(
            split_into_clauses("First sentence. Second sentence!\nThird line; Fourth?"),
            vec![
                "First sentence.",
                "Second sentence!",
                "Third line;",
                "Fourth?"
            ]
        );

        assert_eq!(
            split_into_clauses("This is a long enough clause, and then the rest."),
            vec![
                "This is a long enough clause,",
                "and then the rest."
            ]
        );

        assert_eq!(
            split_into_clauses("Short, kept together."),
            vec!["Short, kept together."]
        );
    }
}
