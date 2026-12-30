use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use deck_audio_in::{ChimeKind, ChimePlayer};
use deck_core::{
    extract_emotion_tag, is_safe_avatar_id, resolve_audio_params, Alarm, AppConfig,
    ArbiterDecision, AssistantState, AudioSettings, AudioSettingsPatch, ControlFrame,
    ConversationTurn, CursorSnapshot, DeviceState, FloorArbiter, FloorControlStateMachine,
    FloorEvent, FloorState, HarnessKind, ReasonerUpdateData, ResolvedAudioParams,
    SharedBeliefState, SmartDomain, SmartEntity, Timer, TimerStatus, TrainingConfig,
    TrainingStatus, TtsConfig, UiSnapshot, VadSensitivityParams, API_VERSION,
    DEFAULT_ACTIVE_WINDOW_SECS,
};
use deck_harness::{AgentHarness, ApprovalRequest};
use deck_session::detect_current_session;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, mpsc, Mutex, Notify, RwLock};

use crate::hardware;
use crate::hs_services::HsServicesClient;
use crate::plans::{Plan, PlanStore};
use crate::voice_feedback::VoiceFeedbackRuntime;

const MAX_PENDING_APPROVALS: usize = 32;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PendingApproval {
    pub request_id: String,
    pub session_id: String,
    pub command: String,
    pub description: String,
    pub choices: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub risk: Option<String>,
    #[serde(default)]
    pub smart_denied: bool,
    pub ts: f64,
}

impl PendingApproval {
    pub fn from_request(req: ApprovalRequest, ts: f64) -> Self {
        Self {
            request_id: req.request_id,
            session_id: req.session_id,
            command: req.command,
            description: req.description,
            choices: req.choices,
            tool_name: req.tool_name,
            kind: req.kind,
            risk: req.risk,
            smart_denied: req.smart_denied,
            ts,
        }
    }
}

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
        #[serde(default)]
        avatar_emotion: Option<String>,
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
    VoiceEvent {
        event: String,
        ts: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        brightness_pct: Option<u8>,
    },
    VadConfig {
        sensitivity_pct: u8,
        params: VadSensitivityParams,
    },
    AudioSettings {
        settings: AudioSettings,
        params: ResolvedAudioParams,
    },
    FloorState {
        floor_state: FloorState,
        assistant_state: AssistantState,
        topic_epoch: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_turn_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_window_deadline: Option<f64>,
    },
    VoiceFeedback {
        turn_id: u64,
        stage: String,
        elapsed_ms: u64,
        attempt: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        text: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cue: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        next_delay_ms: Option<u64>,
    },
    ApprovalRequest {
        approval: PendingApproval,
    },
    ApprovalResolved {
        request_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        choice: Option<String>,
        resolved: usize,
    },
    PlanUpdated {
        plan: Plan,
    },
    PlanCleared {
        plan_id: String,
    },
}

#[derive(Default)]
pub struct ContinuousVoiceRuntime {
    pub fsm: FloorControlStateMachine,
    pub belief: SharedBeliefState,
    pub last_cursor: Option<CursorSnapshot>,
    pub last_barge_in_suspect_ts: Option<f64>,
}

impl ContinuousVoiceRuntime {
    fn floor_broadcast_key(&self) -> (FloorState, Option<String>, Option<f64>) {
        (
            self.fsm.state,
            self.fsm.active_turn_id.clone(),
            self.fsm.active_window_deadline,
        )
    }

    fn floor_state_ws_message(&self) -> WsMessage {
        WsMessage::FloorState {
            floor_state: self.fsm.state,
            assistant_state: self.fsm.state.to_assistant_state(),
            topic_epoch: self.fsm.topic_epoch,
            active_turn_id: self.fsm.active_turn_id.clone(),
            active_window_deadline: self.fsm.active_window_deadline,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ControlFrameResult {
    pub ok: bool,
    pub kind: &'static str,
    pub decision: Option<ArbiterDecision>,
    pub decision_floor_state: FloorState,
    pub floor_state: FloorState,
    pub assistant_state: AssistantState,
    pub topic_epoch: u64,
    pub active_turn_id: Option<String>,
}

fn format_interrupted_text(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.ends_with("[interrupted]") {
        Some(trimmed.to_string())
    } else {
        Some(format!("{trimmed} [interrupted]"))
    }
}

fn sanitize_timestamp(ts: f64) -> f64 {
    if ts.is_finite() && ts > 0.0 {
        ts
    } else {
        unix_now_f64()
    }
}

fn update_last_assistant_turn(hub: &mut HubState, text: String) {
    if let Some(turn) = hub
        .conversation
        .iter_mut()
        .rev()
        .find(|t| t.role == "assistant")
    {
        turn.text = text;
    }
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
    pub active_avatar: String,
    pub avatar_emotion: String,
    pub ambient_lux: Option<f32>,
    pub suggested_theme: Option<String>,
    pub vad_sensitivity_pct: u8,
    pub vad_params: VadSensitivityParams,
    pub audio_settings: AudioSettings,
    pub audio_params: ResolvedAudioParams,
    pub next_timer_id: u64,
    pub next_turn_id: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
struct PersistedUiState {
    pub active_avatar: Option<String>,
}

pub fn ui_state_path() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .map(|home| home.join(".local/share/deck-assistant/ui_state.json"))
}

pub fn audio_settings_path(_cfg: &AppConfig) -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(".local/share/deck-assistant/audio_settings.json")
}

pub fn load_audio_settings(path: &Path, fallback_vad_pct: u8) -> AudioSettings {
    let mut settings = match std::fs::read_to_string(path) {
        Ok(raw) => match serde_json::from_str::<AudioSettings>(&raw) {
            Ok(parsed) => parsed,
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "failed to parse persisted audio settings; falling back to defaults"
                );
                AudioSettings {
                    vad_sensitivity_pct: fallback_vad_pct,
                    ..AudioSettings::default()
                }
            }
        },
        Err(_) => AudioSettings {
            vad_sensitivity_pct: fallback_vad_pct,
            ..AudioSettings::default()
        },
    };
    settings.clamp_in_place();
    settings
}

pub fn save_audio_settings(path: &Path, settings: &AudioSettings) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut clamped = settings.clone();
    clamped.clamp_in_place();
    let payload = serde_json::to_string_pretty(&clamped)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = parent.join(format!("audio_settings.{}.{nanos}.tmp", std::process::id()));
    std::fs::write(&tmp_path, payload)?;
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

pub fn load_persisted_active_avatar(path: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(path).ok()?;
    let state: PersistedUiState = serde_json::from_str(&raw).ok()?;
    let id = state.active_avatar?.trim().to_string();
    is_safe_avatar_id(&id).then_some(id)
}

pub fn save_persisted_active_avatar(path: &Path, active_avatar: &str) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let payload = serde_json::to_string_pretty(&PersistedUiState {
        active_avatar: Some(active_avatar.to_string()),
    })
    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = parent.join(format!("ui_state.{}.{nanos}.tmp", std::process::id()));
    std::fs::write(&tmp_path, payload)?;
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn validate_active_avatar(id: String, avatars_dir: Option<&str>) -> String {
    if id == "orb" || id == "face" {
        return id;
    }
    if !is_safe_avatar_id(&id) {
        return "orb".into();
    }
    let dir = avatars_dir
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(PathBuf::from)
                .map(|home| home.join(".local/share/deck-assistant/avatars"))
        });
    if let Some(base) = dir {
        if let (Ok(canonical_avatars_dir), Ok(canonical_root)) = (
            std::fs::canonicalize(&base),
            std::fs::canonicalize(base.join(&id)),
        ) {
            if canonical_root.starts_with(&canonical_avatars_dir)
                && canonical_root.join("manifest.json").is_file()
            {
                return id;
            }
        }
    }
    "orb".into()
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
    pub avatars_dir: Option<String>,
    pub ui_state_path: Option<PathBuf>,
    pub audio_settings_path: PathBuf,
    pub audio_settings_write_lock: Mutex<()>,
    pub training_cfg: TrainingConfig,
    pub training_child: Mutex<Option<Child>>,
    pub tts_cfg: TtsConfig,
    pub tts_gen: AtomicU64,
    pub tts_cancel: Notify,
    pub screen_power: Arc<hardware::ScreenPowerManager>,
    pub continuous_voice: Mutex<ContinuousVoiceRuntime>,
    pub control_tx: mpsc::UnboundedSender<ControlFrame>,
    pub hs_services: Arc<HsServicesClient>,
    pub voice_feedback: Arc<VoiceFeedbackRuntime>,
    pub pending_approvals: RwLock<Vec<PendingApproval>>,
    pub plans: Arc<PlanStore>,
}

impl AppState {
    pub fn new(
        cfg: &AppConfig,
        harness: Box<dyn AgentHarness>,
        hardware_enabled: bool,
    ) -> Arc<Self> {
        let (ws_tx, _) = broadcast::channel(128);
        let (control_tx, _control_rx) = mpsc::unbounded_channel();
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

        let avatars_dir = cfg
            .web
            .avatars_dir
            .clone()
            .filter(|s| !s.trim().is_empty());

        let state_path = ui_state_path();
        let active_avatar = state_path
            .as_deref()
            .and_then(load_persisted_active_avatar)
            .map(|id| validate_active_avatar(id, avatars_dir.as_deref()))
            .unwrap_or_else(|| "orb".into());

        #[cfg(test)]
        let audio_settings_path = {
            static TEST_SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            std::env::temp_dir().join(format!(
                "deck-assistant-test-audio-settings-{}-{nanos}-{seq}.json",
                std::process::id()
            ))
        };
        #[cfg(not(test))]
        let audio_settings_path = audio_settings_path(cfg);

        let audio_settings = load_audio_settings(&audio_settings_path, cfg.wake.vad_sensitivity_pct);
        let audio_params = resolve_audio_params(&audio_settings);
        let vad_params = audio_params.vad;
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
            active_avatar,
            avatar_emotion: "neutral".into(),
            ambient_lux: None,
            suggested_theme: None,
            vad_sensitivity_pct: vad_params.sensitivity_pct,
            vad_params,
            audio_settings,
            audio_params,
            next_timer_id: 1,
            next_turn_id: 2,
        };

        let ui_dir = cfg
            .web
            .ui_dir
            .clone()
            .filter(|s| !s.trim().is_empty());

        let screen_power = Arc::new(hardware::ScreenPowerManager::new(
            cfg.display.clone(),
            hardware_enabled,
            ws_tx.clone(),
        ));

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
            avatars_dir,
            ui_state_path: state_path,
            audio_settings_path,
            audio_settings_write_lock: Mutex::new(()),
            training_cfg: cfg.training.clone(),
            training_child: Mutex::new(None),
            tts_cfg: cfg.tts.clone(),
            tts_gen: AtomicU64::new(0),
            tts_cancel: Notify::new(),
            screen_power,
            continuous_voice: Mutex::new(ContinuousVoiceRuntime::default()),
            control_tx,
            hs_services: Arc::new(HsServicesClient::from_env()),
            voice_feedback: crate::voice_feedback::new_shared_default(),
            pending_approvals: RwLock::new(Vec::new()),
            plans: Arc::new(PlanStore::new()),
        })
    }

    pub async fn upsert_pending_approval(&self, approval: PendingApproval) {
        let mut pending = self.pending_approvals.write().await;
        pending.retain(|item| item.request_id != approval.request_id);
        pending.push(approval);
        if pending.len() > MAX_PENDING_APPROVALS {
            let overflow = pending.len() - MAX_PENDING_APPROVALS;
            pending.drain(0..overflow);
        }
    }

    pub async fn remove_pending_approval(&self, request_id: &str) -> Option<PendingApproval> {
        let mut pending = self.pending_approvals.write().await;
        let idx = pending.iter().position(|item| item.request_id == request_id)?;
        Some(pending.remove(idx))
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
            active_avatar: hub.active_avatar.clone(),
            avatar_emotion: hub.avatar_emotion.clone(),
            ambient_lux: hub.ambient_lux,
            suggested_theme: hub.suggested_theme.clone(),
        }
    }

    pub async fn refresh_ambient_light(&self) {
        let lux = tokio::task::spawn_blocking(hardware::read_ambient_lux)
            .await
            .ok()
            .flatten();
        let theme_changed = {
            let mut hub = self.hub.write().await;
            let next_theme =
                hardware::suggested_theme_with_hysteresis(lux, hub.suggested_theme.as_deref());
            let changed = hub.suggested_theme != next_theme;
            hub.ambient_lux = lux;
            hub.suggested_theme = next_theme;
            changed
        };
        if theme_changed {
            self.broadcast_snapshot().await;
        }
    }

    pub async fn broadcast_snapshot(&self) {
        let snap = self.snapshot().await;
        let _ = self.ws_tx.send(WsMessage::Snapshot { snapshot: snap });
    }

    pub async fn get_vad_config(&self) -> (u8, VadSensitivityParams) {
        let hub = self.hub.read().await;
        (hub.vad_sensitivity_pct, hub.vad_params)
    }

    pub async fn get_audio_settings(&self) -> (AudioSettings, ResolvedAudioParams) {
        let hub = self.hub.read().await;
        (hub.audio_settings.clone(), hub.audio_params.clone())
    }

    pub async fn update_audio_settings(
        &self,
        patch: AudioSettingsPatch,
    ) -> (AudioSettings, ResolvedAudioParams) {
        let _guard = self.audio_settings_write_lock.lock().await;
        let (settings, params) = {
            let mut hub = self.hub.write().await;
            let mut next = hub.audio_settings.clone();
            next.apply_patch(patch);
            let params = resolve_audio_params(&next);
            hub.vad_sensitivity_pct = params.vad.sensitivity_pct;
            hub.vad_params = params.vad;
            hub.audio_settings = next.clone();
            hub.audio_params = params.clone();
            (next, params)
        };
        let path = self.audio_settings_path.clone();
        let to_save = settings.clone();
        match tokio::task::spawn_blocking(move || save_audio_settings(&path, &to_save)).await {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                tracing::warn!(
                    path = %self.audio_settings_path.display(),
                    error = %err,
                    "failed to persist audio settings"
                );
            }
            Err(err) => {
                tracing::warn!(
                    path = %self.audio_settings_path.display(),
                    error = %err,
                    "audio settings persistence task panicked or was cancelled"
                );
            }
        }
        let _ = self.ws_tx.send(WsMessage::VadConfig {
            sensitivity_pct: params.vad.sensitivity_pct,
            params: params.vad,
        });
        let _ = self.ws_tx.send(WsMessage::AudioSettings {
            settings: settings.clone(),
            params: params.clone(),
        });
        (settings, params)
    }

    pub async fn set_vad_sensitivity(&self, pct: u8) -> (u8, VadSensitivityParams) {
        let (_settings, params) = self
            .update_audio_settings(AudioSettingsPatch {
                vad_sensitivity_pct: Some(pct),
                ..AudioSettingsPatch::default()
            })
            .await;
        (params.vad.sensitivity_pct, params.vad)
    }

    async fn sync_active_window_secs(&self, rt: &mut ContinuousVoiceRuntime) {
        let follow_up_secs = self.hub.read().await.audio_settings.follow_up_window_secs;
        rt.fsm.active_window_secs = if follow_up_secs > 0 {
            follow_up_secs as f64
        } else {
            DEFAULT_ACTIVE_WINDOW_SECS
        };
    }

    pub async fn floor_state_ws_message(&self) -> WsMessage {
        let rt = self.continuous_voice.lock().await;
        rt.floor_state_ws_message()
    }

    pub async fn floor_snapshot(&self) -> Value {
        let mut rt = self.continuous_voice.lock().await;
        self.sync_active_window_secs(&mut rt).await;
        json!({
            "floor_state": rt.fsm.state,
            "assistant_state": rt.fsm.state.to_assistant_state(),
            "topic_epoch": rt.fsm.topic_epoch,
            "active_turn_id": rt.fsm.active_turn_id,
            "active_window_secs": rt.fsm.active_window_secs,
            "active_window_deadline": rt.fsm.active_window_deadline,
            "last_dormant_at": rt.fsm.last_dormant_at,
            "belief_state": rt.belief,
        })
    }

    pub async fn apply_control_frame(&self, frame: ControlFrame) -> ControlFrameResult {
        if !self.control_tx.is_closed() {
            let _ = self.control_tx.send(frame.clone());
        }
        let (result, ws_msg) = {
            let mut rt = self.continuous_voice.lock().await;
            self.sync_active_window_secs(&mut rt).await;
            let prev_state = rt.fsm.state;
            let prev_key = rt.floor_broadcast_key();

            let (kind, decision) = match frame {
                ControlFrame::BargeInSuspect {
                    timestamp,
                    rms,
                    turn_id,
                } => {
                    rt.last_barge_in_suspect_ts = Some(timestamp);
                    tracing::debug!(
                        timestamp,
                        rms,
                        turn_id = ?turn_id,
                        "barge-in suspect recorded"
                    );
                    ("barge_in_suspect", None)
                }
                ControlFrame::PlaybackCursor {
                    timestamp,
                    turn_id,
                    played_chars,
                    total_chars,
                    text_prefix,
                } => {
                    rt.last_cursor = Some(CursorSnapshot {
                        timestamp,
                        turn_id,
                        played_chars,
                        total_chars,
                        text_prefix,
                    });
                    ("playback_cursor", None)
                }
                ControlFrame::CancelGeneration {
                    timestamp,
                    reason,
                    turn_id,
                } => {
                    let ts = sanitize_timestamp(timestamp);
                    let was_interruptible = matches!(
                        prev_state,
                        FloorState::Speaking | FloorState::Listening | FloorState::Thinking
                    );
                    let cancel_turn_id = turn_id.clone();

                    if rt.fsm.state == FloorState::Speaking {
                        let _ = rt.fsm.transition(&FloorEvent::BargeInConfirmed, ts, turn_id);
                    } else if matches!(
                        rt.fsm.state,
                        FloorState::Listening | FloorState::Thinking | FloorState::ActiveWindow
                    ) {
                        let _ = rt.fsm.transition(&FloorEvent::CancelToDormant, ts, turn_id);
                    }

                    let truncated = rt.last_cursor.take().and_then(|cursor| {
                        if !was_interruptible {
                            return None;
                        }
                        let turn_matches = match cancel_turn_id.as_deref() {
                            None => true,
                            Some(tid) => cursor.turn_id == tid,
                        };
                        if !turn_matches {
                            return None;
                        }
                        format_interrupted_text(&cursor.text_prefix)
                    });
                    rt.last_barge_in_suspect_ts = None;
                    rt.belief.active_turn_id = rt.fsm.active_turn_id.clone();

                    if truncated.is_some() || rt.fsm.state != prev_state {
                        let mut hub = self.hub.write().await;
                        if let Some(text) = truncated {
                            update_last_assistant_turn(&mut hub, text);
                        }
                        if rt.fsm.state != prev_state {
                            hub.assistant_state = rt.fsm.state.to_assistant_state();
                        }
                    }

                    tracing::info!(
                        timestamp = ts,
                        reason = %reason,
                        prev_state = ?prev_state,
                        next_state = ?rt.fsm.state,
                        "control frame cancel_generation applied"
                    );
                    ("cancel_generation", None)
                }
                ControlFrame::ReasonerUpdate {
                    job_id,
                    topic_epoch,
                    summary,
                    facts,
                    timestamp,
                } => {
                    rt.fsm.topic_epoch = rt.fsm.topic_epoch.max(rt.belief.topic_epoch);
                    let ts = sanitize_timestamp(timestamp);
                    let data = ReasonerUpdateData {
                        job_id,
                        topic_epoch,
                        summary,
                        facts,
                        timestamp: ts,
                    };
                    let rt_mut = &mut *rt;
                    let decision = FloorArbiter::decide_on_reasoner_update(
                        &rt_mut.fsm,
                        &mut rt_mut.belief,
                        &data,
                        ts,
                    );
                    if decision == ArbiterDecision::SpeakNow
                        && rt.fsm.state == FloorState::ActiveWindow
                    {
                        let _ = rt.fsm.transition(&FloorEvent::ReasonerReady, ts, None);
                        rt.belief.active_turn_id = rt.fsm.active_turn_id.clone();
                    }
                    if rt.fsm.state != prev_state {
                        let mut hub = self.hub.write().await;
                        hub.assistant_state = rt.fsm.state.to_assistant_state();
                    }
                    ("reasoner_update", Some(decision))
                }
                ControlFrame::WindowTimeout {
                    timestamp,
                    turn_id: _,
                } => {
                    let ts = sanitize_timestamp(timestamp);
                    if rt.fsm.state == FloorState::ActiveWindow {
                        let _ = rt.fsm.transition(&FloorEvent::WindowTimeout, ts, None);
                    }
                    rt.last_cursor = None;
                    rt.last_barge_in_suspect_ts = None;
                    rt.belief.active_turn_id = rt.fsm.active_turn_id.clone();
                    if rt.fsm.state != prev_state {
                        let mut hub = self.hub.write().await;
                        hub.assistant_state = rt.fsm.state.to_assistant_state();
                    }
                    ("window_timeout", None)
                }
            };

            let result = ControlFrameResult {
                ok: true,
                kind,
                decision,
                decision_floor_state: prev_state,
                floor_state: rt.fsm.state,
                assistant_state: rt.fsm.state.to_assistant_state(),
                topic_epoch: rt.fsm.topic_epoch,
                active_turn_id: rt.fsm.active_turn_id.clone(),
            };
            let ws_msg = (rt.floor_broadcast_key() != prev_key).then(|| rt.floor_state_ws_message());
            (result, ws_msg)
        };

        if let Some(msg) = ws_msg {
            let _ = self.ws_tx.send(msg);
        }
        result
    }

    pub async fn sync_floor_from_voice_event(
        &self,
        event: &str,
        no_reply: bool,
        interrupted_text: Option<&str>,
    ) {
        let now = unix_now_f64();
        let floor_msg = {
            let mut rt = self.continuous_voice.lock().await;
            self.sync_active_window_secs(&mut rt).await;
            let state_before = rt.fsm.state;
            let prev_key = rt.floor_broadcast_key();
            match event {
                "wake" => {
                    rt.last_cursor = None;
                    rt.last_barge_in_suspect_ts = None;
                    match state_before {
                        FloorState::Dormant => {
                            let _ = rt.fsm.transition(&FloorEvent::Wake, now, None);
                        }
                        FloorState::ActiveWindow => {
                            let _ = rt.fsm.transition(&FloorEvent::SpeechOnset, now, None);
                        }
                        _ => {}
                    }
                }
                "speech_start" => {
                    rt.last_cursor = None;
                    rt.last_barge_in_suspect_ts = None;
                    match state_before {
                        FloorState::Dormant => {
                            let _ = rt.fsm.transition(&FloorEvent::Wake, now, None);
                        }
                        FloorState::ActiveWindow => {
                            let _ = rt.fsm.transition(&FloorEvent::SpeechOnset, now, None);
                        }
                        FloorState::Speaking => {
                            let _ = rt
                                .fsm
                                .transition(&FloorEvent::BargeInConfirmed, now, None);
                        }
                        _ => {}
                    }
                }
                "speech_end" => {
                    let _ = rt.fsm.transition(&FloorEvent::EndOfTurn, now, None);
                }
                "speak_start" => {
                    let _ = rt.fsm.transition(&FloorEvent::FirstTtsChunk, now, None);
                }
                "speak_end" => {
                    rt.last_cursor = None;
                    rt.last_barge_in_suspect_ts = None;
                    let _ = rt
                        .fsm
                        .transition(&FloorEvent::PlaybackFinished, now, None);
                }
                "barge_in" => {
                    if let Some(formatted) = interrupted_text.and_then(format_interrupted_text) {
                        let mut hub = self.hub.write().await;
                        update_last_assistant_turn(&mut hub, formatted);
                    }
                    rt.last_cursor = None;
                    rt.last_barge_in_suspect_ts = None;
                    if state_before == FloorState::Speaking {
                        let _ = rt
                            .fsm
                            .transition(&FloorEvent::BargeInConfirmed, now, None);
                    }
                }
                "finish" | "idle" => {
                    rt.last_cursor = None;
                    rt.last_barge_in_suspect_ts = None;
                    if no_reply {
                        if state_before != FloorState::ActiveWindow {
                            let _ = rt
                                .fsm
                                .transition(&FloorEvent::CancelToActiveWindow, now, None);
                        }
                    } else if state_before == FloorState::Speaking {
                        let _ = rt
                            .fsm
                            .transition(&FloorEvent::PlaybackFinished, now, None);
                    } else if matches!(state_before, FloorState::Listening | FloorState::Thinking) {
                        let _ = rt.fsm.transition(
                            &FloorEvent::EmptyTurn {
                                from_follow_up: false,
                            },
                            now,
                            None,
                        );
                    }
                }
                "cancel" => {
                    rt.last_cursor = None;
                    rt.last_barge_in_suspect_ts = None;
                    let _ = rt.fsm.transition(&FloorEvent::CancelToDormant, now, None);
                }
                "error" => {
                    rt.last_cursor = None;
                    rt.last_barge_in_suspect_ts = None;
                    let _ = rt.fsm.transition(&FloorEvent::CancelToDormant, now, None);
                }
                _ => {}
            }
            rt.belief.active_turn_id = rt.fsm.active_turn_id.clone();
            if rt.fsm.state != state_before && event != "error" {
                let mut hub = self.hub.write().await;
                hub.assistant_state = rt.fsm.state.to_assistant_state();
            }
            (rt.floor_broadcast_key() != prev_key).then(|| rt.floor_state_ws_message())
        };
        if let Some(msg) = floor_msg {
            let _ = self.ws_tx.send(msg);
        }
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
        let (emotion, clean_text) = extract_emotion_tag(&text);
        if let Some(tag) = emotion {
            let mut hub = self.hub.write().await;
            hub.avatar_emotion = tag;
        }
        if !self.hardware_enabled || clean_text.trim().is_empty() {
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
        let clauses = split_into_clauses(&clean_text);
        if clauses.is_empty() {
            return;
        }
        let args = self.tts_cfg.args.clone();
        let state = Arc::clone(self);
        tokio::spawn(async move {
            if state.tts_gen.load(Ordering::SeqCst) != gen {
                return;
            }
            {
                let mut hub = state.hub.write().await;
                hub.assistant_state = AssistantState::Speaking;
            }
            state.broadcast_snapshot().await;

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
                        break;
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

            let transitioned = {
                let mut hub = state.hub.write().await;
                if state.tts_gen.load(Ordering::SeqCst) == gen
                    && hub.assistant_state == AssistantState::Speaking
                {
                    hub.assistant_state = AssistantState::Idle;
                    true
                } else {
                    false
                }
            };
            if transitioned {
                state.broadcast_snapshot().await;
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
            '.' if buf.chars().last().is_some_and(|c| c.is_ascii_digit()) => {
                buf.push(ch);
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

pub fn unix_now_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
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

        assert_eq!(
            split_into_clauses("气温2.7度，湿度百分之96。"),
            vec!["气温2.7度，湿度百分之96。"]
        );

        assert_eq!(
            split_into_clauses("现在外面有雨，气温2.7度，湿度百分之96。"),
            vec!["现在外面有雨，气温2.7度，", "湿度百分之96。"]
        );
    }

    #[test]
    fn ui_state_persistence_round_trip_and_invalid_handling() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("deck-ui-state-test-{unique}"));
        let state_path = dir.join("nested").join("ui_state.json");

        assert!(load_persisted_active_avatar(&state_path).is_none());

        save_persisted_active_avatar(&state_path, "neko").unwrap();
        assert_eq!(
            load_persisted_active_avatar(&state_path).as_deref(),
            Some("neko")
        );
        let tmp_leftovers: Vec<_> = std::fs::read_dir(dir.join("nested"))
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(tmp_leftovers.is_empty());

        std::fs::write(&state_path, "{invalid json").unwrap();
        assert!(load_persisted_active_avatar(&state_path).is_none());

        std::fs::write(&state_path, r#"{"active_avatar":"../bad"}"#).unwrap();
        assert!(load_persisted_active_avatar(&state_path).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audio_settings_path_uses_deck_assistant_data_dir() {
        let path = audio_settings_path(&AppConfig::default());
        assert!(path.ends_with("deck-assistant/audio_settings.json"));
    }

    #[test]
    fn load_audio_settings_falls_back_on_corrupt_json() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("deck-audio-settings-corrupt-{unique}"));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("audio_settings.json");
        std::fs::write(&path, "{not valid json").unwrap();

        let loaded = load_audio_settings(&path, 42);
        assert_eq!(loaded.vad_sensitivity_pct, 42);
        assert_eq!(
            loaded.follow_up_window_secs,
            AudioSettings::default().follow_up_window_secs
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn update_audio_settings_serializes_disk_and_broadcast_order() {
        let cfg = AppConfig::default();
        let harness = deck_harness::build_harness(&cfg.harness).unwrap();
        let state = AppState::new(&cfg, harness, false);
        let mut ws_rx = state.ws_tx.subscribe();

        let mut handles = Vec::new();
        for pct in (10u8..=85u8).step_by(5) {
            let st = Arc::clone(&state);
            handles.push(tokio::spawn(async move {
                st.update_audio_settings(AudioSettingsPatch {
                    vad_sensitivity_pct: Some(pct),
                    ..AudioSettingsPatch::default()
                })
                .await
            }));
        }
        for h in handles {
            h.await.unwrap();
        }

        let (final_settings, _final_params) = state.get_audio_settings().await;
        let on_disk = load_audio_settings(&state.audio_settings_path, 0);
        assert_eq!(on_disk, final_settings);

        let mut last_audio_pct = None;
        let mut pairs = 0usize;
        loop {
            match ws_rx.try_recv() {
                Ok(WsMessage::VadConfig {
                    sensitivity_pct, ..
                }) => match ws_rx.try_recv() {
                    Ok(WsMessage::AudioSettings { settings, .. }) => {
                        assert_eq!(settings.vad_sensitivity_pct, sensitivity_pct);
                        last_audio_pct = Some(settings.vad_sensitivity_pct);
                        pairs += 1;
                    }
                    other => panic!("expected AudioSettings right after VadConfig, got {other:?}"),
                },
                Ok(other) => panic!("unexpected ws message: {other:?}"),
                Err(broadcast::error::TryRecvError::Empty) => break,
                Err(err) => panic!("ws recv error: {err}"),
            }
        }
        assert_eq!(pairs, 16);
        assert_eq!(last_audio_pct, Some(final_settings.vad_sensitivity_pct));

        let _ = std::fs::remove_file(&state.audio_settings_path);
    }
}
