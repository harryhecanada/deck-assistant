pub mod config;
pub mod continuous_voice;
pub mod domain;
pub mod ipc;
pub mod state;

pub use config::{
    effective_tts_gain_at_hour, resolve_audio_params, vad_params_from_sensitivity, AppConfig,
    AudioConfig, AudioSettings, AudioSettingsPatch, BargeInParams, ConfigError, DisplayConfig,
    HarnessConfig, HarnessKind, HomeAssistantConfig, IpcConfig, ResolvedAudioParams,
    SessionConfig, TrainingConfig, TtsConfig, VadSensitivityParams, WakeConfig, WakeMode,
    WakeSensitivityParams, WebConfig,
};
pub use continuous_voice::{
    is_no_reply, strip_no_reply_token, ArbiterDecision, ControlFrame, CursorSnapshot, FloorArbiter,
    FloorControlStateMachine, FloorEvent, FloorState, FloorTransitionError, PendingJob,
    PlaybackCursorTracker, ReadyResult, ReasonerUpdateData, SharedBeliefState, StaleEpochError,
    DEFAULT_ACTIVE_WINDOW_SECS, DEFAULT_DORMANT_GRACE_SECS, DEFAULT_SESSION_KEY, NO_REPLY_TOKEN,
};
pub use domain::{
    extract_emotion_tag, is_safe_avatar_id, Alarm, AvatarInfo, AvatarLayers, AvatarManifest,
    ConversationTurn, DeviceState, SmartDomain, SmartEntity, Timer, TimerStatus, TrainingStatus,
    UiSnapshot, ALLOWED_EMOTIONS, ALLOWED_VOCAL_CUES, API_VERSION,
};
pub use ipc::{decode_ndjson_line, encode_ndjson_line, AssistantEvent, IpcRequest, IpcResponse};
pub use state::{AssistantState, StateEvent, StateTransitionError};
