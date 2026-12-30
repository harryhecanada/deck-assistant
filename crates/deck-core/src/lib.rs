pub mod config;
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
pub use domain::{
    extract_emotion_tag, is_safe_avatar_id, Alarm, AvatarInfo, AvatarLayers, AvatarManifest,
    ConversationTurn, DeviceState, SmartDomain, SmartEntity, Timer, TimerStatus, TrainingStatus,
    UiSnapshot, ALLOWED_EMOTIONS, API_VERSION,
};
pub use ipc::{decode_ndjson_line, encode_ndjson_line, AssistantEvent, IpcRequest, IpcResponse};
pub use state::{AssistantState, StateEvent, StateTransitionError};
