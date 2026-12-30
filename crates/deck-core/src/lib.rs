pub mod config;
pub mod domain;
pub mod ipc;
pub mod state;

pub use config::{
    vad_params_from_sensitivity, AppConfig, AudioConfig, ConfigError, DisplayConfig, HarnessConfig,
    HarnessKind, HomeAssistantConfig, IpcConfig, SessionConfig, TrainingConfig, TtsConfig,
    VadSensitivityParams, WakeConfig, WakeMode, WebConfig,
};
pub use domain::{
    extract_emotion_tag, is_safe_avatar_id, Alarm, AvatarInfo, AvatarLayers, AvatarManifest,
    ConversationTurn, DeviceState, SmartDomain, SmartEntity, Timer, TimerStatus, TrainingStatus,
    UiSnapshot, ALLOWED_EMOTIONS, API_VERSION,
};
pub use ipc::{decode_ndjson_line, encode_ndjson_line, AssistantEvent, IpcRequest, IpcResponse};
pub use state::{AssistantState, StateEvent, StateTransitionError};
