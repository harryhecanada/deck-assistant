pub mod config;
pub mod domain;
pub mod ipc;
pub mod state;

pub use config::{
    AppConfig, AudioConfig, ConfigError, HarnessConfig, HarnessKind, HomeAssistantConfig,
    IpcConfig, SessionConfig, TrainingConfig, TtsConfig, WakeConfig, WakeMode, WebConfig,
};
pub use domain::{
    Alarm, ConversationTurn, DeviceState, SmartDomain, SmartEntity, Timer, TimerStatus,
    TrainingStatus, UiSnapshot, API_VERSION,
};
pub use ipc::{decode_ndjson_line, encode_ndjson_line, AssistantEvent, IpcRequest, IpcResponse};
pub use state::{AssistantState, StateEvent, StateTransitionError};
