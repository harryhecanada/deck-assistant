pub mod config;
pub mod ipc;
pub mod state;

pub use config::{
    AppConfig, AudioConfig, ConfigError, HarnessConfig, HarnessKind, IpcConfig, SessionConfig,
    WakeConfig,
};
pub use ipc::{decode_ndjson_line, encode_ndjson_line, AssistantEvent, IpcRequest, IpcResponse};
pub use state::{AssistantState, StateEvent, StateTransitionError};
