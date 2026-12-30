use serde::{Deserialize, Serialize};

use crate::state::AssistantState;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum IpcRequest {
    Status,
    GetState,
    TriggerWake,
    SwitchMode { mode: String, dry_run: bool },
    SendPrompt { prompt: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum IpcResponse {
    Status {
        state: AssistantState,
        session: String,
        uptime_secs: u64,
    },
    State {
        state: AssistantState,
    },
    Ack {
        message: String,
    },
    PromptResult {
        chunks: Vec<String>,
    },
    Error {
        message: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum AssistantEvent {
    StateChanged {
        from: AssistantState,
        to: AssistantState,
    },
    WakeDetected {
        score: f32,
    },
    StreamUnhealthy {
        reason: String,
    },
    HarnessDelta {
        text: String,
    },
    HarnessDone,
    Fault {
        message: String,
    },
}

pub fn encode_ndjson_line<T: Serialize>(value: &T) -> Result<String, serde_json::Error> {
    let mut line = serde_json::to_string(value)?;
    line.push('\n');
    Ok(line)
}

pub fn decode_ndjson_line<T: for<'de> Deserialize<'de>>(
    line: &str,
) -> Result<T, serde_json::Error> {
    serde_json::from_str(line.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_ipc_messages() {
        let req = IpcRequest::SwitchMode {
            mode: "assistant".into(),
            dry_run: true,
        };
        let encoded = encode_ndjson_line(&req).unwrap();
        assert!(encoded.ends_with('\n'));
        let decoded: IpcRequest = decode_ndjson_line(&encoded).unwrap();
        assert_eq!(req, decoded);

        let resp = IpcResponse::Status {
            state: AssistantState::Idle,
            session: "plasma".into(),
            uptime_secs: 42,
        };
        let encoded = encode_ndjson_line(&resp).unwrap();
        let decoded: IpcResponse = decode_ndjson_line(&encoded).unwrap();
        assert_eq!(resp, decoded);
    }
}
