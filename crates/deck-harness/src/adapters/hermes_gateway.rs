use std::path::PathBuf;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use deck_core::HarnessConfig;
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpStream, UnixStream};
use tokio::sync::{mpsc, Mutex};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

use crate::{
    AgentHarness, HarnessCapabilities, HarnessError, HarnessEvent, SessionCreateOpts,
    SessionHarness, SessionInfo, TurnIntent, TurnRequest,
};

const DEFAULT_SESSION_IDLE_SECS: u64 = 900;
const GATEWAY_SUBPROTOCOL: &str = "hermes-gateway-v1";
const TICKET_SUBPROTOCOL_PREFIX: &str = "hermes-gateway-ticket.";

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;

#[derive(Debug, Clone)]
struct HandshakeInfo {
    ws_url: String,
    profile_id: String,
    ticket: String,
}

pub struct HermesGatewayHarness {
    socket_path: PathBuf,
    session_idle_timeout: Duration,
    cached_session: Mutex<Option<(String, Instant)>>,
}

impl HermesGatewayHarness {
    pub fn new(hermes_home: PathBuf, session_idle_secs: Option<u64>) -> Self {
        let socket_path = hermes_home.join("gateway.sock");
        let idle = Duration::from_secs(session_idle_secs.unwrap_or(DEFAULT_SESSION_IDLE_SECS));
        Self {
            socket_path,
            session_idle_timeout: idle,
            cached_session: Mutex::new(None),
        }
    }

    pub fn from_config(cfg: &HarnessConfig) -> Result<Self, HarnessError> {
        let hermes_home = if let Some(home) = &cfg.hermes_home {
            PathBuf::from(home)
        } else if let Ok(env_home) = std::env::var("HERMES_HOME") {
            PathBuf::from(env_home)
        } else if let Ok(home) = std::env::var("HOME") {
            PathBuf::from(home).join(".hermes")
        } else {
            return Err(HarnessError::Config(
                "hermes_gateway requires `hermes_home` (or HERMES_HOME / HOME env)".into(),
            ));
        };
        Ok(Self::new(hermes_home, cfg.session_idle_secs))
    }

    pub fn socket_path(&self) -> &PathBuf {
        &self.socket_path
    }

    pub fn build_identify_request() -> Value {
        json!({
            "protocol": 1,
            "id": 1,
            "verb": "identify",
            "params": {}
        })
    }

    pub fn build_ticket_request(profile_id: &str, instance_id: &str) -> Value {
        json!({
            "protocol": 1,
            "id": 2,
            "verb": "session-ticket",
            "params": {
                "profile_id": profile_id,
                "instance_id": instance_id,
                "purpose": "interactive"
            }
        })
    }

    pub fn build_ws_url(api_origin: &str) -> Result<String, HarnessError> {
        let trimmed = api_origin.trim().trim_end_matches('/');
        let ws_origin = if let Some(rest) = trimmed.strip_prefix("http://") {
            format!("ws://{rest}")
        } else if let Some(rest) = trimmed.strip_prefix("https://") {
            format!("wss://{rest}")
        } else if trimmed.starts_with("ws://") || trimmed.starts_with("wss://") {
            trimmed.to_string()
        } else {
            return Err(HarnessError::Protocol(format!(
                "unsupported api_origin scheme: {api_origin}"
            )));
        };

        if ws_origin.ends_with("/api/ws") {
            Ok(ws_origin)
        } else {
            Ok(format!("{ws_origin}/api/ws"))
        }
    }

    pub fn parse_gateway_event(frame: &Value) -> Option<HarnessEvent> {
        let event_name = frame
            .get("event")
            .or_else(|| frame.get("type"))
            .and_then(Value::as_str)?;

        let payload = frame.get("data").or_else(|| frame.get("params"));

        match event_name {
            "message.delta" => {
                let text = payload
                    .and_then(|p| p.get("text").or_else(|| p.get("delta")))
                    .and_then(Value::as_str)?;
                Some(HarnessEvent::Delta(text.to_string()))
            }
            "message.complete" => Some(HarnessEvent::Done),
            "tool.start" => {
                let name = payload
                    .and_then(|p| p.get("name").or_else(|| p.get("tool")))
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string();
                let args = payload
                    .and_then(|p| p.get("args").or_else(|| p.get("arguments")))
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                Some(HarnessEvent::ToolCall { name, args })
            }
            "turn.error" => {
                let msg = payload
                    .and_then(|p| p.get("message").or_else(|| p.get("error")))
                    .and_then(Value::as_str)
                    .unwrap_or("hermes gateway turn error")
                    .to_string();
                Some(HarnessEvent::Error(msg))
            }
            _ => None,
        }
    }

    async fn control_handshake(&self) -> Result<HandshakeInfo, HarnessError> {
        let stream = UnixStream::connect(&self.socket_path).await?;
        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);

        let identify_line = format!("{}\n", Self::build_identify_request());
        write_half.write_all(identify_line.as_bytes()).await?;
        write_half.flush().await?;

        let mut line = String::new();
        reader.read_line(&mut line).await?;
        let identify_resp: Value = serde_json::from_str(line.trim())?;
        let identify_result = identify_resp
            .get("result")
            .ok_or_else(|| HarnessError::Protocol("identify response missing `result`".into()))?;

        let instance_id = identify_result
            .get("instance_id")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HarnessError::Protocol("identify response missing `result.instance_id`".into())
            })?
            .to_string();

        let api_origin = identify_result
            .get("api_origin")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HarnessError::Protocol("identify response missing `result.api_origin`".into())
            })?;

        let profile_id = identify_result
            .get("served_profiles")
            .and_then(Value::as_array)
            .and_then(|profiles| profiles.first())
            .and_then(|p| p.get("profile_id"))
            .and_then(Value::as_str)
            .or_else(|| identify_result.get("hermes_home").and_then(Value::as_str))
            .ok_or_else(|| {
                HarnessError::Protocol(
                    "identify response missing `served_profiles[0].profile_id` and `hermes_home`"
                        .into(),
                )
            })?
            .to_string();

        let ticket_line = format!(
            "{}\n",
            Self::build_ticket_request(&profile_id, &instance_id)
        );
        write_half.write_all(ticket_line.as_bytes()).await?;
        write_half.flush().await?;

        line.clear();
        reader.read_line(&mut line).await?;
        let ticket_resp: Value = serde_json::from_str(line.trim())?;
        let ticket = ticket_resp
            .get("result")
            .and_then(|r| r.get("ticket"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                HarnessError::Protocol("session-ticket response missing `result.ticket`".into())
            })?
            .to_string();

        let ws_url = Self::build_ws_url(api_origin)?;

        Ok(HandshakeInfo {
            ws_url,
            profile_id,
            ticket,
        })
    }

    async fn connect_ws(&self) -> Result<(WsStream, String), HarnessError> {
        let info = self.control_handshake().await?;
        let mut request = info
            .ws_url
            .as_str()
            .into_client_request()
            .map_err(|err| HarnessError::WebSocket(err.to_string()))?;

        let protocols = format!(
            "{GATEWAY_SUBPROTOCOL}, {TICKET_SUBPROTOCOL_PREFIX}{}",
            info.ticket
        );
        let header_value =
            HeaderValue::from_str(&protocols).map_err(|err| HarnessError::WebSocket(err.to_string()))?;
        request
            .headers_mut()
            .insert("Sec-WebSocket-Protocol", header_value);

        let (ws, _resp) = tokio_tungstenite::connect_async(request)
            .await
            .map_err(|err| HarnessError::WebSocket(err.to_string()))?;

        Ok((ws, info.profile_id))
    }

    async fn rpc_call(
        ws: &mut WsStream,
        id: u64,
        method: &str,
        params: Value,
    ) -> Result<Value, HarnessError> {
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        ws.send(Message::Text(payload.to_string().into()))
            .await
            .map_err(|err| HarnessError::WebSocket(err.to_string()))?;

        while let Some(msg) = ws.next().await {
            let msg = msg.map_err(|err| HarnessError::WebSocket(err.to_string()))?;
            let Message::Text(text) = msg else {
                continue;
            };
            let frame: Value = serde_json::from_str(&text)?;
            if frame.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(err) = frame.get("error") {
                return Err(HarnessError::Protocol(format!("{method} failed: {err}")));
            }
            return Ok(frame.get("result").cloned().unwrap_or(Value::Null));
        }

        Err(HarnessError::Protocol(format!(
            "WebSocket closed before response to {method}"
        )))
    }

    fn parse_session_info(val: &Value) -> Result<SessionInfo, HarnessError> {
        let session_id = val
            .get("session_id")
            .or_else(|| val.get("id"))
            .and_then(Value::as_str)
            .ok_or_else(|| HarnessError::Protocol("session payload missing `session_id`".into()))?
            .to_string();
        let state = val
            .get("state")
            .and_then(Value::as_str)
            .unwrap_or("active")
            .to_string();
        let created_at_ms = val.get("created_at_ms").and_then(Value::as_u64);
        let title = val.get("title").and_then(Value::as_str).map(String::from);

        Ok(SessionInfo {
            session_id,
            state,
            created_at_ms,
            title,
        })
    }

    async fn cached_or_create_session(&self) -> Result<String, HarnessError> {
        {
            let mut guard = self.cached_session.lock().await;
            if let Some((sid, last_used)) = guard.as_ref() {
                if last_used.elapsed() < self.session_idle_timeout {
                    let reused = sid.clone();
                    *guard = Some((reused.clone(), Instant::now()));
                    return Ok(reused);
                }
            }
        }

        let created = self
            .create_session(SessionCreateOpts {
                title: None,
                source: "deck-assistant".into(),
                metadata: Default::default(),
            })
            .await?;

        let mut guard = self.cached_session.lock().await;
        *guard = Some((created.session_id.clone(), Instant::now()));
        Ok(created.session_id)
    }
}

#[async_trait]
impl AgentHarness for HermesGatewayHarness {
    async fn send_turn(&self, prompt: &str) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
        let session_id = self.cached_or_create_session().await?;
        self.submit_turn(TurnRequest {
            session_id,
            prompt: prompt.to_string(),
            intent: TurnIntent::Queue,
            voice_turn: true,
            interrupted: false,
            reasoning_effort: None,
        })
        .await
    }

    fn capabilities(&self) -> HarnessCapabilities {
        HarnessCapabilities {
            streaming: true,
            sessions: true,
            steer: true,
            interrupt: true,
            concurrent_sessions: true,
            reasoning_effort: true,
        }
    }

    fn as_session_harness(&self) -> Option<&dyn SessionHarness> {
        Some(self)
    }
}

#[async_trait]
impl SessionHarness for HermesGatewayHarness {
    async fn create_session(&self, opts: SessionCreateOpts) -> Result<SessionInfo, HarnessError> {
        let (mut ws, profile_id) = self.connect_ws().await?;
        let source = if opts.source.is_empty() {
            "deck-assistant".to_string()
        } else {
            opts.source
        };
        let params = json!({
            "profile": profile_id,
            "title": opts.title,
            "source": source,
            "follow_profile_config": true,
            "close_on_disconnect": false,
        });
        let result = Self::rpc_call(&mut ws, 1, "session.create", params).await?;
        let _ = ws.close(None).await;
        Self::parse_session_info(&result)
    }

    async fn submit_turn(
        &self,
        req: TurnRequest,
    ) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
        let (mut ws, profile_id) = self.connect_ws().await?;
        let params = json!({
            "profile": profile_id,
            "session_id": req.session_id,
            "text": req.prompt,
            "surface": "voice-live",
            "voice_turn": req.voice_turn,
            "interrupted": req.interrupted,
        });
        let _ = Self::rpc_call(&mut ws, 1, "prompt.submit", params).await?;

        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            while let Some(msg) = ws.next().await {
                match msg {
                    Ok(Message::Text(text)) => {
                        if let Ok(frame) = serde_json::from_str::<Value>(&text) {
                            if let Some(ev) = Self::parse_gateway_event(&frame) {
                                let terminal =
                                    matches!(ev, HarnessEvent::Done | HarnessEvent::Error(_));
                                if tx.send(ev).await.is_err() || terminal {
                                    break;
                                }
                            }
                        }
                    }
                    Ok(Message::Close(_)) => {
                        break;
                    }
                    Err(err) => {
                        let _ = tx.send(HarnessEvent::Error(err.to_string())).await;
                        break;
                    }
                    _ => {}
                }
            }
            let _ = ws.close(None).await;
        });

        Ok(rx)
    }

    async fn interrupt(&self, session_id: &str) -> Result<(), HarnessError> {
        let (mut ws, profile_id) = self.connect_ws().await?;
        let params = json!({
            "profile": profile_id,
            "session_id": session_id,
        });
        let _ = Self::rpc_call(&mut ws, 1, "session.interrupt", params).await?;
        let _ = ws.close(None).await;
        Ok(())
    }

    async fn list_sessions(&self) -> Result<Vec<SessionInfo>, HarnessError> {
        let (mut ws, profile_id) = self.connect_ws().await?;
        let params = json!({
            "profile": profile_id,
        });
        let result = Self::rpc_call(&mut ws, 1, "session.list", params).await?;
        let _ = ws.close(None).await;

        let items = result
            .as_array()
            .or_else(|| result.get("sessions").and_then(Value::as_array))
            .ok_or_else(|| HarnessError::Protocol("session.list returned unexpected shape".into()))?;

        items.iter().map(Self::parse_session_info).collect()
    }

    async fn close_session(&self, session_id: &str) -> Result<(), HarnessError> {
        let (mut ws, profile_id) = self.connect_ws().await?;
        let params = json!({
            "profile": profile_id,
            "session_id": session_id,
        });
        let _ = Self::rpc_call(&mut ws, 1, "session.close", params).await?;
        let _ = ws.close(None).await;

        let mut guard = self.cached_session.lock().await;
        if let Some((sid, _)) = guard.as_ref() {
            if sid == session_id {
                *guard = None;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_identify_and_ticket_requests() {
        assert_eq!(
            HermesGatewayHarness::build_identify_request(),
            json!({
                "protocol": 1,
                "id": 1,
                "verb": "identify",
                "params": {}
            })
        );
        assert_eq!(
            HermesGatewayHarness::build_ticket_request("default", "inst-123"),
            json!({
                "protocol": 1,
                "id": 2,
                "verb": "session-ticket",
                "params": {
                    "profile_id": "default",
                    "instance_id": "inst-123",
                    "purpose": "interactive"
                }
            })
        );
    }

    #[test]
    fn builds_ws_url_from_api_origin() {
        assert_eq!(
            HermesGatewayHarness::build_ws_url("http://127.0.0.1:8642").unwrap(),
            "ws://127.0.0.1:8642/api/ws"
        );
        assert_eq!(
            HermesGatewayHarness::build_ws_url("https://localhost:8642/").unwrap(),
            "wss://localhost:8642/api/ws"
        );
        assert_eq!(
            HermesGatewayHarness::build_ws_url("ws://127.0.0.1:9000/api/ws").unwrap(),
            "ws://127.0.0.1:9000/api/ws"
        );
        assert!(HermesGatewayHarness::build_ws_url("ftp://example.com").is_err());
    }

    #[test]
    fn parses_gateway_event_frames() {
        assert_eq!(
            HermesGatewayHarness::parse_gateway_event(&json!({
                "event": "message.delta",
                "data": { "text": "Hello" }
            })),
            Some(HarnessEvent::Delta("Hello".into()))
        );
        assert_eq!(
            HermesGatewayHarness::parse_gateway_event(&json!({
                "type": "message.delta",
                "params": { "delta": " world" }
            })),
            Some(HarnessEvent::Delta(" world".into()))
        );
        assert_eq!(
            HermesGatewayHarness::parse_gateway_event(&json!({
                "event": "tool.start",
                "data": { "name": "shell", "args": { "cmd": "ls" } }
            })),
            Some(HarnessEvent::ToolCall {
                name: "shell".into(),
                args: json!({ "cmd": "ls" })
            })
        );
        assert_eq!(
            HermesGatewayHarness::parse_gateway_event(&json!({
                "event": "message.complete"
            })),
            Some(HarnessEvent::Done)
        );
        assert_eq!(
            HermesGatewayHarness::parse_gateway_event(&json!({
                "type": "turn.error",
                "data": { "message": "boom" }
            })),
            Some(HarnessEvent::Error("boom".into()))
        );
        assert_eq!(
            HermesGatewayHarness::parse_gateway_event(&json!({
                "event": "heartbeat"
            })),
            None
        );
    }
}
