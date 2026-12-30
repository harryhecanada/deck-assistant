use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use deck_core::HarnessConfig;
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpStream, UnixStream};
use tokio::sync::{mpsc, oneshot, Mutex};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

use crate::{
    AgentHarness, ApprovalRequest, HarnessCapabilities, HarnessError, HarnessEvent,
    SessionCreateOpts, SessionHarness, SessionInfo, TurnIntent, TurnRequest,
};

const DEFAULT_SESSION_IDLE_SECS: u64 = 900;
const GATEWAY_SUBPROTOCOL: &str = "hermes-gateway-v1";
const TICKET_SUBPROTOCOL_PREFIX: &str = "hermes-gateway-ticket.";
const VALID_APPROVAL_CHOICES: &[&str] = &["once", "session", "always", "deny"];
const APPROVAL_RPC_TIMEOUT: Duration = Duration::from_secs(10);

static INPUT_SEQ: AtomicU64 = AtomicU64::new(1);

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct WsRpcRequest {
    id: u64,
    payload: Value,
    reply: oneshot::Sender<Result<Value, HarnessError>>,
}

#[derive(Debug, Clone)]
struct HandshakeInfo {
    ws_url: String,
    profile_id: String,
    profile_label: String,
    ticket: String,
}

#[derive(Debug, Clone)]
struct CachedSession {
    session_id: String,
    last_used: Instant,
}

pub struct HermesGatewayHarness {
    socket_path: PathBuf,
    session_idle_timeout: Duration,
    cached_session: Mutex<Option<CachedSession>>,
    live_ws_senders: Arc<Mutex<HashMap<String, mpsc::UnboundedSender<WsRpcRequest>>>>,
}

impl HermesGatewayHarness {
    pub fn new(hermes_home: PathBuf, session_idle_secs: Option<u64>) -> Self {
        let socket_path = hermes_home.join("gateway.sock");
        let idle = Duration::from_secs(session_idle_secs.unwrap_or(DEFAULT_SESSION_IDLE_SECS));
        Self {
            socket_path,
            session_idle_timeout: idle,
            cached_session: Mutex::new(None),
            live_ws_senders: Arc::new(Mutex::new(HashMap::new())),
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

    pub fn build_session_create_params(profile_label: &str, title: Option<&str>) -> Value {
        let mut params = json!({
            "profile": profile_label,
            "source": "cli",
            "follow_profile_config": true,
        });
        if let Some(t) = title.filter(|s| !s.trim().is_empty()) {
            params
                .as_object_mut()
                .expect("object")
                .insert("title".into(), json!(t));
        }
        params
    }

    pub fn build_prompt_submit_params(
        profile_label: &str,
        req: &TurnRequest,
        input_id: &str,
    ) -> Value {
        json!({
            "profile": profile_label,
            "session_id": req.session_id,
            "input_id": input_id,
            "text": req.prompt,
            "surface": "voice-live",
            "voice_turn": req.voice_turn,
            "interrupted": req.interrupted,
        })
    }

    fn next_input_id() -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
        format!("deck-{nanos:x}-{seq:x}")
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

    pub fn build_client_capabilities_request(id: u64) -> Value {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "client.capabilities",
            "params": {
                "server_requests": true,
            }
        })
    }

    pub fn build_approval_received_request(id: u64, session_id: &str, request_id: &str) -> Value {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "approval.received",
            "params": {
                "session_id": session_id,
                "request_id": request_id,
            }
        })
    }

    pub fn build_approval_respond_request(
        id: u64,
        session_id: &str,
        request_id: &str,
        choice: &str,
        reason: Option<&str>,
    ) -> Result<Value, HarnessError> {
        if !VALID_APPROVAL_CHOICES.contains(&choice) {
            return Err(HarnessError::Protocol(format!(
                "invalid approval choice: {choice}"
            )));
        }
        let mut params = json!({
            "session_id": session_id,
            "request_id": request_id,
            "choice": choice,
        });
        if let Some(reason_text) = reason {
            params
                .as_object_mut()
                .expect("object")
                .insert("reason".into(), json!(reason_text));
        }
        Ok(json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "approval.respond",
            "params": params,
        }))
    }

    fn parse_ack_approval_response(resp: &Value) -> Result<bool, HarnessError> {
        if let Some(err) = resp.get("error") {
            return Err(HarnessError::Protocol(format!(
                "approval.received failed: {err}"
            )));
        }
        if resp.get("ok") == Some(&Value::Bool(false)) {
            return Err(HarnessError::Protocol(
                "approval.received returned ok: false".into(),
            ));
        }
        let result = resp.get("result").ok_or_else(|| {
            HarnessError::Protocol("approval.received response missing `result`".into())
        })?;
        if result.get("ok") == Some(&Value::Bool(false)) {
            return Err(HarnessError::Protocol(
                "approval.received result returned ok: false".into(),
            ));
        }
        result
            .get("acknowledged")
            .and_then(Value::as_bool)
            .ok_or_else(|| {
                HarnessError::Protocol(
                    "approval.received response missing boolean `result.acknowledged`".into(),
                )
            })
    }

    fn parse_respond_approval_response(resp: &Value) -> Result<usize, HarnessError> {
        if let Some(err) = resp.get("error") {
            return Err(HarnessError::Protocol(format!(
                "approval.respond failed: {err}"
            )));
        }
        if resp.get("ok") == Some(&Value::Bool(false)) {
            return Err(HarnessError::Protocol(
                "approval.respond returned ok: false".into(),
            ));
        }
        let result = resp.get("result").ok_or_else(|| {
            HarnessError::Protocol("approval.respond response missing `result`".into())
        })?;
        if result.get("ok") == Some(&Value::Bool(false)) {
            return Err(HarnessError::Protocol(
                "approval.respond result returned ok: false".into(),
            ));
        }
        let resolved = result
            .get("resolved")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                HarnessError::Protocol(
                    "approval.respond response missing numeric `result.resolved`".into(),
                )
            })?;
        Ok(resolved as usize)
    }

    fn json_id_to_string(val: &Value) -> Option<String> {
        if let Some(s) = val.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
            return None;
        }
        val.as_u64()
            .map(|n| n.to_string())
            .or_else(|| val.as_i64().map(|n| n.to_string()))
    }

    fn parse_approval_request(
        payload: Option<&Value>,
        session_id: &str,
    ) -> Option<ApprovalRequest> {
        let p = payload?;
        let payload_session_id = p
            .get("session_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(psid) = payload_session_id {
            if !session_id.is_empty() && psid != session_id {
                return None;
            }
        }
        let request_id = p
            .get("request_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())?
            .to_string();
        let command = p
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let description = p
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut choices: Vec<String> = p
            .get("choices")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        // Safety fallback: if Hermes omits choices, only allow single-use approval or denial.
        if choices.is_empty() {
            choices = vec!["once".into(), "deny".into()];
        }
        let tool_name = p.get("tool_name").and_then(Value::as_str).map(String::from);
        let kind = p.get("kind").and_then(Value::as_str).map(String::from);
        let risk = p.get("risk").and_then(Value::as_str).map(String::from);
        let smart_denied = p
            .get("smart_denied")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let resolved_session_id = payload_session_id.unwrap_or(session_id).to_string();

        Some(ApprovalRequest {
            request_id,
            session_id: resolved_session_id,
            command,
            description,
            choices,
            tool_name,
            kind,
            risk,
            smart_denied,
        })
    }

    fn extract_event_fields<'a>(
        frame: &'a Value,
    ) -> Option<(&'a str, Option<&'a str>, Option<&'a Value>)> {
        if let Some(method) = frame.get("method").and_then(Value::as_str) {
            if method == "event" {
                let params = frame.get("params")?;
                let event_name = params
                    .get("type")
                    .or_else(|| params.get("event"))
                    .and_then(Value::as_str)?;
                let session_id = params.get("session_id").and_then(Value::as_str);
                let payload = params.get("payload").or_else(|| params.get("data"));
                return Some((event_name, session_id, payload));
            }
            if matches!(method, "approval" | "request.cancel" | "approval.cancelled") {
                let params = frame.get("params");
                let session_id = params
                    .and_then(|p| p.get("session_id"))
                    .and_then(Value::as_str);
                return Some((method, session_id, params));
            }
        }

        let event_name = frame
            .get("event")
            .or_else(|| frame.get("type"))
            .and_then(Value::as_str)?;
        let payload = frame.get("data").or_else(|| frame.get("params"));
        let session_id = frame
            .get("session_id")
            .and_then(Value::as_str)
            .or_else(|| {
                payload
                    .and_then(|p| p.get("session_id"))
                    .and_then(Value::as_str)
            });
        Some((event_name, session_id, payload))
    }

    fn parse_cancel_events(
        event_name: &str,
        payload: Option<&Value>,
        server_req_to_approval_id: &mut HashMap<String, String>,
    ) -> Vec<HarnessEvent> {
        let Some(p) = payload else {
            return Vec::new();
        };
        match event_name {
            "request.cancel" => {
                let mapped = p
                    .get("id")
                    .and_then(Self::json_id_to_string)
                    .and_then(|srq_id| server_req_to_approval_id.remove(&srq_id));
                let request_id = mapped.or_else(|| {
                    p.get("request_id")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                });
                request_id
                    .map(|request_id| HarnessEvent::ApprovalCancelled { request_id })
                    .into_iter()
                    .collect()
            }
            "approval.cancelled" => {
                if let Some(arr) = p.get("request_ids").and_then(Value::as_array) {
                    return arr
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|request_id| HarnessEvent::ApprovalCancelled {
                            request_id: request_id.to_string(),
                        })
                        .collect();
                }
                p.get("request_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|request_id| HarnessEvent::ApprovalCancelled {
                        request_id: request_id.to_string(),
                    })
                    .into_iter()
                    .collect()
            }
            _ => Vec::new(),
        }
    }

    pub fn parse_gateway_event(frame: &Value) -> Option<HarnessEvent> {
        let (event_name, session_id, payload) = Self::extract_event_fields(frame)?;

        match event_name {
            "message.delta" => {
                let text = payload
                    .and_then(|p| {
                        p.get("text")
                            .or_else(|| p.get("delta"))
                            .or_else(|| p.get("content"))
                    })
                    .and_then(Value::as_str)?;
                Some(HarnessEvent::Delta(text.to_string()))
            }
            "message.complete" => Some(HarnessEvent::Done),
            "tool.start" => {
                let name = payload
                    .and_then(|p| {
                        p.get("tool_name")
                            .or_else(|| p.get("name"))
                            .or_else(|| p.get("tool"))
                    })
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
            "approval" | "approval.request" => {
                let req = Self::parse_approval_request(payload, session_id.unwrap_or(""))?;
                Some(HarnessEvent::ApprovalRequest(req))
            }
            "request.cancel" | "approval.cancelled" => {
                let mut map = HashMap::new();
                Self::parse_cancel_events(event_name, payload, &mut map)
                    .into_iter()
                    .next()
            }
            _ => None,
        }
    }

    #[cfg(test)]
    fn parse_gateway_event_for_session(
        frame: &Value,
        target_session_id: &str,
        streamed_in_segment: &mut bool,
    ) -> Vec<HarnessEvent> {
        let mut current_segment = None;
        let mut map = HashMap::new();
        Self::parse_gateway_event_for_session_with_map(
            frame,
            target_session_id,
            &mut current_segment,
            streamed_in_segment,
            &mut map,
        )
    }

    fn parse_gateway_event_for_session_with_map(
        frame: &Value,
        target_session_id: &str,
        current_segment: &mut Option<i64>,
        streamed_in_segment: &mut bool,
        server_req_to_approval_id: &mut HashMap<String, String>,
    ) -> Vec<HarnessEvent> {
        let Some((event_name, event_sid, payload)) = Self::extract_event_fields(frame) else {
            return Vec::new();
        };
        if let Some(sid) = event_sid {
            if sid != target_session_id {
                return Vec::new();
            }
        }
        if let Some(payload_sid) = payload
            .and_then(|p| p.get("session_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if payload_sid != target_session_id {
                return Vec::new();
            }
        }

        match event_name {
            "message.delta" => {
                if payload.and_then(|p| p.get("text")).is_some_and(Value::is_null) {
                    *streamed_in_segment = false;
                    return vec![HarnessEvent::SegmentBoundary];
                }
                let Some(text) = payload
                    .and_then(|p| {
                        p.get("text")
                            .or_else(|| p.get("delta"))
                            .or_else(|| p.get("content"))
                    })
                    .and_then(Value::as_str)
                else {
                    return Vec::new();
                };
                let mut out = Vec::new();
                if let Some(seg) = payload
                    .and_then(|p| p.get("segment"))
                    .and_then(Value::as_i64)
                {
                    if let Some(prev) = *current_segment {
                        if seg != prev {
                            *streamed_in_segment = false;
                            out.push(HarnessEvent::SegmentBoundary);
                        }
                    }
                    *current_segment = Some(seg);
                }
                if !text.is_empty() {
                    *streamed_in_segment = true;
                    out.push(HarnessEvent::Delta(text.to_string()));
                }
                out
            }
            "message.interim" => {
                *streamed_in_segment = false;
                vec![HarnessEvent::SegmentBoundary]
            }
            "message.complete" => {
                let status = payload
                    .and_then(|p| p.get("status").or_else(|| p.get("outcome")))
                    .and_then(Value::as_str);
                if matches!(status, Some("error") | Some("failed")) {
                    let msg = payload
                        .and_then(|p| p.get("error").or_else(|| p.get("message")))
                        .and_then(Value::as_str)
                        .unwrap_or("hermes gateway turn failed")
                        .to_string();
                    return vec![HarnessEvent::Error(msg)];
                }
                let mut out = Vec::new();
                if !*streamed_in_segment {
                    if let Some(text) = payload
                        .and_then(|p| p.get("text").or_else(|| p.get("content")))
                        .and_then(Value::as_str)
                    {
                        if !text.is_empty() {
                            *streamed_in_segment = true;
                            out.push(HarnessEvent::Delta(text.to_string()));
                        }
                    }
                }
                out.push(HarnessEvent::Done);
                out
            }
            "approval" | "approval.request" => {
                let sid = event_sid.unwrap_or(target_session_id);
                let Some(req) = Self::parse_approval_request(payload, sid) else {
                    return Vec::new();
                };
                if let Some(srq_id) = frame.get("id").and_then(Self::json_id_to_string) {
                    server_req_to_approval_id.insert(srq_id, req.request_id.clone());
                }
                vec![HarnessEvent::ApprovalRequest(req)]
            }
            "request.cancel" | "approval.cancelled" => {
                Self::parse_cancel_events(event_name, payload, server_req_to_approval_id)
            }
            "tool.start" => {
                *streamed_in_segment = false;
                Self::parse_gateway_event(frame).into_iter().collect()
            }
            "turn.error" => Self::parse_gateway_event(frame).into_iter().collect(),
            _ => Vec::new(),
        }
    }

    async fn control_query(&self, request: Value) -> Result<Value, HarnessError> {
        // Hermes control socket serves one JSON-RPC line per UnixStream connection.
        let stream = UnixStream::connect(&self.socket_path).await?;
        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);

        let payload = format!("{request}\n");
        write_half.write_all(payload.as_bytes()).await?;
        write_half.flush().await?;

        let mut line = String::new();
        reader.read_line(&mut line).await?;
        if line.trim().is_empty() {
            return Err(HarnessError::Protocol(
                "control socket closed without response".into(),
            ));
        }
        Ok(serde_json::from_str(line.trim())?)
    }

    async fn control_handshake(&self) -> Result<HandshakeInfo, HarnessError> {
        let identify_resp = self.control_query(Self::build_identify_request()).await?;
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

        let profile_label = identify_result
            .get("profile")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("default")
            .to_string();

        let ticket_resp = self
            .control_query(Self::build_ticket_request(&profile_id, &instance_id))
            .await?;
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
            profile_label,
            ticket,
        })
    }

    async fn connect_ws(&self) -> Result<(WsStream, HandshakeInfo), HarnessError> {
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
        let header_value = HeaderValue::from_str(&protocols)
            .map_err(|err| HarnessError::WebSocket(err.to_string()))?;
        request
            .headers_mut()
            .insert("Sec-WebSocket-Protocol", header_value);

        let (mut ws, _resp) = tokio_tungstenite::connect_async(request)
            .await
            .map_err(|err| HarnessError::WebSocket(err.to_string()))?;

        let cap_req = Self::build_client_capabilities_request(0);
        match Self::rpc_call_raw(&mut ws, 0, cap_req).await {
            Ok(frame) => {
                if let Some(err) = frame.get("error") {
                    tracing::debug!(error = %err, "client.capabilities returned error; continuing");
                }
            }
            Err(HarnessError::Protocol(msg)) => {
                tracing::debug!(error = %msg, "client.capabilities unsupported; continuing");
            }
            Err(err) => return Err(err),
        }

        Ok((ws, info))
    }

    async fn rpc_call_raw(
        ws: &mut WsStream,
        id: u64,
        payload: Value,
    ) -> Result<Value, HarnessError> {
        ws.send(Message::Text(payload.to_string().into()))
            .await
            .map_err(|err| HarnessError::WebSocket(err.to_string()))?;

        while let Some(msg) = ws.next().await {
            let msg = msg.map_err(|err| HarnessError::WebSocket(err.to_string()))?;
            let Message::Text(text) = msg else {
                continue;
            };
            let frame: Value = serde_json::from_str(&text)?;
            if frame.get("method").is_some() {
                continue;
            }
            if frame.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            return Ok(frame);
        }

        Err(HarnessError::Protocol(format!(
            "WebSocket closed before response to request id {id}"
        )))
    }

    async fn send_ws_rpc(
        &self,
        session_id: &str,
        id: u64,
        payload: Value,
    ) -> Result<Value, HarnessError> {
        let live_sender = self
            .live_ws_senders
            .lock()
            .await
            .get(session_id)
            .cloned();

        if let Some(tx) = live_sender {
            let (reply_tx, reply_rx) = oneshot::channel();
            if tx
                .send(WsRpcRequest {
                    id,
                    payload: payload.clone(),
                    reply: reply_tx,
                })
                .is_ok()
            {
                return match tokio::time::timeout(APPROVAL_RPC_TIMEOUT, reply_rx).await {
                    Ok(Ok(res)) => res,
                    Ok(Err(_)) => Err(HarnessError::Protocol(
                        "live WebSocket closed before RPC response".into(),
                    )),
                    Err(_) => Err(HarnessError::Protocol(
                        "timed out waiting for WebSocket RPC response".into(),
                    )),
                };
            }
        }

        // Fall back to a transient WebSocket connection when no live turn WS is open.
        let (mut ws, _info) = self.connect_ws().await?;
        let res = tokio::time::timeout(APPROVAL_RPC_TIMEOUT, Self::rpc_call_raw(&mut ws, id, payload))
            .await
            .map_err(|_| {
                HarnessError::Protocol("timed out waiting for transient WebSocket RPC response".into())
            })?;
        let _ = ws.close(None).await;
        res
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
        let frame = Self::rpc_call_raw(ws, id, payload).await?;
        if let Some(err) = frame.get("error") {
            return Err(HarnessError::Protocol(format!("{method} failed: {err}")));
        }
        Ok(frame.get("result").cloned().unwrap_or(Value::Null))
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
            if let Some(entry) = guard.as_mut() {
                if entry.last_used.elapsed() < self.session_idle_timeout {
                    entry.last_used = Instant::now();
                    return Ok(entry.session_id.clone());
                }
            }
        }

        self.create_and_cache_session().await
    }

    async fn create_and_cache_session(&self) -> Result<String, HarnessError> {
        let created = self
            .create_session(SessionCreateOpts {
                title: None,
                source: "cli".into(),
                metadata: Default::default(),
            })
            .await?;

        let mut guard = self.cached_session.lock().await;
        *guard = Some(CachedSession {
            session_id: created.session_id.clone(),
            last_used: Instant::now(),
        });
        Ok(created.session_id)
    }

    async fn clear_cached_session_if(&self, session_id: &str) {
        let mut guard = self.cached_session.lock().await;
        if guard
            .as_ref()
            .is_some_and(|entry| entry.session_id == session_id)
        {
            *guard = None;
        }
    }
}

#[async_trait]
impl AgentHarness for HermesGatewayHarness {
    async fn send_turn(&self, prompt: &str) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
        let session_id = self.cached_or_create_session().await?;
        let req = TurnRequest {
            session_id: session_id.clone(),
            prompt: prompt.to_string(),
            intent: TurnIntent::Queue,
            voice_turn: true,
            interrupted: false,
            reasoning_effort: None,
        };
        match self.submit_turn(req).await {
            Ok(rx) => Ok(rx),
            Err(HarnessError::Protocol(msg))
                if msg.contains("not_found") || msg.contains("profile_mismatch") =>
            {
                self.clear_cached_session_if(&session_id).await;
                let fresh_id = self.create_and_cache_session().await?;
                self.submit_turn(TurnRequest {
                    session_id: fresh_id,
                    prompt: prompt.to_string(),
                    intent: TurnIntent::Queue,
                    voice_turn: true,
                    interrupted: false,
                    reasoning_effort: None,
                })
                .await
            }
            Err(err) => Err(err),
        }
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

    async fn ack_approval(&self, session_id: &str, request_id: &str) -> Result<bool, HarnessError> {
        let id = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
        let req = Self::build_approval_received_request(id, session_id, request_id);
        let resp = self.send_ws_rpc(session_id, id, req).await?;
        Self::parse_ack_approval_response(&resp)
    }

    async fn respond_approval(
        &self,
        session_id: &str,
        request_id: &str,
        choice: &str,
        reason: Option<&str>,
    ) -> Result<usize, HarnessError> {
        let id = INPUT_SEQ.fetch_add(1, Ordering::Relaxed);
        let req = Self::build_approval_respond_request(id, session_id, request_id, choice, reason)?;
        let resp = self.send_ws_rpc(session_id, id, req).await?;
        Self::parse_respond_approval_response(&resp)
    }
}

#[async_trait]
impl SessionHarness for HermesGatewayHarness {
    async fn create_session(&self, opts: SessionCreateOpts) -> Result<SessionInfo, HarnessError> {
        let (mut ws, info) = self.connect_ws().await?;
        let params = Self::build_session_create_params(&info.profile_label, opts.title.as_deref());
        let result = Self::rpc_call(&mut ws, 1, "session.create", params).await?;
        let _ = ws.close(None).await;
        Self::parse_session_info(&result)
    }

    async fn submit_turn(
        &self,
        req: TurnRequest,
    ) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError> {
        let (mut ws, info) = self.connect_ws().await?;
        let resume_params = json!({
            "profile": info.profile_label,
            "session_id": req.session_id,
            "omit_messages": true,
        });
        let _ = Self::rpc_call(&mut ws, 1, "session.resume", resume_params).await?;

        let input_id = Self::next_input_id();
        let params = Self::build_prompt_submit_params(&info.profile_label, &req, &input_id);
        let _ = Self::rpc_call(&mut ws, 2, "prompt.submit", params).await?;

        let target_session_id = req.session_id;
        let _profile_id = info.profile_id;
        let (rpc_tx, mut rpc_rx) = mpsc::unbounded_channel::<WsRpcRequest>();
        let live_ws_senders = Arc::clone(&self.live_ws_senders);
        live_ws_senders
            .lock()
            .await
            .insert(target_session_id.clone(), rpc_tx.clone());

        let (tx, rx) = mpsc::channel(64);
        tokio::spawn(async move {
            let mut current_segment = None;
            let mut streamed_in_segment = false;
            let mut server_req_to_approval_id: HashMap<String, String> = HashMap::new();
            let mut pending_rpcs: HashMap<u64, oneshot::Sender<Result<Value, HarnessError>>> =
                HashMap::new();

            loop {
                tokio::select! {
                    maybe_rpc = rpc_rx.recv() => {
                        if let Some(rpc_req) = maybe_rpc {
                            if let Err(err) = ws
                                .send(Message::Text(rpc_req.payload.to_string().into()))
                                .await
                            {
                                let _ = rpc_req.reply.send(Err(HarnessError::WebSocket(err.to_string())));
                                break;
                            }
                            pending_rpcs.insert(rpc_req.id, rpc_req.reply);
                        }
                    }
                    maybe_msg = ws.next() => {
                        match maybe_msg {
                            Some(Ok(Message::Text(text))) => {
                                if let Ok(frame) = serde_json::from_str::<Value>(&text) {
                                    if frame.get("method").is_none() {
                                        if let Some(resp_id) = frame.get("id").and_then(Value::as_u64) {
                                            if let Some(reply) = pending_rpcs.remove(&resp_id) {
                                                let _ = reply.send(Ok(frame));
                                                continue;
                                            }
                                        }
                                    }
                                    let events = Self::parse_gateway_event_for_session_with_map(
                                        &frame,
                                        &target_session_id,
                                        &mut current_segment,
                                        &mut streamed_in_segment,
                                        &mut server_req_to_approval_id,
                                    );
                                    for ev in events {
                                        let terminal =
                                            matches!(ev, HarnessEvent::Done | HarnessEvent::Error(_));
                                        if tx.send(ev).await.is_err() || terminal {
                                            let _ = ws.close(None).await;
                                            for (_, reply) in pending_rpcs.drain() {
                                                let _ = reply.send(Err(HarnessError::Protocol(
                                                    "WebSocket closed before RPC response".into(),
                                                )));
                                            }
                                            let mut senders = live_ws_senders.lock().await;
                                            if senders
                                                .get(&target_session_id)
                                                .is_some_and(|cur| cur.same_channel(&rpc_tx))
                                            {
                                                senders.remove(&target_session_id);
                                            }
                                            return;
                                        }
                                    }
                                }
                            }
                            Some(Ok(Message::Close(_))) | None => {
                                break;
                            }
                            Some(Err(err)) => {
                                let _ = tx.send(HarnessEvent::Error(err.to_string())).await;
                                break;
                            }
                            Some(Ok(_)) => {}
                        }
                    }
                }
            }

            let _ = ws.close(None).await;
            for (_, reply) in pending_rpcs.drain() {
                let _ = reply.send(Err(HarnessError::Protocol(
                    "WebSocket closed before RPC response".into(),
                )));
            }
            let mut senders = live_ws_senders.lock().await;
            if senders
                .get(&target_session_id)
                .is_some_and(|cur| cur.same_channel(&rpc_tx))
            {
                senders.remove(&target_session_id);
            }
        });

        Ok(rx)
    }

    async fn interrupt(&self, session_id: &str) -> Result<(), HarnessError> {
        let (mut ws, info) = self.connect_ws().await?;
        let resume_result = Self::rpc_call(
            &mut ws,
            1,
            "session.resume",
            json!({
                "profile": info.profile_label,
                "session_id": session_id,
                "omit_messages": true,
            }),
        )
        .await?;
        let execution_generation = resume_result
            .get("execution_generation")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let params = json!({
            "profile": info.profile_label,
            "session_id": session_id,
            "execution_generation": execution_generation,
        });
        let _ = Self::rpc_call(&mut ws, 2, "session.interrupt", params).await?;
        let _ = ws.close(None).await;
        Ok(())
    }

    async fn list_sessions(&self) -> Result<Vec<SessionInfo>, HarnessError> {
        let (mut ws, info) = self.connect_ws().await?;
        let params = json!({
            "profile": info.profile_label,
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
        let (mut ws, info) = self.connect_ws().await?;
        let params = json!({
            "profile": info.profile_label,
            "session_id": session_id,
        });
        match Self::rpc_call(&mut ws, 1, "session.close", params).await {
            Ok(_) => {}
            Err(HarnessError::Protocol(msg)) if msg.contains("unknown_method") || msg.contains("-32601") => {}
            Err(err) => {
                let _ = ws.close(None).await;
                return Err(err);
            }
        }
        let _ = ws.close(None).await;
        self.clear_cached_session_if(session_id).await;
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
    fn builds_session_create_and_prompt_submit_params() {
        assert_eq!(
            HermesGatewayHarness::build_session_create_params("default", None),
            json!({
                "profile": "default",
                "source": "cli",
                "follow_profile_config": true,
            })
        );
        assert_eq!(
            HermesGatewayHarness::build_session_create_params("default", Some("Voice")),
            json!({
                "profile": "default",
                "title": "Voice",
                "source": "cli",
                "follow_profile_config": true,
            })
        );
        let req = TurnRequest {
            session_id: "sid-1".into(),
            prompt: "hi".into(),
            intent: TurnIntent::Queue,
            voice_turn: true,
            interrupted: false,
            reasoning_effort: None,
        };
        assert_eq!(
            HermesGatewayHarness::build_prompt_submit_params("default", &req, "input-1"),
            json!({
                "profile": "default",
                "session_id": "sid-1",
                "input_id": "input-1",
                "text": "hi",
                "surface": "voice-live",
                "voice_turn": true,
                "interrupted": false,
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
    fn parses_hermes_v1_jsonrpc_and_legacy_event_frames() {
        assert_eq!(
            HermesGatewayHarness::parse_gateway_event(&json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "message.delta",
                    "session_id": "sid-1",
                    "payload": { "text": "你好" }
                }
            })),
            Some(HarnessEvent::Delta("你好".into()))
        );
        assert_eq!(
            HermesGatewayHarness::parse_gateway_event(&json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "tool.start",
                    "session_id": "sid-1",
                    "payload": {
                        "tool_name": "mcp__deck_home_assistant__ha_search_entities",
                        "args": { "domain": "light" }
                    }
                }
            })),
            Some(HarnessEvent::ToolCall {
                name: "mcp__deck_home_assistant__ha_search_entities".into(),
                args: json!({ "domain": "light" })
            })
        );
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

        let mut streamed = false;
        // Ignores events from a different session
        assert!(HermesGatewayHarness::parse_gateway_event_for_session(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "message.delta",
                    "session_id": "other-sid",
                    "payload": { "text": "ignore" }
                }
            }),
            "sid-1",
            &mut streamed,
        )
        .is_empty());
        assert!(!streamed);

        // Falls back to message.complete.payload.text if no deltas were streamed
        let complete_events = HermesGatewayHarness::parse_gateway_event_for_session(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "message.complete",
                    "session_id": "sid-1",
                    "payload": { "text": "final text", "status": "complete" }
                }
            }),
            "sid-1",
            &mut streamed,
        );
        assert_eq!(
            complete_events,
            vec![HarnessEvent::Delta("final text".into()), HarnessEvent::Done]
        );
        assert!(streamed);
    }

    #[test]
    fn parses_approval_request_frames_and_defaults_empty_choices() {
        let mut streamed = false;
        let rpc_events = HermesGatewayHarness::parse_gateway_event_for_session(
            &json!({
                "jsonrpc": "2.0",
                "method": "approval",
                "params": {
                    "request_id": "req-123",
                    "command": "systemctl --user restart pipewire",
                    "description": "Restart audio daemon",
                    "choices": ["once", "session", "always", "deny"],
                    "tool_name": "terminal",
                    "kind": "command",
                    "risk": "medium",
                    "smart_denied": false
                }
            }),
            "sid-fallback",
            &mut streamed,
        );
        assert_eq!(
            rpc_events,
            vec![HarnessEvent::ApprovalRequest(ApprovalRequest {
                request_id: "req-123".into(),
                session_id: "sid-fallback".into(),
                command: "systemctl --user restart pipewire".into(),
                description: "Restart audio daemon".into(),
                choices: vec!["once".into(), "session".into(), "always".into(), "deny".into()],
                tool_name: Some("terminal".into()),
                kind: Some("command".into()),
                risk: Some("medium".into()),
                smart_denied: false,
            })]
        );

        let envelope_events = HermesGatewayHarness::parse_gateway_event_for_session(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "approval.request",
                    "session_id": "sid-1",
                    "payload": {
                        "request_id": "req-456",
                        "command": "rm -rf /tmp/foo",
                        "choices": []
                    }
                }
            }),
            "sid-1",
            &mut streamed,
        );
        assert_eq!(
            envelope_events,
            vec![HarnessEvent::ApprovalRequest(ApprovalRequest {
                request_id: "req-456".into(),
                session_id: "sid-1".into(),
                command: "rm -rf /tmp/foo".into(),
                description: "".into(),
                choices: vec!["once".into(), "deny".into()],
                tool_name: None,
                kind: None,
                risk: None,
                smart_denied: false,
            })]
        );
    }

    #[test]
    fn parses_approval_cancelled_and_request_cancel_frames() {
        let mut streamed = false;
        assert_eq!(
            HermesGatewayHarness::parse_gateway_event_for_session(
                &json!({
                    "jsonrpc": "2.0",
                    "method": "request.cancel",
                    "params": { "request_id": "req-123" }
                }),
                "sid-1",
                &mut streamed,
            ),
            vec![HarnessEvent::ApprovalCancelled {
                request_id: "req-123".into()
            }]
        );
        assert_eq!(
            HermesGatewayHarness::parse_gateway_event(&json!({
                "event": "approval.cancelled",
                "data": { "request_id": "req-456" }
            })),
            Some(HarnessEvent::ApprovalCancelled {
                request_id: "req-456".into()
            })
        );
        assert_eq!(
            HermesGatewayHarness::parse_gateway_event(&json!({
                "event": "approval.cancelled",
                "data": { "request_id": "   " }
            })),
            None
        );
    }

    #[test]
    fn builds_approval_respond_request_and_validates_choice() {
        let without_reason = HermesGatewayHarness::build_approval_respond_request(
            7,
            "sid-1",
            "req-123",
            "once",
            None,
        )
        .unwrap();
        assert_eq!(
            without_reason,
            json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "approval.respond",
                "params": {
                    "session_id": "sid-1",
                    "request_id": "req-123",
                    "choice": "once"
                }
            })
        );

        let with_reason = HermesGatewayHarness::build_approval_respond_request(
            8,
            "sid-1",
            "req-123",
            "deny",
            Some("not now"),
        )
        .unwrap();
        assert_eq!(
            with_reason,
            json!({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "approval.respond",
                "params": {
                    "session_id": "sid-1",
                    "request_id": "req-123",
                    "choice": "deny",
                    "reason": "not now"
                }
            })
        );

        assert!(HermesGatewayHarness::build_approval_respond_request(
            9,
            "sid-1",
            "req-123",
            "always_allow",
            None
        )
        .is_err());
    }

    #[test]
    fn builds_client_capabilities_request() {
        assert_eq!(
            HermesGatewayHarness::build_client_capabilities_request(0),
            json!({
                "jsonrpc": "2.0",
                "id": 0,
                "method": "client.capabilities",
                "params": {
                    "server_requests": true,
                }
            })
        );
    }

    #[test]
    fn maps_request_cancel_srq_id_back_to_approval_request_id() {
        let mut current_segment = None;
        let mut streamed = false;
        let mut map = HashMap::new();
        let approval_events = HermesGatewayHarness::parse_gateway_event_for_session_with_map(
            &json!({
                "jsonrpc": "2.0",
                "id": "srq-42",
                "method": "approval",
                "params": {
                    "session_id": "sid-1",
                    "request_id": "req-abc",
                    "command": "ls",
                }
            }),
            "sid-1",
            &mut current_segment,
            &mut streamed,
            &mut map,
        );
        assert_eq!(approval_events.len(), 1);
        assert_eq!(map.get("srq-42").map(String::as_str), Some("req-abc"));

        let cancel_events = HermesGatewayHarness::parse_gateway_event_for_session_with_map(
            &json!({
                "jsonrpc": "2.0",
                "method": "request.cancel",
                "params": {
                    "session_id": "sid-1",
                    "id": "srq-42",
                }
            }),
            "sid-1",
            &mut current_segment,
            &mut streamed,
            &mut map,
        );
        assert_eq!(
            cancel_events,
            vec![HarnessEvent::ApprovalCancelled {
                request_id: "req-abc".into()
            }]
        );
        assert!(!map.contains_key("srq-42"));
    }

    #[test]
    fn emits_segment_boundaries_and_ignores_reasoning_events() {
        let mut current_segment = None;
        let mut streamed = false;
        let mut map = HashMap::new();

        // message.delta with text: null -> SegmentBoundary
        let null_events = HermesGatewayHarness::parse_gateway_event_for_session_with_map(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "message.delta",
                    "session_id": "sid-1",
                    "payload": { "text": null }
                }
            }),
            "sid-1",
            &mut current_segment,
            &mut streamed,
            &mut map,
        );
        assert_eq!(null_events, vec![HarnessEvent::SegmentBoundary]);
        assert!(!streamed);

        // message.interim -> SegmentBoundary
        let interim_events = HermesGatewayHarness::parse_gateway_event_for_session_with_map(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "message.interim",
                    "session_id": "sid-1",
                    "payload": { "text": "Checking..." }
                }
            }),
            "sid-1",
            &mut current_segment,
            &mut streamed,
            &mut map,
        );
        assert_eq!(interim_events, vec![HarnessEvent::SegmentBoundary]);
        assert!(!streamed);

        // segment: 0 then segment: 1 -> SegmentBoundary emitted between them
        let seg0 = HermesGatewayHarness::parse_gateway_event_for_session_with_map(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "message.delta",
                    "session_id": "sid-1",
                    "payload": { "segment": 0, "text": "First " }
                }
            }),
            "sid-1",
            &mut current_segment,
            &mut streamed,
            &mut map,
        );
        assert_eq!(seg0, vec![HarnessEvent::Delta("First ".into())]);
        assert_eq!(current_segment, Some(0));
        assert!(streamed);

        let seg1 = HermesGatewayHarness::parse_gateway_event_for_session_with_map(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "message.delta",
                    "session_id": "sid-1",
                    "payload": { "segment": 1, "text": "Second" }
                }
            }),
            "sid-1",
            &mut current_segment,
            &mut streamed,
            &mut map,
        );
        assert_eq!(
            seg1,
            vec![
                HarnessEvent::SegmentBoundary,
                HarnessEvent::Delta("Second".into())
            ]
        );
        assert_eq!(current_segment, Some(1));
        assert!(streamed);

        // reasoning/thinking events remain ignored
        for ignored in ["reasoning.delta", "reasoning.available", "thinking.delta"] {
            let evs = HermesGatewayHarness::parse_gateway_event_for_session_with_map(
                &json!({
                    "jsonrpc": "2.0",
                    "method": "event",
                    "params": {
                        "type": ignored,
                        "session_id": "sid-1",
                        "payload": { "text": "hidden" }
                    }
                }),
                "sid-1",
                &mut current_segment,
                &mut streamed,
                &mut map,
            );
            assert!(evs.is_empty(), "expected {ignored} to be ignored");
        }

        // message.delta(segment: 0) -> message.interim -> tool.start -> message.complete(text: "final")
        let mut seg = None;
        let mut streamed_seg = false;
        let mut id_map = HashMap::new();
        let ev1 = HermesGatewayHarness::parse_gateway_event_for_session_with_map(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "message.delta",
                    "session_id": "sid-1",
                    "payload": { "segment": 0, "text": "Interim note" }
                }
            }),
            "sid-1",
            &mut seg,
            &mut streamed_seg,
            &mut id_map,
        );
        assert_eq!(ev1, vec![HarnessEvent::Delta("Interim note".into())]);
        let ev2 = HermesGatewayHarness::parse_gateway_event_for_session_with_map(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "message.interim",
                    "session_id": "sid-1",
                    "payload": {}
                }
            }),
            "sid-1",
            &mut seg,
            &mut streamed_seg,
            &mut id_map,
        );
        assert_eq!(ev2, vec![HarnessEvent::SegmentBoundary]);
        let ev3 = HermesGatewayHarness::parse_gateway_event_for_session_with_map(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "tool.start",
                    "session_id": "sid-1",
                    "payload": { "tool_name": "read_file", "args": {} }
                }
            }),
            "sid-1",
            &mut seg,
            &mut streamed_seg,
            &mut id_map,
        );
        assert_eq!(
            ev3,
            vec![HarnessEvent::ToolCall {
                name: "read_file".into(),
                args: json!({})
            }]
        );
        assert!(!streamed_seg);
        let ev4 = HermesGatewayHarness::parse_gateway_event_for_session_with_map(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "message.complete",
                    "session_id": "sid-1",
                    "payload": { "text": "final", "status": "complete" }
                }
            }),
            "sid-1",
            &mut seg,
            &mut streamed_seg,
            &mut id_map,
        );
        assert_eq!(
            ev4,
            vec![HarnessEvent::Delta("final".into()), HarnessEvent::Done]
        );
    }

    #[test]
    fn parses_plural_approval_cancelled_request_ids() {
        let mut streamed = false;
        let events = HermesGatewayHarness::parse_gateway_event_for_session(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "approval.cancelled",
                    "session_id": "sid-1",
                    "payload": {
                        "request_ids": ["r1", "  ", "r2"]
                    }
                }
            }),
            "sid-1",
            &mut streamed,
        );
        assert_eq!(
            events,
            vec![
                HarnessEvent::ApprovalCancelled {
                    request_id: "r1".into()
                },
                HarnessEvent::ApprovalCancelled {
                    request_id: "r2".into()
                },
            ]
        );
    }

    #[test]
    fn filters_out_mismatched_payload_session_id() {
        let mut streamed = false;
        let approval_events = HermesGatewayHarness::parse_gateway_event_for_session(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "approval.request",
                    "payload": {
                        "session_id": "other-sid",
                        "request_id": "req-leak",
                        "command": "echo nope",
                    }
                }
            }),
            "sid-1",
            &mut streamed,
        );
        assert!(approval_events.is_empty());

        assert!(HermesGatewayHarness::parse_approval_request(
            Some(&json!({
                "session_id": "other-sid",
                "request_id": "req-leak",
                "command": "echo nope",
            })),
            "sid-1"
        )
        .is_none());

        let delta_events = HermesGatewayHarness::parse_gateway_event_for_session(
            &json!({
                "jsonrpc": "2.0",
                "method": "event",
                "params": {
                    "type": "message.delta",
                    "payload": {
                        "session_id": "other-sid",
                        "text": "should not leak",
                    }
                }
            }),
            "sid-1",
            &mut streamed,
        );
        assert!(delta_events.is_empty());
        assert!(!streamed);
    }

    #[test]
    fn parses_ack_and_respond_approval_responses_strictly() {
        assert_eq!(
            HermesGatewayHarness::parse_ack_approval_response(&json!({
                "jsonrpc": "2.0",
                "id": 1,
                "result": { "acknowledged": true }
            }))
            .unwrap(),
            true
        );
        assert!(HermesGatewayHarness::parse_ack_approval_response(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "error": { "code": -32000, "message": "nope" }
        }))
        .is_err());
        assert!(HermesGatewayHarness::parse_ack_approval_response(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "ok": false,
            "result": { "acknowledged": true }
        }))
        .is_err());
        assert!(HermesGatewayHarness::parse_ack_approval_response(&json!({
            "jsonrpc": "2.0",
            "id": 1
        }))
        .is_err());
        assert!(HermesGatewayHarness::parse_ack_approval_response(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "result": {}
        }))
        .is_err());

        assert_eq!(
            HermesGatewayHarness::parse_respond_approval_response(&json!({
                "jsonrpc": "2.0",
                "id": 2,
                "result": { "resolved": 1 }
            }))
            .unwrap(),
            1
        );
        assert!(HermesGatewayHarness::parse_respond_approval_response(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "error": { "code": -32000, "message": "failed" }
        }))
        .is_err());
        assert!(HermesGatewayHarness::parse_respond_approval_response(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "ok": false,
            "result": { "resolved": 1 }
        }))
        .is_err());
        assert!(HermesGatewayHarness::parse_respond_approval_response(&json!({
            "jsonrpc": "2.0",
            "id": 2
        }))
        .is_err());
        assert!(HermesGatewayHarness::parse_respond_approval_response(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "result": { "resolved": "1" }
        }))
        .is_err());
    }
}
