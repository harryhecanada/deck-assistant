use std::collections::BTreeMap;
use std::path::{Path as FsPath, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderValue, Method, StatusCode, Uri};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use deck_audio_in::ChimeKind;
use deck_core::{
    extract_emotion_tag, is_safe_avatar_id, AssistantState, AudioSettingsPatch, AvatarInfo,
    AvatarManifest, ControlFrame, StateEvent, TimerStatus, TrainingStatus, UiSnapshot,
    ALLOWED_EMOTIONS, ALLOWED_VOCAL_CUES, API_VERSION,
};
use deck_harness::HarnessEvent;
use deck_session::{detect_current_session, execute_switch_plan, plan_switch, SessionMode};
use futures_util::{SinkExt, Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

use crate::hardware;
use crate::plans::{CreatePlanBody, PlanDecisionBody, RevisePlanBody};
use crate::smarthome;
use crate::state::{
    save_persisted_active_avatar, unix_now, unix_now_f64, AppState, PendingApproval, WsMessage,
};
use crate::tts_cache;

const FALLBACK_STATUS_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Deck Assistant API Ready</title>
<style>
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #090f1c; color: #f2f6ff; display: grid; place-items: center; min-height: 100vh; padding: 24px; }
  main { max-width: 620px; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.14); border-radius: 18px; padding: 28px; }
  h1 { margin: 0 0 12px; font-size: 26px; }
  p { color: #a7b7d4; line-height: 1.5; }
  code { background: rgba(255,255,255,0.1); padding: 2px 6px; border-radius: 6px; color: #7cc4ff; }
  a { color: #7cc4ff; }
</style>
</head>
<body>
  <main>
    <h1>Deck Assistant Daemon Ready</h1>
    <p>The backend HTTP &amp; WebSocket API (v1) is running, but no static frontend bundle was found.</p>
    <p>Deploy <code>deck-assistant-ui</code> to <code>~/.local/share/deck-assistant/ui/</code> or <code>/usr/share/deck-assistant/ui/</code> (or configure <code>[web].ui_dir</code>), then reload this page.</p>
    <p>Diagnostics: <a href="/api/health">/api/health</a> · <a href="/api/snapshot">/api/snapshot</a></p>
  </main>
</body>
</html>
"#;

fn is_localhost_origin(origin: &HeaderValue) -> bool {
    let Ok(raw) = origin.to_str() else {
        return false;
    };
    let Ok(uri) = raw.parse::<Uri>() else {
        return false;
    };
    if !matches!(uri.scheme_str(), Some("http") | Some("https")) {
        return false;
    }
    if raw.ends_with('/') || uri.path_and_query().is_some_and(|pq| pq.as_str() != "/") {
        return false;
    }
    let Some(authority) = uri.authority() else {
        return false;
    };
    if authority.as_str().contains('@') {
        return false;
    }
    let host = authority.host();
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1"
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let localhost_cors = CorsLayer::new()
        .allow_origin(AllowOrigin::predicate(|origin, _| {
            is_localhost_origin(origin)
        }))
        .allow_methods(Any)
        .allow_headers(Any);

    // Keep wildcard CORS strictly on /avatars/* so sandbox="allow-scripts"
    // opaque-origin iframes (Origin: null) can fetch their own .vrm/.wasm/assets.
    let avatar_cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::HEAD, Method::OPTIONS])
        .allow_headers(Any);

    let api_router = Router::new()
        .route("/api/health", get(get_health))
        .route("/api/snapshot", get(get_snapshot))
        .route("/ws", get(ws_handler))
        .route("/api/voice/prompt", post(post_voice_prompt))
        .route("/api/voice/wake", post(post_voice_wake))
        .route("/api/voice/event", post(post_voice_event))
        .route("/api/voice/turn", post(post_voice_turn))
        .route("/api/approvals", get(get_approvals))
        .route("/api/approvals/respond", post(post_approval_respond))
        .route("/api/plans", get(get_plans).post(post_create_plan))
        .route("/api/plans/:id", get(get_plan).post(post_revise_plan))
        .route("/api/plans/:id/decision", post(post_plan_decision))
        .route("/api/voice/floor", get(get_voice_floor))
        .route("/api/voice/control", post(post_voice_control))
        .route("/api/voice/hs/status", get(get_voice_hs_status))
        .route(
            "/api/voice/feedback/settings",
            get(get_voice_feedback_settings).post(post_voice_feedback_settings),
        )
        .route("/api/voice/vad", get(get_voice_vad).post(post_voice_vad))
        .route(
            "/api/voice/settings",
            get(get_voice_settings).post(post_voice_settings),
        )
        .route("/api/timers", post(create_timer))
        .route("/api/timers/:id/pause", post(pause_timer))
        .route("/api/timers/:id/resume", post(resume_timer))
        .route("/api/timers/:id/dismiss", post(dismiss_timer))
        .route("/api/timers/:id", delete(delete_timer))
        .route("/api/device/brightness", post(set_brightness))
        .route("/api/device/volume", post(set_volume))
        .route("/api/device/mic-mute", post(set_mic_mute))
        .route("/api/device/dnd", post(set_dnd))
        .route("/api/smarthome/action", post(post_smarthome_action))
        .route("/api/session/switch", post(post_session_switch))
        .route("/api/config/home-assistant", post(post_ha_config))
        .route("/api/wake/samples", get(get_wake_samples))
        .route("/api/wake/record", post(post_wake_record))
        .route("/api/training/status", get(get_training_status))
        .route("/api/training/toggle", post(post_training_toggle))
        .route("/api/tts", post(post_tts))
        .route("/api/tts/stop", post(post_tts_stop))
        .route("/api/tts/edge", get(get_tts_edge_pcm))
        .route("/api/tts/pcm", get(get_tts_edge_pcm))
        .route("/api/avatars", get(get_avatars))
        .route("/api/avatar/select", post(post_avatar_select))
        .route("/api/avatar/emotion", post(post_avatar_emotion))
        .layer(localhost_cors);

    let avatar_router = Router::new()
        .route("/avatars/:id/*path", get(serve_avatar_asset))
        .layer(avatar_cors);

    Router::new()
        .merge(api_router)
        .merge(avatar_router)
        .fallback(serve_ui_asset)
        .with_state(state)
}

pub fn resolve_ui_dir(configured: Option<&str>) -> Option<PathBuf> {
    if let Some(raw) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        let dir = PathBuf::from(raw);
        return dir.join("index.html").is_file().then_some(dir);
    }

    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        let user_ui = home.join(".local/share/deck-assistant/ui");
        if user_ui.join("index.html").is_file() {
            return Some(user_ui);
        }
    }

    let system_ui = PathBuf::from("/usr/share/deck-assistant/ui");
    if system_ui.join("index.html").is_file() {
        return Some(system_ui);
    }

    None
}

#[derive(Debug, Deserialize)]
struct ApprovalRespondBody {
    request_id: String,
    choice: String,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    session_id: Option<String>,
}

const VALID_APPROVAL_CHOICES: &[&str] = &["once", "session", "always", "deny"];

async fn get_approvals(State(state): State<Arc<AppState>>) -> Json<Value> {
    let pending = state.pending_approvals.read().await.clone();
    Json(json!({ "pending": pending }))
}

async fn post_approval_respond(
    State(state): State<Arc<AppState>>,
    Json(body): Json<ApprovalRespondBody>,
) -> Response {
    let request_id = body.request_id.trim().to_string();
    let choice = body.choice.trim().to_string();
    if request_id.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "request_id is required" })),
        )
            .into_response();
    }
    if !VALID_APPROVAL_CHOICES.contains(&choice.as_str()) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("invalid approval choice: {choice}") })),
        )
            .into_response();
    }

    let pending_entry = state
        .pending_approvals
        .read()
        .await
        .iter()
        .find(|item| item.request_id == request_id)
        .cloned();

    let session_id = pending_entry
        .as_ref()
        .map(|item| item.session_id.clone())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            body.session_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
        });

    let Some(session_id) = session_id else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("unknown approval request_id: {request_id}") })),
        )
            .into_response();
    };

    if let Some(entry) = &pending_entry {
        if !entry.choices.is_empty() && !entry.choices.iter().any(|c| c == &choice) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "error": format!("choice '{choice}' is not allowed for request_id '{request_id}'")
                })),
            )
                .into_response();
        }
    }

    match state
        .harness
        .respond_approval(&session_id, &request_id, &choice, body.reason.as_deref())
        .await
    {
        Ok(resolved) => {
            state.remove_pending_approval(&request_id).await;
            let _ = state.ws_tx.send(WsMessage::ApprovalResolved {
                request_id: request_id.clone(),
                choice: Some(choice.clone()),
                resolved,
            });
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "request_id": request_id,
                    "choice": choice,
                    "resolved": resolved,
                })),
            )
                .into_response()
        }
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": err.to_string() })),
        )
            .into_response(),
    }
}

async fn get_plans(State(state): State<Arc<AppState>>) -> Json<Value> {
    let (active_plan, plans) = state.plans.list().await;
    Json(json!({
        "active_plan": active_plan,
        "plans": plans,
    }))
}

async fn post_create_plan(
    State(state): State<Arc<AppState>>,
    Json(body): Json<CreatePlanBody>,
) -> Response {
    match state.plans.create(body).await {
        Ok(plan) => {
            let _ = state.ws_tx.send(WsMessage::PlanUpdated { plan: plan.clone() });
            (
                StatusCode::CREATED,
                Json(json!({ "ok": true, "plan": plan })),
            )
                .into_response()
        }
        Err(err) => (StatusCode::BAD_REQUEST, Json(json!({ "error": err }))).into_response(),
    }
}

async fn get_plan(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    match state.plans.get(&id).await {
        Some(plan) => (StatusCode::OK, Json(plan)).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("plan not found: {id}") })),
        )
            .into_response(),
    }
}

async fn post_revise_plan(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(body): Json<RevisePlanBody>,
) -> Response {
    match state.plans.revise(&id, body).await {
        Ok(Some(plan)) => {
            let _ = state.ws_tx.send(WsMessage::PlanUpdated { plan: plan.clone() });
            (StatusCode::OK, Json(json!({ "ok": true, "plan": plan }))).into_response()
        }
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("plan not found: {id}") })),
        )
            .into_response(),
        Err(err) => (StatusCode::BAD_REQUEST, Json(json!({ "error": err }))).into_response(),
    }
}

async fn post_plan_decision(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(body): Json<PlanDecisionBody>,
) -> Response {
    let action = body.action.trim().to_ascii_lowercase();
    match state.plans.decide(&id, body).await {
        Ok(Some(plan)) => {
            let _ = state.ws_tx.send(WsMessage::PlanUpdated { plan: plan.clone() });
            if action == "dismiss" {
                let _ = state.ws_tx.send(WsMessage::PlanCleared {
                    plan_id: plan.id.clone(),
                });
            }
            (StatusCode::OK, Json(json!({ "ok": true, "plan": plan }))).into_response()
        }
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("plan not found: {id}") })),
        )
            .into_response(),
        Err(err) => (StatusCode::BAD_REQUEST, Json(json!({ "error": err }))).into_response(),
    }
}

async fn get_health(State(state): State<Arc<AppState>>) -> Json<Value> {
    let resolved = resolve_ui_dir(state.ui_dir.as_deref());
    let ui_available = resolved.is_some();
    let ui_dir = resolved.map(|p| p.to_string_lossy().into_owned());
    Json(json!({
        "ok": true,
        "api_version": API_VERSION,
        "ui_dir": ui_dir,
        "ui_available": ui_available,
    }))
}

fn percent_decode(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = (bytes[i + 1] as char).to_digit(16)?;
            let lo = (bytes[i + 2] as char).to_digit(16)?;
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn content_type_for_path(path: &FsPath) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("html") | Some("htm") => "text/html; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js") | Some("mjs") => "application/javascript; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("ico") => "image/x-icon",
        Some("woff2") => "font/woff2",
        Some("wasm") => "application/wasm",
        Some("vrm") | Some("glb") => "model/gltf-binary",
        Some("gltf") => "model/gltf+json",
        Some("moc3") | Some("bin") => "application/octet-stream",
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        _ => "application/octet-stream",
    }
}

fn build_asset_response(status: StatusCode, content_type: &'static str, body: Vec<u8>) -> Response {
    let mut resp = (status, body).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(content_type),
    );
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    resp
}

async fn serve_ui_asset(State(state): State<Arc<AppState>>, uri: Uri) -> Response {
    let raw_path = uri.path();
    if raw_path == "/api" || raw_path.starts_with("/api/") || raw_path == "/ws" {
        return StatusCode::NOT_FOUND.into_response();
    }

    let Some(decoded) = percent_decode(raw_path) else {
        return StatusCode::BAD_REQUEST.into_response();
    };

    if raw_path.contains("..")
        || decoded.contains("..")
        || raw_path.contains('\\')
        || decoded.contains('\\')
        || decoded.contains('\0')
    {
        return StatusCode::BAD_REQUEST.into_response();
    }

    let rel = decoded.trim_start_matches('/');
    let rel_file = if rel.is_empty() { "index.html" } else { rel };

    let Some(ui_dir) = resolve_ui_dir(state.ui_dir.as_deref()) else {
        if rel_file == "index.html" {
            return build_asset_response(
                StatusCode::OK,
                "text/html; charset=utf-8",
                FALLBACK_STATUS_HTML.as_bytes().to_vec(),
            );
        }
        return StatusCode::NOT_FOUND.into_response();
    };

    let Ok(canonical_root) = std::fs::canonicalize(&ui_dir) else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let candidate = ui_dir.join(rel_file);
    let Ok(canonical_target) = std::fs::canonicalize(&candidate) else {
        return StatusCode::NOT_FOUND.into_response();
    };

    if !canonical_target.starts_with(&canonical_root) {
        return StatusCode::BAD_REQUEST.into_response();
    }
    if !canonical_target.is_file() {
        return StatusCode::NOT_FOUND.into_response();
    }

    match tokio::fs::read(&canonical_target).await {
        Ok(bytes) => build_asset_response(
            StatusCode::OK,
            content_type_for_path(&canonical_target),
            bytes,
        ),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn get_snapshot(State(state): State<Arc<AppState>>) -> Json<UiSnapshot> {
    Json(state.snapshot().await)
}

async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}

async fn handle_ws(socket: WebSocket, state: Arc<AppState>) {
    let (mut sender, mut receiver) = socket.split();
    let mut rx = state.ws_tx.subscribe();

    let init = WsMessage::Snapshot {
        snapshot: state.snapshot().await,
    };
    if let Ok(payload) = serde_json::to_string(&init) {
        if sender.send(Message::Text(payload)).await.is_err() {
            return;
        }
    }

    let (settings, params) = state.get_audio_settings().await;
    let init_vad = WsMessage::VadConfig {
        sensitivity_pct: params.vad.sensitivity_pct,
        params: params.vad,
    };
    if let Ok(payload) = serde_json::to_string(&init_vad) {
        if sender.send(Message::Text(payload)).await.is_err() {
            return;
        }
    }
    let init_audio = WsMessage::AudioSettings { settings, params };
    if let Ok(payload) = serde_json::to_string(&init_audio) {
        if sender.send(Message::Text(payload)).await.is_err() {
            return;
        }
    }
    let init_floor = state.floor_state_ws_message().await;
    if let Ok(payload) = serde_json::to_string(&init_floor) {
        if sender.send(Message::Text(payload)).await.is_err() {
            return;
        }
    }

    let mut tick_interval = tokio::time::interval(Duration::from_millis(100));
    let mut idle_counter = 0u8;

    loop {
        tokio::select! {
            incoming = receiver.next() => {
                match incoming {
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Ping(data))) => {
                        if sender.send(Message::Pong(data)).await.is_err() {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            broadcast_msg = rx.recv() => {
                match broadcast_msg {
                    Ok(msg) => {
                        if let Ok(text) = serde_json::to_string(&msg) {
                            if sender.send(Message::Text(text)).await.is_err() {
                                break;
                            }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        let fresh = WsMessage::Snapshot {
                            snapshot: state.snapshot().await,
                        };
                        if let Ok(text) = serde_json::to_string(&fresh) {
                            if sender.send(Message::Text(text)).await.is_err() {
                                break;
                            }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            _ = tick_interval.tick() => {
                let (rms_db, level, st, health, emotion) = {
                    let hub = state.hub.read().await;
                    (
                        hub.audio_rms_db,
                        hub.audio_level,
                        hub.assistant_state,
                        hub.watchdog_health.clone(),
                        hub.avatar_emotion.clone(),
                    )
                };
                let active = st != AssistantState::Idle || level > 0.05;
                idle_counter = idle_counter.wrapping_add(1);
                if active || idle_counter % 10 == 0 {
                    let tick = WsMessage::AudioTick {
                        audio_rms_db: rms_db,
                        audio_level: level,
                        assistant_state: st,
                        watchdog_health: health,
                        avatar_emotion: Some(emotion),
                    };
                    if let Ok(text) = serde_json::to_string(&tick) {
                        if sender.send(Message::Text(text)).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DemuxEvent {
    Text(String),
    Emotion(String),
    VocalCue(String),
}

#[derive(Default)]
struct StreamingTagDemuxer {
    buf: String,
    in_xml_think: bool,
    trim_leading_ws: bool,
    current_emotion: Option<String>,
    emotion_dirty: bool,
}

impl StreamingTagDemuxer {
    const MAX_TAG_BUF_CHARS: usize = 16;

    fn emotion(&self) -> Option<&str> {
        self.current_emotion.as_deref()
    }

    fn take_emotion_update(&mut self) -> Option<String> {
        if self.emotion_dirty {
            self.emotion_dirty = false;
            self.current_emotion.clone()
        } else {
            None
        }
    }

    fn reset_segment(&mut self) {
        self.buf.clear();
        self.in_xml_think = false;
        self.trim_leading_ws = false;
    }

    fn push(&mut self, chunk: &str) -> Vec<DemuxEvent> {
        if chunk.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(chunk);
        self.drain(false)
    }

    fn finish(&mut self) -> Vec<DemuxEvent> {
        self.drain(true)
    }

    fn set_emotion(&mut self, tag: &str) {
        if self.current_emotion.as_deref() != Some(tag) {
            self.current_emotion = Some(tag.to_string());
            self.emotion_dirty = true;
        }
    }

    fn could_be_tag_prefix(after_open: &str) -> bool {
        let trimmed = after_open.trim_start();
        if trimmed.is_empty() {
            return true;
        }
        let lower = trimmed.to_ascii_lowercase();
        ALLOWED_EMOTIONS.iter().any(|e| e.starts_with(&lower))
            || ALLOWED_VOCAL_CUES.iter().any(|c| c.starts_with(&lower))
    }

    fn could_be_xml_open_prefix(s: &str) -> bool {
        let lower = s.to_ascii_lowercase();
        "<think".starts_with(&lower) || "<thinking".starts_with(&lower)
    }

    fn could_be_xml_close_prefix(s: &str) -> bool {
        let lower = s.to_ascii_lowercase();
        "</think>".starts_with(&lower) || "</thinking>".starts_with(&lower)
    }

    fn emit_text(&mut self, out: &mut String, text: &str) {
        if text.is_empty() {
            return;
        }
        let slice = if self.trim_leading_ws {
            let t = text.trim_start();
            if t.is_empty() {
                return;
            }
            self.trim_leading_ws = false;
            t
        } else {
            text
        };
        out.push_str(slice);
    }

    fn flush_text(out: &mut String, events: &mut Vec<DemuxEvent>) {
        if !out.is_empty() {
            events.push(DemuxEvent::Text(std::mem::take(out)));
        }
    }

    fn drain(&mut self, eof: bool) -> Vec<DemuxEvent> {
        let mut events = Vec::new();
        let mut out = String::new();
        loop {
            if self.buf.is_empty() {
                break;
            }

            if self.in_xml_think {
                let Some(lt_idx) = self.buf.find('<') else {
                    self.buf.clear();
                    break;
                };
                if lt_idx > 0 {
                    self.buf.drain(..lt_idx);
                }
                if let Some(gt_idx) = self.buf.find('>') {
                    if let Some(rel_lt) = self.buf[1..gt_idx].find('<') {
                        self.buf.drain(..=rel_lt);
                        continue;
                    }
                    let tag = self.buf[1..gt_idx].trim().to_ascii_lowercase();
                    self.buf.drain(..=gt_idx);
                    if tag == "/think" || tag == "/thinking" {
                        self.in_xml_think = false;
                        self.trim_leading_ws = true;
                    }
                    continue;
                }
                if !eof && self.buf.len() <= 16 && Self::could_be_xml_close_prefix(&self.buf) {
                    break;
                }
                self.buf.drain(..1);
                continue;
            }

            if self.trim_leading_ws {
                let ws_len = self.buf.len() - self.buf.trim_start().len();
                if ws_len > 0 {
                    self.buf.drain(..ws_len);
                }
                if self.buf.is_empty() {
                    break;
                }
            }

            let next_trigger = self
                .buf
                .char_indices()
                .find(|(_, ch)| matches!(ch, '[' | '【' | '<'));

            let Some((idx, ch)) = next_trigger else {
                let chunk = std::mem::take(&mut self.buf);
                self.emit_text(&mut out, &chunk);
                break;
            };

            if idx > 0 {
                let prefix: String = self.buf.drain(..idx).collect();
                self.emit_text(&mut out, &prefix);
            }

            if ch == '<' {
                if let Some(gt_idx) = self.buf.find('>') {
                    let tag = self.buf[1..gt_idx].trim().to_ascii_lowercase();
                    if tag == "think" || tag == "thinking" {
                        self.buf.drain(..=gt_idx);
                        self.in_xml_think = true;
                        continue;
                    }
                    if tag == "/think" || tag == "/thinking" {
                        self.buf.drain(..=gt_idx);
                        continue;
                    }
                    let lt: String = self.buf.drain(..1).collect();
                    self.emit_text(&mut out, &lt);
                    continue;
                }
                if !eof && self.buf.len() <= 16 && Self::could_be_xml_open_prefix(&self.buf) {
                    break;
                }
                let lt: String = self.buf.drain(..1).collect();
                self.emit_text(&mut out, &lt);
                continue;
            }

            let close_ch = if ch == '[' { ']' } else { '】' };
            let open_len = ch.len_utf8();
            let after_open = &self.buf[open_len..];
            if let Some(rel_end) = after_open.find(close_ch) {
                let tag = after_open[..rel_end].trim().to_ascii_lowercase();
                if ALLOWED_EMOTIONS.contains(&tag.as_str()) {
                    let total_len = open_len + rel_end + close_ch.len_utf8();
                    self.buf.drain(..total_len);
                    Self::flush_text(&mut out, &mut events);
                    self.set_emotion(&tag);
                    events.push(DemuxEvent::Emotion(tag));
                    self.trim_leading_ws = true;
                    continue;
                }
                if ALLOWED_VOCAL_CUES.contains(&tag.as_str()) {
                    let total_len = open_len + rel_end + close_ch.len_utf8();
                    self.buf.drain(..total_len);
                    Self::flush_text(&mut out, &mut events);
                    events.push(DemuxEvent::VocalCue(tag));
                    self.trim_leading_ws = true;
                    continue;
                }
                let open: String = self.buf.drain(..open_len).collect();
                self.emit_text(&mut out, &open);
                continue;
            }

            if !eof
                && self.buf.chars().count() <= Self::MAX_TAG_BUF_CHARS
                && Self::could_be_tag_prefix(after_open)
            {
                break;
            }
            let open: String = self.buf.drain(..open_len).collect();
            self.emit_text(&mut out, &open);
        }

        Self::flush_text(&mut out, &mut events);
        events
    }
}

#[derive(Deserialize)]
struct PromptBody {
    text: String,
}

async fn post_voice_prompt(
    State(state): State<Arc<AppState>>,
    Json(body): Json<PromptBody>,
) -> impl IntoResponse {
    let text = body.text.trim().to_string();
    if text.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "prompt text cannot be empty" })),
        );
    }

    state.push_turn("user", text.clone(), "voice").await;

    {
        let mut hub = state.hub.write().await;
        hub.followup_until_unix = None;
        if hub.assistant_state == AssistantState::Idle {
            if let Ok(s) = hub.assistant_state.transition(&StateEvent::WakeDetected) {
                hub.assistant_state = s;
            }
        }
        if hub.assistant_state == AssistantState::Listening {
            if let Ok(s) = hub.assistant_state.transition(&StateEvent::SpeechEnded) {
                hub.assistant_state = s;
            }
        }
    }
    state.play_chime(ChimeKind::Wake);
    state.duck_media().await;
    state.broadcast_snapshot().await;

    let turn_id = {
        let hub = state.hub.read().await;
        hub.next_turn_id
    };

    // Run the harness turn in a detached task so HTTP client disconnects or timeouts
    // cannot cancel cleanup and leave `assistant_state` stuck in `processing` or media ducked.
    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    let task_state = state.clone();
    tokio::spawn(async move {
        let turn_future = async {
            match task_state.harness.send_turn(&text).await {
                Ok(mut rx) => {
                    let mut segment_reply = String::new();
                    let mut err_msg = None;
                    let mut demuxer = StreamingTagDemuxer::default();
                    let ack_delay_ms = task_state.tts_cfg.ack_delay_ms.filter(|&ms| ms > 0);
                    let mut ack_played = false;
                    let ack_sleep = async {
                        match ack_delay_ms {
                            Some(ms) => tokio::time::sleep(Duration::from_millis(ms)).await,
                            None => std::future::pending::<()>().await,
                        }
                    };
                    tokio::pin!(ack_sleep);
                    loop {
                        let ev = tokio::select! {
                            ev = rx.recv() => match ev {
                                Some(ev) => ev,
                                None => break,
                            },
                            _ = &mut ack_sleep, if !ack_played && ack_delay_ms.is_some() => {
                                ack_played = true;
                                task_state.play_chime(ChimeKind::Wake);
                                continue;
                            }
                        };
                        match ev {
                            HarnessEvent::Delta(chunk) => {
                                for dev in demuxer.push(&chunk) {
                                    if let DemuxEvent::Text(clean_delta) = dev {
                                        segment_reply.push_str(&clean_delta);
                                    }
                                }
                            }
                            HarnessEvent::SegmentBoundary => {
                                demuxer.reset_segment();
                                segment_reply.clear();
                            }
                            HarnessEvent::ToolCall { name, args } => {
                                demuxer.reset_segment();
                                segment_reply.clear();
                                tracing::info!(tool = %name, args = %args, "harness tool call");
                            }
                            HarnessEvent::ApprovalRequest(req) => {
                                tracing::debug!(
                                    request_id = %req.request_id,
                                    command = %req.command,
                                    "ignoring approval request on voice prompt turn"
                                );
                            }
                            HarnessEvent::ApprovalCancelled { request_id } => {
                                tracing::debug!(
                                    request_id = %request_id,
                                    "ignoring approval cancelled on voice prompt turn"
                                );
                            }
                            HarnessEvent::Done => {
                                for dev in demuxer.finish() {
                                    if let DemuxEvent::Text(pending) = dev {
                                        segment_reply.push_str(&pending);
                                    }
                                }
                                if !segment_reply.is_empty() {
                                    let _ = task_state.ws_tx.send(WsMessage::HarnessDelta {
                                        turn_id,
                                        delta: segment_reply.clone(),
                                    });
                                }
                                break;
                            }
                            HarnessEvent::Error(msg) => {
                                err_msg = Some(msg);
                                break;
                            }
                        }
                    }
                    if let Some(msg) = err_msg {
                        Err(msg)
                    } else {
                        Ok((demuxer.emotion().map(ToOwned::to_owned), segment_reply))
                    }
                }
                Err(err) => Err(err.to_string()),
            }
        };

        let result = match tokio::time::timeout(Duration::from_secs(90), turn_future).await {
            Ok(res) => res,
            Err(_) => Err("harness turn timed out after 90s".into()),
        };

        task_state.unduck_media().await;

        let resp = match result {
            Ok((stream_emotion, reply)) => {
                let (fallback_emotion, clean_reply) = extract_emotion_tag(&reply);
                let emotion = stream_emotion.or(fallback_emotion);
                {
                    let mut hub = task_state.hub.write().await;
                    hub.assistant_state = AssistantState::Idle;
                    hub.followup_until_unix = Some(unix_now() + 8);
                    hub.avatar_emotion = emotion.unwrap_or_else(|| "neutral".into());
                }
                let saved_id = if clean_reply.trim().is_empty() {
                    0
                } else {
                    task_state
                        .push_turn("assistant", clean_reply.clone(), "harness")
                        .await
                };
                let _ = task_state.ws_tx.send(WsMessage::HarnessDone {
                    turn_id: saved_id,
                    reply: clean_reply.clone(),
                });
                task_state.play_chime(ChimeKind::Done);
                task_state.speak_text(clean_reply.clone()).await;
                let snap = task_state.snapshot().await;
                let _ = task_state.ws_tx.send(WsMessage::Snapshot {
                    snapshot: snap.clone(),
                });
                (
                    StatusCode::OK,
                    Json(json!({
                        "handled_locally": false,
                        "reply": clean_reply,
                        "snapshot": snap,
                    })),
                )
            }
            Err(err) => {
                {
                    let mut hub = task_state.hub.write().await;
                    hub.assistant_state = AssistantState::Idle;
                }
                let msg = format!("Harness error: {err}");
                task_state
                    .push_turn("assistant", msg.clone(), "harness")
                    .await;
                let snap = task_state.snapshot().await;
                let _ = task_state.ws_tx.send(WsMessage::Snapshot {
                    snapshot: snap.clone(),
                });
                (
                    StatusCode::BAD_GATEWAY,
                    Json(json!({
                        "handled_locally": false,
                        "error": err,
                        "reply": msg,
                        "snapshot": snap,
                    })),
                )
            }
        };
        let _ = done_tx.send(resp);
    });

    match done_rx.await {
        Ok(resp) => resp,
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "handled_locally": false,
                "error": "harness task terminated unexpectedly",
            })),
        ),
    }
}

#[derive(Deserialize)]
struct VoiceVadBody {
    sensitivity_pct: u8,
}

async fn get_voice_vad(State(state): State<Arc<AppState>>) -> Json<Value> {
    let (sensitivity_pct, params) = state.get_vad_config().await;
    Json(json!({
        "sensitivity_pct": sensitivity_pct,
        "params": params,
    }))
}

async fn post_voice_vad(
    State(state): State<Arc<AppState>>,
    Json(req): Json<VoiceVadBody>,
) -> Json<Value> {
    let (sensitivity_pct, params) = state.set_vad_sensitivity(req.sensitivity_pct).await;
    Json(json!({
        "ok": true,
        "sensitivity_pct": sensitivity_pct,
        "params": params,
    }))
}

async fn get_voice_floor(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.floor_snapshot().await)
}

async fn get_voice_hs_status(
    State(state): State<Arc<AppState>>,
) -> Json<crate::hs_services::HsStatusResponse> {
    Json(state.hs_services.status().await)
}

async fn get_voice_feedback_settings(
    State(state): State<Arc<AppState>>,
) -> Json<crate::voice_feedback::VoiceFeedbackSettingsResponse> {
    Json(state.voice_feedback.settings_response().await)
}

async fn post_voice_feedback_settings(
    State(state): State<Arc<AppState>>,
    Json(patch): Json<crate::voice_feedback::VoiceFeedbackPatch>,
) -> Json<crate::voice_feedback::VoiceFeedbackSettingsResponse> {
    Json(state.voice_feedback.apply_patch(patch).await)
}

#[allow(clippy::too_many_arguments)]
async fn emit_voice_feedback(
    state: &Arc<AppState>,
    sse_tx: Option<&mpsc::Sender<Result<Event, Infallible>>>,
    gen: u64,
    turn_id: u64,
    stage: &str,
    elapsed_ms: u64,
    attempt: u32,
    text: Option<String>,
    cue: Option<String>,
    next_delay_ms: Option<u64>,
) -> bool {
    let ev = crate::voice_feedback::VoiceFeedbackEvent {
        turn_id,
        stage: stage.to_string(),
        elapsed_ms,
        attempt,
        text: text.clone(),
        cue: cue.clone(),
        next_delay_ms,
        ts: unix_now_f64(),
    };
    if !state.voice_feedback.record_event_if_current(gen, ev).await {
        return false;
    }
    let _ = state.ws_tx.send(WsMessage::VoiceFeedback {
        turn_id,
        stage: stage.to_string(),
        elapsed_ms,
        attempt,
        text: text.clone(),
        cue: cue.clone(),
        next_delay_ms,
    });
    if let Some(tx) = sse_tx {
        let mut payload = json!({
            "turn_id": turn_id,
            "stage": stage,
            "elapsed_ms": elapsed_ms,
            "attempt": attempt,
        });
        if let Some(ref t) = text {
            payload["text"] = json!(t);
        }
        if let Some(ref c) = cue {
            payload["cue"] = json!(c);
        }
        if let Some(d) = next_delay_ms {
            payload["next_delay_ms"] = json!(d);
        }
        let _ = tx.try_send(Ok(sse_json("feedback", payload)));
    }
    true
}

async fn post_voice_control(
    State(state): State<Arc<AppState>>,
    Json(frame): Json<ControlFrame>,
) -> Json<crate::state::ControlFrameResult> {
    let reasoner_payload = match &frame {
        ControlFrame::ReasonerUpdate {
            job_id,
            topic_epoch,
            summary,
            facts,
            ..
        } => Some((job_id.clone(), *topic_epoch, summary.clone(), facts.clone())),
        _ => None,
    };

    let result = state.apply_control_frame(frame).await;

    if let (Some((job_id, topic_epoch, summary, facts)), Some(decision)) =
        (reasoner_payload, result.decision)
    {
        if decision != deck_core::ArbiterDecision::Discarded {
            state.hs_services.spawn_reasoner_triage(
                job_id,
                topic_epoch,
                decision,
                result.decision_floor_state,
                summary,
                facts,
            );
        }
    }

    Json(result)
}

async fn get_voice_settings(State(state): State<Arc<AppState>>) -> Json<Value> {
    let (settings, params) = state.get_audio_settings().await;
    Json(json!({
        "settings": settings,
        "params": params,
    }))
}

async fn post_voice_settings(
    State(state): State<Arc<AppState>>,
    Json(patch): Json<AudioSettingsPatch>,
) -> Json<Value> {
    let (settings, params) = state.update_audio_settings(patch).await;
    Json(json!({
        "ok": true,
        "settings": settings,
        "params": params,
    }))
}

#[derive(Debug, Default, Deserialize)]
struct WakeBody {
    action: Option<String>,
    keyword: Option<String>,
    source: Option<String>,
}

async fn post_voice_wake(
    State(state): State<Arc<AppState>>,
    body: Option<Json<WakeBody>>,
) -> impl IntoResponse {
    let body = body.map(|b| b.0).unwrap_or_default();
    let action = body.action.as_deref().unwrap_or("toggle");
    let (next_state, changed) = {
        let mut hub = state.hub.write().await;
        let prev = hub.assistant_state;
        let next = match action {
            "listen" | "wake" => {
                if prev == AssistantState::Listening {
                    AssistantState::Listening
                } else {
                    prev.transition(&StateEvent::WakeDetected)
                        .unwrap_or(AssistantState::Listening)
                }
            }
            "idle" | "cancel" => AssistantState::Idle,
            _ => {
                if prev == AssistantState::Listening {
                    AssistantState::Idle
                } else {
                    prev.transition(&StateEvent::WakeDetected)
                        .unwrap_or(AssistantState::Listening)
                }
            }
        };
        hub.assistant_state = next;
        (next, next != prev)
    };

    if next_state == AssistantState::Listening {
        state.stop_speaking().await;
    }

    if changed {
        if let Some(kw) = body.keyword.as_deref() {
            tracing::info!(keyword = %kw, source = body.source.as_deref().unwrap_or("external"), "external wake trigger");
        }
        if next_state == AssistantState::Listening {
            state.play_chime(ChimeKind::Wake);
            state.duck_media().await;
        } else {
            state.unduck_media().await;
        }
    }

    let snap = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snap.clone(),
    });
    (
        StatusCode::OK,
        Json(json!({
            "assistant_state": next_state,
            "changed": changed,
            "snapshot": snap,
        })),
    )
}

#[derive(Debug, Default, Deserialize)]
struct VoiceEventBody {
    event: String,
    #[serde(default)]
    keyword: Option<String>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    emotion: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    followup_secs: Option<u64>,
    #[serde(default)]
    brightness_pct: Option<u8>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    interrupted_text: Option<String>,
    #[serde(default)]
    no_reply: Option<bool>,
    #[serde(default)]
    floor_state: Option<String>,
}

async fn post_voice_event(
    State(state): State<Arc<AppState>>,
    Json(body): Json<VoiceEventBody>,
) -> impl IntoResponse {
    let event = body.event.trim().to_ascii_lowercase();
    if event.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "event cannot be empty" })),
        );
    }

    let mapped_state = match event.as_str() {
        "wake" | "speech_start" | "barge_in" => Some(AssistantState::Listening),
        "speech_end" => Some(AssistantState::Processing),
        "speak_start" => Some(AssistantState::Speaking),
        "speak_end" | "idle" | "cancel" | "finish" => Some(AssistantState::Idle),
        "error" => Some(AssistantState::Error),
        _ => None,
    };

    let was_ducked = {
        let mut hub = state.hub.write().await;
        if let Some(st) = mapped_state {
            hub.assistant_state = st;
        }
        if let Some(ref raw_emotion) = body.emotion {
            let em = raw_emotion.trim().to_ascii_lowercase();
            if ALLOWED_EMOTIONS.contains(&em.as_str()) {
                hub.avatar_emotion = em;
            }
        }
        if let Some(secs) = body.followup_secs {
            hub.followup_until_unix = (secs > 0).then(|| unix_now() + secs);
        }
        hub.media_ducked
    };

    match event.as_str() {
        "wake" | "speech_start" | "barge_in" => {
            state.stop_speaking().await;
            state.screen_power.wake().await;
            if !was_ducked {
                state.duck_media().await;
            }
        }
        "finish" | "idle" | "cancel" | "error" => {
            state.screen_power.end_turn().await;
            if was_ducked {
                state.unduck_media().await;
            }
        }
        _ => {}
    }

    state
        .sync_floor_from_voice_event(
            &event,
            body.no_reply.unwrap_or(false),
            body.interrupted_text.as_deref(),
        )
        .await;

    let next_state = state.hub.read().await.assistant_state;

    tracing::info!(
        event = %event,
        source = body.source.as_deref().unwrap_or("external"),
        keyword = body.keyword.as_deref().unwrap_or(""),
        reason = body.reason.as_deref().unwrap_or(""),
        floor_state_hint = body.floor_state.as_deref().unwrap_or(""),
        assistant_state = ?next_state,
        "voice event"
    );

    if event == "done" && state.hs_services.config().decide_url.is_some() {
        if let Some(assistant_text) = body
            .text
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
        {
            let user_text = {
                let hub = state.hub.read().await;
                hub.conversation
                    .iter()
                    .rev()
                    .find(|t| t.role == "user")
                    .map(|t| t.text.clone())
            };
            state
                .hs_services
                .spawn_retain_hygiene(user_text, assistant_text);
        }
    }

    match event.as_str() {
        "wake" | "listening" => {
            let fb_gen = state.voice_feedback.begin_generation();
            let cue = state
                .voice_feedback
                .config()
                .await
                .cue_sound_enabled
                .then(|| "listening".to_string());
            emit_voice_feedback(&state, None, fb_gen, 0, "listening", 0, 0, None, cue, None).await;
        }
        "done" | "error" | "cancel" | "barge_in" => {
            let fb_gen = state.voice_feedback.begin_generation();
            emit_voice_feedback(&state, None, fb_gen, 0, "cleared", 0, 0, None, None, None).await;
        }
        _ => {}
    }

    let _ = state.ws_tx.send(WsMessage::VoiceEvent {
        event,
        ts: unix_now_f64(),
        text: body.text,
        source: body.source,
        brightness_pct: body.brightness_pct,
    });
    state.broadcast_snapshot().await;

    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "assistant_state": next_state,
        })),
    )
}

#[derive(Default)]
struct StreamingClauseSplitter {
    buf: String,
    next_index: usize,
}

impl StreamingClauseSplitter {
    fn push(&mut self, chunk: &str) -> Vec<(usize, String)> {
        let mut ready = Vec::new();
        for ch in chunk.chars() {
            match ch {
                '\n' => self.flush_buf(&mut ready),
                '.' if self.buf.chars().last().is_some_and(|c| c.is_ascii_digit()) => {
                    self.buf.push(ch);
                }
                '。' | '！' | '？' | '；' | '.' | '!' | '?' | ';' => {
                    self.buf.push(ch);
                    self.flush_buf(&mut ready);
                }
                ',' | '，' => {
                    self.buf.push(ch);
                    if self.buf.chars().count() >= 12 {
                        self.flush_buf(&mut ready);
                    }
                }
                _ => self.buf.push(ch),
            }
        }
        ready
    }

    fn finish(&mut self) -> Vec<(usize, String)> {
        let mut ready = Vec::new();
        self.flush_buf(&mut ready);
        ready
    }

    fn flush_buf(&mut self, ready: &mut Vec<(usize, String)>) {
        let trimmed = self.buf.trim();
        if !trimmed.is_empty() {
            let idx = self.next_index;
            self.next_index += 1;
            ready.push((idx, trimmed.to_string()));
        }
        self.buf.clear();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct VoiceClause {
    index: usize,
    text: String,
    emotion: String,
    nonverbals: Vec<String>,
}

struct MoodClauseChunker {
    current_emotion: String,
    pending_nonverbals: Vec<String>,
    splitter: StreamingClauseSplitter,
}

impl Default for MoodClauseChunker {
    fn default() -> Self {
        Self {
            current_emotion: "neutral".to_string(),
            pending_nonverbals: Vec::new(),
            splitter: StreamingClauseSplitter::default(),
        }
    }
}

impl MoodClauseChunker {
    fn wrap_clauses(&mut self, raw: Vec<(usize, String)>) -> Vec<VoiceClause> {
        raw.into_iter()
            .map(|(index, text)| VoiceClause {
                index,
                text,
                emotion: self.current_emotion.clone(),
                nonverbals: std::mem::take(&mut self.pending_nonverbals),
            })
            .collect()
    }

    fn push(&mut self, event: DemuxEvent) -> Vec<VoiceClause> {
        match event {
            DemuxEvent::Text(text) => {
                let raw = self.splitter.push(&text);
                self.wrap_clauses(raw)
            }
            DemuxEvent::Emotion(em) => {
                let raw = self.splitter.finish();
                let flushed = raw
                    .into_iter()
                    .map(|(index, text)| VoiceClause {
                        index,
                        text,
                        emotion: self.current_emotion.clone(),
                        nonverbals: Vec::new(),
                    })
                    .collect();
                self.current_emotion = em;
                flushed
            }
            DemuxEvent::VocalCue(cue) => {
                self.pending_nonverbals.push(cue);
                Vec::new()
            }
        }
    }

    fn finish(&mut self) -> Vec<VoiceClause> {
        let raw = self.splitter.finish();
        self.wrap_clauses(raw)
    }
}

fn render_clause_for_tts(text: &str, _emotion: &str, _nonverbals: &[String]) -> String {
    text.to_string()
}

struct CancelOnDrop(tokio::sync::watch::Sender<bool>);

impl CancelOnDrop {
    fn cancel(&self) {
        self.0.send_replace(true);
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.send_replace(true);
    }
}

struct VoiceTurnGuard {
    state: Arc<AppState>,
    ducked_by_turn: bool,
    completed: bool,
    abort_handle: Option<tokio::task::AbortHandle>,
    feedback_cancel: Option<CancelOnDrop>,
}

impl Drop for VoiceTurnGuard {
    fn drop(&mut self) {
        if let Some(cancel) = self.feedback_cancel.take() {
            cancel.cancel();
        }
        if self.completed {
            return;
        }
        if let Some(handle) = self.abort_handle.take() {
            handle.abort();
        }
        let state = Arc::clone(&self.state);
        let ducked_by_turn = self.ducked_by_turn;
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn(async move {
                let changed = {
                    let mut hub = state.hub.write().await;
                    if hub.assistant_state == AssistantState::Processing {
                        hub.assistant_state = AssistantState::Idle;
                        true
                    } else {
                        false
                    }
                };
                state.screen_power.end_turn().await;
                if ducked_by_turn {
                    state.unduck_media().await;
                }
                if changed || ducked_by_turn {
                    state.broadcast_snapshot().await;
                }
            });
        }
    }
}

struct GuardedSseStream {
    rx: mpsc::Receiver<Result<Event, Infallible>>,
    _guard: Option<VoiceTurnGuard>,
}

impl Stream for GuardedSseStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.rx).poll_recv(cx)
    }
}

fn sse_json(event: &str, payload: Value) -> Event {
    Event::default()
        .event(event)
        .data(payload.to_string())
}

#[derive(Debug, Deserialize)]
struct VoiceTurnBody {
    text: String,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    speak_via_daemon: bool,
}

async fn post_voice_turn(
    State(state): State<Arc<AppState>>,
    Json(body): Json<VoiceTurnBody>,
) -> Response {
    let text = body.text.trim().to_string();
    if text.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "turn text cannot be empty" })),
        )
            .into_response();
    }
    let source = body
        .source
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("voice")
        .to_string();
    let speak_via_daemon = body.speak_via_daemon;

    state.push_turn("user", text.clone(), &source).await;

    let (turn_id, already_ducked) = {
        let mut hub = state.hub.write().await;
        hub.followup_until_unix = None;
        hub.assistant_state = AssistantState::Processing;
        (hub.next_turn_id, hub.media_ducked)
    };
    state.screen_power.wake().await;
    let ducked_by_turn = !already_ducked;
    if ducked_by_turn {
        state.duck_media().await;
    }
    state.broadcast_snapshot().await;

    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    let task_state = Arc::clone(&state);
    let done_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let task_done_flag = Arc::clone(&done_flag);
    let (feedback_cancel_tx, mut feedback_cancel_rx) = tokio::sync::watch::channel(false);
    let guard_feedback_cancel = CancelOnDrop(feedback_cancel_tx.clone());
    let task_feedback_cancel = CancelOnDrop(feedback_cancel_tx);
    let turn_started = std::time::Instant::now();
    let fb_gen = state.voice_feedback.begin_generation();
    let fb_cfg = state.voice_feedback.config().await;

    if fb_cfg.enabled {
        let initial_cue = fb_cfg.cue_sound_enabled.then(|| "thinking".to_string());
        let initial_next_delay_ms = (fb_cfg.max_reminders > 0)
            .then(|| fb_cfg.delay_for_attempt(0).as_millis() as u64);
        emit_voice_feedback(
            &state,
            Some(&tx),
            fb_gen,
            turn_id,
            "thinking",
            0,
            0,
            None,
            initial_cue,
            initial_next_delay_ms,
        )
        .await;

        let fb_state = Arc::clone(&state);
        let fb_tx = tx.clone();
        let fb_user_text = text.clone();
        tokio::spawn(async move {
            for idx in 0..fb_cfg.max_reminders {
                let wait = fb_cfg.delay_for_attempt(idx);
                tokio::select! {
                    changed = feedback_cancel_rx.changed() => {
                        if changed.is_err() || *feedback_cancel_rx.borrow() {
                            break;
                        }
                    }
                    _ = tokio::time::sleep(wait) => {
                        if *feedback_cancel_rx.borrow() {
                            break;
                        }
                        let attempt = idx + 1;
                        let elapsed_ms = turn_started.elapsed().as_millis() as u64;
                        let phrase = tokio::select! {
                            biased;
                            _ = async {
                                loop {
                                    if feedback_cancel_rx.changed().await.is_err()
                                        || *feedback_cancel_rx.borrow()
                                    {
                                        break;
                                    }
                                }
                            } => break,
                            phrase = fb_state
                                .voice_feedback
                                .generate_phrase(&fb_user_text, "waiting", attempt, elapsed_ms) => phrase,
                        };
                        if *feedback_cancel_rx.borrow() {
                            break;
                        }
                        let next_delay_ms = (attempt < fb_cfg.max_reminders)
                            .then(|| fb_cfg.delay_for_attempt(attempt).as_millis() as u64);
                        let cue = fb_cfg.cue_sound_enabled.then(|| "waiting".to_string());
                        if !emit_voice_feedback(
                            &fb_state,
                            Some(&fb_tx),
                            fb_gen,
                            turn_id,
                            "waiting",
                            elapsed_ms,
                            attempt,
                            Some(phrase),
                            cue,
                            next_delay_ms,
                        )
                        .await
                        {
                            return;
                        }
                    }
                }
            }
            if !*feedback_cancel_rx.borrow() {
                loop {
                    if feedback_cancel_rx.changed().await.is_err() || *feedback_cancel_rx.borrow() {
                        break;
                    }
                }
            }
            let elapsed_ms = turn_started.elapsed().as_millis() as u64;
            emit_voice_feedback(
                &fb_state,
                None,
                fb_gen,
                turn_id,
                "cleared",
                elapsed_ms,
                0,
                None,
                None,
                None,
            )
            .await;
        });
    }

    let handle = tokio::spawn(async move {
        let feedback_cancel = task_feedback_cancel;
        let mut feedback_cancelled = false;
        let mut cancel_feedback = || {
            if !feedback_cancelled {
                feedback_cancelled = true;
                feedback_cancel.cancel();
            }
        };

        let turn_future = async {
            let mut rx_ev = task_state
                .harness
                .send_turn(&text)
                .await
                .map_err(|e| e.to_string())?;

            let mut segment_reply = String::new();
            let mut segment_events: Vec<DemuxEvent> = Vec::new();
            let mut err_msg = None;
            let mut demuxer = StreamingTagDemuxer::default();
            let mut emotion_sent = false;

            while let Some(ev) = rx_ev.recv().await {
                match ev {
                    HarnessEvent::Delta(chunk) => {
                        let events = demuxer.push(&chunk);
                        if let Some(em) = demuxer.take_emotion_update() {
                            emotion_sent = true;
                            {
                                let mut hub = task_state.hub.write().await;
                                hub.avatar_emotion = em.clone();
                            }
                            if tx
                                .send(Ok(sse_json("emotion", json!({ "emotion": em }))))
                                .await
                                .is_err()
                            {
                                cancel_feedback();
                                return Err("client disconnected".into());
                            }
                        }
                        for dev in events {
                            if let DemuxEvent::Text(ref clean_delta) = dev {
                                segment_reply.push_str(clean_delta);
                            }
                            segment_events.push(dev);
                        }
                    }
                    HarnessEvent::SegmentBoundary => {
                        demuxer.reset_segment();
                        segment_reply.clear();
                        segment_events.clear();
                    }
                    HarnessEvent::ToolCall { name, args } => {
                        demuxer.reset_segment();
                        segment_reply.clear();
                        segment_events.clear();
                        tracing::info!(tool = %name, args = %args, "voice turn tool call");
                        let _ = tx
                            .send(Ok(sse_json(
                                "tool",
                                json!({ "name": name, "args": args }),
                            )))
                            .await;
                    }
                    HarnessEvent::ApprovalRequest(req) => {
                        let approval = PendingApproval::from_request(req, unix_now_f64());
                        task_state.upsert_pending_approval(approval.clone()).await;

                        let ack_state = Arc::clone(&task_state);
                        let ack_sid = approval.session_id.clone();
                        let ack_rid = approval.request_id.clone();
                        tokio::spawn(async move {
                            if let Err(err) = ack_state.harness.ack_approval(&ack_sid, &ack_rid).await
                            {
                                tracing::debug!(
                                    request_id = %ack_rid,
                                    error = %err,
                                    "approval.received ack failed"
                                );
                            }
                        });

                        let _ = task_state.ws_tx.send(WsMessage::ApprovalRequest {
                            approval: approval.clone(),
                        });
                        let _ = tx.try_send(Ok(sse_json("approval", json!(approval))));
                    }
                    HarnessEvent::ApprovalCancelled { request_id } => {
                        task_state.remove_pending_approval(&request_id).await;
                        let _ = task_state.ws_tx.send(WsMessage::ApprovalResolved {
                            request_id: request_id.clone(),
                            choice: None,
                            resolved: 0,
                        });
                        let _ = tx.try_send(Ok(sse_json(
                            "approval_cancelled",
                            json!({ "request_id": request_id }),
                        )));
                    }
                    HarnessEvent::Done => {
                        for dev in demuxer.finish() {
                            if let DemuxEvent::Text(ref pending) = dev {
                                segment_reply.push_str(pending);
                            }
                            segment_events.push(dev);
                        }
                        cancel_feedback();
                        if !segment_reply.is_empty() {
                            let _ = task_state.ws_tx.send(WsMessage::HarnessDelta {
                                turn_id,
                                delta: segment_reply.clone(),
                            });
                            let _ = tx
                                .send(Ok(sse_json("delta", json!({ "delta": segment_reply }))))
                                .await;
                            let mut chunker = MoodClauseChunker::default();
                            let mut clauses = Vec::new();
                            for dev in segment_events.drain(..) {
                                clauses.extend(chunker.push(dev));
                            }
                            clauses.extend(chunker.finish());
                            for vc in clauses {
                                let tts_text =
                                    render_clause_for_tts(&vc.text, &vc.emotion, &vc.nonverbals);
                                let mut payload = json!({
                                    "clause": tts_text,
                                    "index": vc.index,
                                    "emotion": vc.emotion,
                                });
                                if !vc.nonverbals.is_empty() {
                                    payload["nonverbals"] = json!(vc.nonverbals);
                                }
                                let _ = tx.send(Ok(sse_json("clause", payload))).await;
                            }
                        }
                        break;
                    }
                    HarnessEvent::Error(msg) => {
                        cancel_feedback();
                        err_msg = Some(msg);
                        break;
                    }
                }
            }

            if let Some(msg) = err_msg {
                Err(msg)
            } else {
                Ok((demuxer.emotion().map(ToOwned::to_owned), emotion_sent, segment_reply))
            }
        };

        let result = match tokio::time::timeout(Duration::from_secs(90), turn_future).await {
            Ok(res) => res,
            Err(_) => {
                cancel_feedback();
                Err("harness turn timed out after 90s".into())
            }
        };
        cancel_feedback();

        if ducked_by_turn {
            task_state.unduck_media().await;
        }

        match result {
            Ok((stream_emotion, emotion_sent, reply)) => {
                let (fallback_emotion, clean_reply) = extract_emotion_tag(&reply);
                let final_emotion = stream_emotion
                    .or(fallback_emotion)
                    .unwrap_or_else(|| "neutral".into());
                if !emotion_sent {
                    let _ = tx
                        .send(Ok(sse_json("emotion", json!({ "emotion": final_emotion }))))
                        .await;
                }
                {
                    let mut hub = task_state.hub.write().await;
                    hub.assistant_state = AssistantState::Idle;
                    hub.followup_until_unix = Some(unix_now() + 8);
                    hub.avatar_emotion = final_emotion.clone();
                }
                let saved_id = if clean_reply.trim().is_empty() {
                    0
                } else {
                    task_state
                        .hs_services
                        .spawn_retain_hygiene(Some(text.clone()), clean_reply.clone());
                    task_state
                        .push_turn("assistant", clean_reply.clone(), "harness")
                        .await
                };
                let _ = task_state.ws_tx.send(WsMessage::HarnessDone {
                    turn_id: saved_id,
                    reply: clean_reply.clone(),
                });
                if speak_via_daemon {
                    task_state.play_chime(ChimeKind::Done);
                    task_state.speak_text(clean_reply.clone()).await;
                }
                task_state.broadcast_snapshot().await;
                task_done_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                let _ = tx
                    .send(Ok(sse_json(
                        "done",
                        json!({
                            "turn_id": saved_id,
                            "handled_locally": false,
                            "emotion": final_emotion,
                            "reply": clean_reply,
                        }),
                    )))
                    .await;
            }
            Err(err) => {
                {
                    let mut hub = task_state.hub.write().await;
                    if hub.assistant_state == AssistantState::Processing {
                        hub.assistant_state = AssistantState::Idle;
                    }
                }
                task_state.screen_power.end_turn().await;
                task_state.broadcast_snapshot().await;
                task_done_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                let _ = tx
                    .send(Ok(sse_json("error", json!({ "error": err }))))
                    .await;
            }
        }
    });

    let guard = VoiceTurnGuard {
        state,
        ducked_by_turn,
        completed: false,
        abort_handle: Some(handle.abort_handle()),
        feedback_cancel: Some(guard_feedback_cancel),
    };

    struct CompletionAwareStream {
        inner: GuardedSseStream,
        done_flag: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Stream for CompletionAwareStream {
        type Item = Result<Event, Infallible>;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            let poll = Pin::new(&mut self.inner.rx).poll_recv(cx);
            if matches!(poll, Poll::Ready(None))
                && self.done_flag.load(std::sync::atomic::Ordering::SeqCst)
            {
                if let Some(ref mut g) = self.inner._guard {
                    g.completed = true;
                }
            }
            poll
        }
    }

    Sse::new(CompletionAwareStream {
        inner: GuardedSseStream {
            rx,
            _guard: Some(guard),
        },
        done_flag,
    })
    .keep_alive(KeepAlive::default())
    .into_response()
}

#[derive(Deserialize)]
struct CreateTimerBody {
    #[serde(default)]
    label: String,
    duration_secs: u64,
}

async fn create_timer(
    State(state): State<Arc<AppState>>,
    Json(body): Json<CreateTimerBody>,
) -> impl IntoResponse {
    if body.duration_secs == 0 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "duration_secs must be > 0" })),
        );
    }
    let timer = state.create_timer(body.label, body.duration_secs).await;
    let snap = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snap.clone(),
    });
    (
        StatusCode::CREATED,
        Json(json!({ "timer": timer, "snapshot": snap })),
    )
}

async fn pause_timer(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    update_timer_status(state, id, TimerStatus::Paused).await
}

async fn resume_timer(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    update_timer_status(state, id, TimerStatus::Running).await
}

async fn dismiss_timer(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    update_timer_status(state, id, TimerStatus::Dismissed).await
}

async fn update_timer_status(
    state: Arc<AppState>,
    id: String,
    new_status: TimerStatus,
) -> (StatusCode, Json<Value>) {
    let updated = {
        let mut hub = state.hub.write().await;
        if let Some(t) = hub.timers.iter_mut().find(|t| t.id == id) {
            t.status = new_status;
            Some(t.clone())
        } else {
            None
        }
    };
    let Some(timer) = updated else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("timer {id} not found") })),
        );
    };
    let snap = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snap.clone(),
    });
    (
        StatusCode::OK,
        Json(json!({ "timer": timer, "snapshot": snap })),
    )
}

async fn delete_timer(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    let removed = {
        let mut hub = state.hub.write().await;
        let before = hub.timers.len();
        hub.timers.retain(|t| t.id != id);
        hub.timers.len() != before
    };
    if !removed {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("timer {id} not found") })),
        );
    }
    let snap = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snap.clone(),
    });
    (StatusCode::OK, Json(json!({ "deleted": id, "snapshot": snap })))
}

#[derive(Deserialize)]
struct BrightnessBody {
    percent: u8,
}

async fn set_brightness(
    State(state): State<Arc<AppState>>,
    Json(body): Json<BrightnessBody>,
) -> impl IntoResponse {
    let pct = body.percent.min(100);
    {
        let mut hub = state.hub.write().await;
        hub.device.brightness_pct = pct;
    }
    if state.hardware_enabled {
        hardware::set_brightness_pct(pct).await;
    }
    let snap = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snap.clone(),
    });
    (StatusCode::OK, Json(json!({ "snapshot": snap })))
}

#[derive(Deserialize)]
struct VolumeBody {
    percent: u8,
    muted: Option<bool>,
}

async fn set_volume(
    State(state): State<Arc<AppState>>,
    Json(body): Json<VolumeBody>,
) -> impl IntoResponse {
    let pct = body.percent.min(100);
    let muted = {
        let mut hub = state.hub.write().await;
        hub.device.volume_pct = pct;
        if let Some(m) = body.muted {
            hub.device.speaker_muted = m;
        }
        hub.device.speaker_muted
    };
    if state.hardware_enabled {
        hardware::set_volume(pct, muted).await;
    }
    let snap = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snap.clone(),
    });
    (StatusCode::OK, Json(json!({ "snapshot": snap })))
}

#[derive(Deserialize)]
struct MicMuteBody {
    muted: bool,
}

async fn set_mic_mute(
    State(state): State<Arc<AppState>>,
    Json(body): Json<MicMuteBody>,
) -> impl IntoResponse {
    {
        let mut hub = state.hub.write().await;
        hub.device.mic_muted = body.muted;
        if body.muted {
            hub.audio_level = 0.0;
            hub.followup_until_unix = None;
        }
    }
    let snap = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snap.clone(),
    });
    (StatusCode::OK, Json(json!({ "snapshot": snap })))
}

#[derive(Deserialize)]
struct DndBody {
    enabled: Option<bool>,
    night_mode: Option<bool>,
}

async fn set_dnd(
    State(state): State<Arc<AppState>>,
    Json(body): Json<DndBody>,
) -> impl IntoResponse {
    {
        let mut hub = state.hub.write().await;
        if let Some(dnd) = body.enabled {
            hub.device.dnd = dnd;
        }
        if let Some(nm) = body.night_mode {
            hub.device.night_mode = nm;
        }
    }
    let snap = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snap.clone(),
    });
    (StatusCode::OK, Json(json!({ "snapshot": snap })))
}

#[derive(Deserialize)]
struct SmartHomeActionBody {
    entity_id: String,
    service: String,
    #[serde(default)]
    data: Value,
}

async fn post_smarthome_action(
    State(state): State<Arc<AppState>>,
    Json(body): Json<SmartHomeActionBody>,
) -> impl IntoResponse {
    match smarthome::execute_action(&state, &body.entity_id, &body.service, body.data).await {
        Ok(msg) => {
            let snap = state.snapshot().await;
            let _ = state.ws_tx.send(WsMessage::Snapshot {
                snapshot: snap.clone(),
            });
            (
                StatusCode::OK,
                Json(json!({ "ok": true, "message": msg, "snapshot": snap })),
            )
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": err })),
        ),
    }
}

#[derive(Deserialize)]
struct SessionSwitchBody {
    target: String,
    #[serde(default)]
    dry_run: bool,
}

async fn post_session_switch(Json(body): Json<SessionSwitchBody>) -> impl IntoResponse {
    match SessionMode::from_str(&body.target) {
        Ok(target) => {
            let current = detect_current_session();
            let plan = plan_switch(current, target);
            let steps: Vec<String> = plan.steps.iter().map(|s| s.to_shell_string()).collect();
            match execute_switch_plan(&plan, body.dry_run) {
                Ok(()) => (
                    StatusCode::OK,
                    Json(json!({
                        "ok": true,
                        "target": target.as_str(),
                        "dry_run": body.dry_run,
                        "steps": steps,
                        "message": if body.dry_run {
                            format!("Dry-run plan for {target}")
                        } else {
                            format!("Switching to {target}")
                        }
                    })),
                ),
                Err(err) => (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "ok": false,
                        "error": err.to_string(),
                        "steps": steps,
                    })),
                ),
            }
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": err.to_string() })),
        ),
    }
}

#[derive(Deserialize)]
struct HaConfigBody {
    url: String,
    token: String,
}

async fn post_ha_config(
    State(state): State<Arc<AppState>>,
    Json(body): Json<HaConfigBody>,
) -> impl IntoResponse {
    {
        let mut hub = state.hub.write().await;
        hub.ha_url = if body.url.trim().is_empty() {
            None
        } else {
            Some(body.url.trim().to_string())
        };
        hub.ha_token = if body.token.trim().is_empty() {
            None
        } else {
            Some(body.token.trim().to_string())
        };
    }
    smarthome::sync_home_assistant_states(&state).await;
    let snap = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snap.clone(),
    });
    (StatusCode::OK, Json(json!({ "ok": true, "snapshot": snap })))
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
struct WakeSampleEntry {
    name: String,
    label: String,
    path: String,
    size_bytes: u64,
    modified_unix: u64,
}

#[derive(Debug, Clone, Serialize)]
struct WakeSamplesSummary {
    dir: String,
    total: usize,
    wake_count: usize,
    neg_count: usize,
    recent: Vec<WakeSampleEntry>,
}

fn wake_samples_dir() -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join("wake-samples")
}

fn sanitize_slug(input: &str) -> String {
    let mut out = String::new();
    let mut last_underscore = false;
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_underscore = false;
        } else if !out.is_empty() && !last_underscore {
            out.push('_');
            last_underscore = true;
        }
        if out.len() >= 24 {
            break;
        }
    }
    out.trim_matches('_').to_string()
}

fn format_distance_tag(distance_m: f32) -> String {
    if (distance_m - distance_m.round()).abs() < 0.01 {
        format!("{:.0}m", distance_m.round())
    } else {
        format!("{:.1}m", distance_m)
    }
}

fn generate_sample_filename(
    label: &str,
    distance_m: f32,
    phrase: Option<&str>,
    timestamp_ms: u128,
) -> String {
    let dist_tag = format_distance_tag(distance_m);
    let phrase_slug = phrase.map(sanitize_slug).unwrap_or_default();
    if phrase_slug.is_empty() {
        format!("{label}_{dist_tag}_{timestamp_ms}.wav")
    } else {
        format!("{label}_{dist_tag}_{phrase_slug}_{timestamp_ms}.wav")
    }
}

fn classify_sample_label(stem: &str) -> &'static str {
    let lower = stem.to_ascii_lowercase();
    if lower.starts_with("wake") {
        "wake"
    } else if lower.starts_with("neg") {
        "neg"
    } else {
        "unknown"
    }
}

fn scan_wake_samples(dir: &FsPath) -> WakeSamplesSummary {
    let mut by_stem: BTreeMap<String, (bool, WakeSampleEntry)> = BTreeMap::new();

    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.to_ascii_lowercase());
            let is_wav = match ext.as_deref() {
                Some("wav") => true,
                Some("json") => false,
                _ => continue,
            };
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let meta = entry.metadata().ok();
            let size_bytes = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            let modified_unix = meta
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);

            let sample = WakeSampleEntry {
                name: name.to_string(),
                label: classify_sample_label(stem).to_string(),
                path: path.to_string_lossy().into_owned(),
                size_bytes,
                modified_unix,
            };

            match by_stem.get(stem) {
                Some((existing_is_wav, _)) if *existing_is_wav && !is_wav => {}
                _ => {
                    by_stem.insert(stem.to_string(), (is_wav, sample));
                }
            }
        }
    }

    let mut all: Vec<WakeSampleEntry> = by_stem.into_values().map(|(_, e)| e).collect();
    let total = all.len();
    let wake_count = all.iter().filter(|e| e.label == "wake").count();
    let neg_count = all.iter().filter(|e| e.label == "neg").count();

    all.sort_by(|a, b| {
        b.modified_unix
            .cmp(&a.modified_unix)
            .then_with(|| b.name.cmp(&a.name))
    });
    all.truncate(20);

    WakeSamplesSummary {
        dir: dir.to_string_lossy().into_owned(),
        total,
        wake_count,
        neg_count,
        recent: all,
    }
}

fn find_deck_mic_binary() -> Option<PathBuf> {
    let default_bin = PathBuf::from("/usr/bin/deck-mic");
    if default_bin.is_file() {
        return Some(default_bin);
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join("deck-mic");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

async fn get_wake_samples() -> impl IntoResponse {
    let dir = wake_samples_dir();
    let summary = scan_wake_samples(&dir);
    (StatusCode::OK, Json(summary))
}

#[derive(Deserialize)]
struct WakeRecordBody {
    label: String,
    #[serde(default = "default_distance_m")]
    distance_m: f32,
    #[serde(default = "default_duration_secs")]
    duration_secs: f32,
    #[serde(default)]
    phrase: Option<String>,
}

fn default_distance_m() -> f32 {
    1.0
}

fn default_duration_secs() -> f32 {
    3.0
}

async fn post_wake_record(
    State(state): State<Arc<AppState>>,
    Json(body): Json<WakeRecordBody>,
) -> impl IntoResponse {
    let label = body.label.trim().to_ascii_lowercase();
    if label != "wake" && label != "neg" {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "label must be 'wake' or 'neg'"
            })),
        );
    }
    if !body.distance_m.is_finite() || body.distance_m <= 0.0 || body.distance_m > 20.0 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "distance_m must be between 0 and 20"
            })),
        );
    }
    if !body.duration_secs.is_finite() || body.duration_secs <= 0.0 || body.duration_secs > 30.0 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "duration_secs must be between 0 and 30"
            })),
        );
    }

    let Some(deck_mic_bin) = find_deck_mic_binary() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "ok": false,
                "error": "deck-mic not found at /usr/bin/deck-mic or in PATH"
            })),
        );
    };

    let dir = wake_samples_dir();
    if let Err(err) = tokio::fs::create_dir_all(&dir).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "ok": false,
                "error": format!("failed to create {}: {err}", dir.display())
            })),
        );
    }

    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let filename = generate_sample_filename(
        &label,
        body.distance_m,
        body.phrase.as_deref(),
        now_ms,
    );
    let out_path = dir.join(filename);
    let out_str = out_path.to_string_lossy().into_owned();
    let dist_str = format!("{:.2}", body.distance_m);
    let dur_str = format!("{:.2}", body.duration_secs);

    state.play_chime(ChimeKind::Wake);
    tokio::time::sleep(Duration::from_millis(250)).await;

    let cmd_result = tokio::process::Command::new(&deck_mic_bin)
        .args([
            "record-sample",
            "--label",
            &label,
            "--distance-m",
            &dist_str,
            "--duration-secs",
            &dur_str,
            "--out",
            &out_str,
        ])
        .output()
        .await;

    match cmd_result {
        Ok(output) if output.status.success() => {
            state.play_chime(ChimeKind::Done);
            let summary = scan_wake_samples(&dir);
            (
                StatusCode::OK,
                Json(json!({
                    "ok": true,
                    "path": out_str,
                    "wake_count": summary.wake_count,
                    "neg_count": summary.neg_count,
                    "total": summary.total,
                })),
            )
        }
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let detail = if !stderr.is_empty() { stderr } else { stdout };
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "ok": false,
                    "error": format!("deck-mic exited with {}: {}", output.status, detail),
                })),
            )
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "ok": false,
                "error": format!("failed to run {}: {err}", deck_mic_bin.display()),
            })),
        ),
    }
}

async fn get_training_status(State(state): State<Arc<AppState>>) -> Json<TrainingStatus> {
    Json(state.training_status().await)
}

#[derive(Deserialize)]
struct TrainingToggleBody {
    enabled: bool,
}

async fn post_training_toggle(
    State(state): State<Arc<AppState>>,
    Json(body): Json<TrainingToggleBody>,
) -> impl IntoResponse {
    match state.set_training_enabled(body.enabled).await {
        Ok(training) => {
            let snapshot = state.snapshot().await;
            let _ = state.ws_tx.send(WsMessage::Snapshot {
                snapshot: snapshot.clone(),
            });
            (
                StatusCode::OK,
                Json(json!({
                    "training": training,
                    "snapshot": snapshot,
                })),
            )
        }
        Err(err) => {
            let status = if err.contains("not configured") {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (status, Json(json!({ "error": err })))
        }
    }
}

#[derive(Deserialize)]
struct TtsBody {
    text: String,
}

async fn post_tts(
    State(state): State<Arc<AppState>>,
    Json(body): Json<TtsBody>,
) -> impl IntoResponse {
    let text = body.text.trim().to_string();
    if text.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "tts text cannot be empty" })),
        );
    }
    let has_emotion = extract_emotion_tag(&text).0.is_some();
    state.speak_text(text).await;
    if has_emotion {
        state.broadcast_snapshot().await;
    }
    (StatusCode::OK, Json(json!({ "ok": true })))
}

async fn post_tts_stop(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    state.stop_speaking().await;
    (StatusCode::OK, Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
struct EdgeTtsQuery {
    text: String,
    #[serde(default)]
    voice: Option<String>,
}

async fn get_tts_edge_pcm(
    State(state): State<Arc<AppState>>,
    Query(query): Query<EdgeTtsQuery>,
) -> Response {
    let text = query.text.trim();
    if text.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "text query parameter cannot be empty" })),
        )
            .into_response();
    }
    let voice = tts_cache::resolve_edge_voice(&state.tts_cfg, query.voice.as_deref());
    if !tts_cache::is_safe_voice_name(voice) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": format!("invalid voice name '{voice}'") })),
        )
            .into_response();
    }

    match tts_cache::get_or_synthesize_edge_pcm(&state.tts_cfg, voice, text).await {
        Ok(res) => {
            let mut resp = (StatusCode::OK, res.pcm).into_response();
            resp.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            resp.headers_mut().insert(
                header::HeaderName::from_static("x-tts-cache"),
                HeaderValue::from_static(if res.cache_hit { "hit" } else { "miss" }),
            );
            resp.headers_mut().insert(
                header::HeaderName::from_static("x-tts-sample-rate"),
                HeaderValue::from_static("24000"),
            );
            resp.headers_mut().insert(
                header::HeaderName::from_static("x-tts-format"),
                HeaderValue::from_static("s16le"),
            );
            resp
        }
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": err })),
        )
            .into_response(),
    }
}

pub fn resolve_avatars_dir(configured: Option<&str>) -> Option<PathBuf> {
    if let Some(raw) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(raw));
    }
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .map(|home| home.join(".local/share/deck-assistant/avatars"))
}

fn builtin_avatars() -> Vec<AvatarInfo> {
    vec![
        AvatarInfo {
            id: "orb".into(),
            name: "Ambient Orb".into(),
            kind: "orb".into(),
            builtin: true,
            entry: None,
            fps_cap: 30,
            description: "Minimal reactive ambient orb.".into(),
            layers: None,
        },
        AvatarInfo {
            id: "face".into(),
            name: "Vector Face".into(),
            kind: "face".into(),
            builtin: true,
            entry: None,
            fps_cap: 30,
            description: "Expressive vector face with emotion states.".into(),
            layers: None,
        },
    ]
}

fn scan_avatars(avatars_dir: Option<&FsPath>) -> Vec<AvatarInfo> {
    let mut avatars = builtin_avatars();
    let Some(dir) = avatars_dir else {
        return avatars;
    };
    let Ok(canonical_avatars_dir) = std::fs::canonicalize(dir) else {
        return avatars;
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return avatars;
    };

    let mut custom = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(folder_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !is_safe_avatar_id(folder_name) {
            tracing::warn!(folder = %folder_name, "skipping avatar directory with invalid id");
            continue;
        }
        let Ok(canonical_root) = std::fs::canonicalize(&path) else {
            continue;
        };
        if !canonical_root.starts_with(&canonical_avatars_dir) {
            tracing::warn!(folder = %folder_name, "skipping avatar directory escaping avatars_dir via symlink");
            continue;
        }
        let manifest_path = canonical_root.join("manifest.json");
        if !manifest_path.is_file() {
            continue;
        }
        let raw = match std::fs::read_to_string(&manifest_path) {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(path = %manifest_path.display(), error = %err, "failed to read avatar manifest");
                continue;
            }
        };
        let mut manifest: AvatarManifest = match serde_json::from_str(&raw) {
            Ok(m) => m,
            Err(err) => {
                tracing::warn!(path = %manifest_path.display(), error = %err, "failed to parse avatar manifest");
                continue;
            }
        };
        if !is_safe_avatar_id(&manifest.id) {
            tracing::warn!(id = %manifest.id, path = %manifest_path.display(), "skipping avatar manifest with invalid id");
            continue;
        }
        if manifest.id != folder_name {
            tracing::warn!(
                id = %manifest.id,
                folder = %folder_name,
                "skipping avatar manifest whose id does not match directory name"
            );
            continue;
        }
        if manifest.id == "orb" || manifest.id == "face" {
            tracing::warn!(id = %manifest.id, "skipping avatar manifest colliding with built-in id");
            continue;
        }
        manifest.builtin = false;
        custom.push(manifest);
    }

    custom.sort_by(|a, b| a.id.cmp(&b.id));
    avatars.extend(custom);
    avatars
}

async fn get_avatars(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let dir = resolve_avatars_dir(state.avatars_dir.as_deref());
    let avatars = scan_avatars(dir.as_deref());
    let active_id = state.hub.read().await.active_avatar.clone();
    (
        StatusCode::OK,
        Json(json!({
            "active_id": active_id,
            "avatars": avatars,
        })),
    )
}

#[derive(Deserialize)]
struct SelectAvatarBody {
    id: String,
}

async fn post_avatar_select(
    State(state): State<Arc<AppState>>,
    Json(body): Json<SelectAvatarBody>,
) -> impl IntoResponse {
    let id = body.id.trim().to_string();
    if !is_safe_avatar_id(&id) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid avatar id" })),
        );
    }
    let dir = resolve_avatars_dir(state.avatars_dir.as_deref());
    let avatars = scan_avatars(dir.as_deref());
    if !avatars.iter().any(|a| a.id == id) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("avatar '{id}' not found") })),
        );
    }
    {
        let mut hub = state.hub.write().await;
        hub.active_avatar = id.clone();
    }
    if let Some(path) = state.ui_state_path.as_deref() {
        if let Err(err) = save_persisted_active_avatar(path, &id) {
            tracing::warn!(path = %path.display(), error = %err, "failed to persist active avatar");
        }
    }
    let snapshot = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snapshot.clone(),
    });
    (
        StatusCode::OK,
        Json(json!({
            "active_id": id,
            "snapshot": snapshot,
        })),
    )
}

#[derive(Deserialize)]
struct EmotionBody {
    emotion: String,
}

async fn post_avatar_emotion(
    State(state): State<Arc<AppState>>,
    Json(body): Json<EmotionBody>,
) -> impl IntoResponse {
    let emotion = body.emotion.trim().to_ascii_lowercase();
    if !ALLOWED_EMOTIONS.contains(&emotion.as_str()) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": format!("invalid emotion '{emotion}'"),
                "allowed": ALLOWED_EMOTIONS,
            })),
        );
    }
    {
        let mut hub = state.hub.write().await;
        hub.avatar_emotion = emotion.clone();
    }
    let snapshot = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snapshot.clone(),
    });
    (
        StatusCode::OK,
        Json(json!({
            "emotion": emotion,
            "snapshot": snapshot,
        })),
    )
}

async fn serve_avatar_asset(
    method: Method,
    State(state): State<Arc<AppState>>,
    Path((id, rel_path)): Path<(String, String)>,
) -> Response {
    if !is_safe_avatar_id(&id) {
        return StatusCode::BAD_REQUEST.into_response();
    }
    if rel_path.contains("..") || rel_path.contains('\\') || rel_path.contains('\0') {
        return StatusCode::BAD_REQUEST.into_response();
    }

    let Some(avatars_dir) = resolve_avatars_dir(state.avatars_dir.as_deref()) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(canonical_avatars_dir) = tokio::fs::canonicalize(&avatars_dir).await else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let avatar_root = avatars_dir.join(&id);
    let Ok(canonical_root) = tokio::fs::canonicalize(&avatar_root).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if !canonical_root.starts_with(&canonical_avatars_dir)
        || !canonical_root.join("manifest.json").is_file()
    {
        return StatusCode::NOT_FOUND.into_response();
    }

    let rel = rel_path.trim_start_matches('/');
    if rel.is_empty() {
        return StatusCode::NOT_FOUND.into_response();
    }

    let candidate = avatar_root.join(rel);
    let Ok(canonical_target) = tokio::fs::canonicalize(&candidate).await else {
        return StatusCode::NOT_FOUND.into_response();
    };

    if !canonical_target.starts_with(&canonical_root) {
        return StatusCode::BAD_REQUEST.into_response();
    }
    let content_type = content_type_for_path(&canonical_target);

    if method == Method::HEAD {
        let Ok(meta) = tokio::fs::metadata(&canonical_target).await else {
            return StatusCode::NOT_FOUND.into_response();
        };
        if !meta.is_file() {
            return StatusCode::NOT_FOUND.into_response();
        }
        let mut resp = StatusCode::OK.into_response();
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static(content_type),
        );
        resp.headers_mut().insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        );
        if let Ok(len) = HeaderValue::from_str(&meta.len().to_string()) {
            resp.headers_mut().insert(header::CONTENT_LENGTH, len);
        }
        return resp;
    }

    if !canonical_target.is_file() {
        return StatusCode::NOT_FOUND.into_response();
    }

    match tokio::fs::read(&canonical_target).await {
        Ok(bytes) => build_asset_response(StatusCode::OK, content_type, bytes),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::Request;
    use deck_core::AppConfig;
    use deck_harness::build_harness;
    use tower::ServiceExt;

    use super::*;

    fn test_app_with_ui_dir(ui_dir: Option<String>) -> Router {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = ui_dir;
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        build_router(state)
    }

    fn test_app() -> Router {
        test_app_with_ui_dir(Some("/nonexistent/deck-assistant-ui-test-dir".into()))
    }

    async fn json_body(resp: axum::response::Response) -> Value {
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn health_endpoint_reports_api_version() {
        let app = test_app();
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_body(resp).await;
        assert_eq!(body["ok"], true);
        assert_eq!(body["api_version"], 1);
        assert_eq!(body["ui_available"], false);
        assert!(body["ui_dir"].is_null());
    }

    #[tokio::test]
    async fn serves_fallback_status_page_when_ui_dir_absent_and_snapshot() {
        let app = test_app();
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/html; charset=utf-8"
        );
        assert_eq!(
            resp.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-cache"
        );
        let bytes = axum::body::to_bytes(resp.into_body(), 2 * 1024 * 1024)
            .await
            .unwrap();
        let html = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(html.contains("Deck Assistant"));
        assert!(html.contains("deck-assistant-ui"));

        let snap_resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/snapshot")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(snap_resp.status(), StatusCode::OK);
        let snap: UiSnapshot = serde_json::from_value(json_body(snap_resp).await).unwrap();
        assert_eq!(snap.api_version, 1);
        assert_eq!(snap.assistant_state, AssistantState::Idle);
        assert!(!snap.entities.is_empty());
    }

    #[tokio::test]
    async fn serves_static_ui_files_and_rejects_path_traversal() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("deck-ui-static-test-{unique}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("index.html"), "<!doctype html><h1>Deck UI</h1>").unwrap();
        std::fs::write(dir.join("styles.css"), "body { color: white; }").unwrap();

        let app = test_app_with_ui_dir(Some(dir.to_string_lossy().into_owned()));

        let health_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health_resp.status(), StatusCode::OK);
        let health = json_body(health_resp).await;
        assert_eq!(health["ok"], true);
        assert_eq!(health["api_version"], 1);
        assert_eq!(health["ui_available"], true);
        assert_eq!(health["ui_dir"], dir.to_string_lossy().as_ref());

        let index_resp = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(index_resp.status(), StatusCode::OK);
        assert_eq!(
            index_resp.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/html; charset=utf-8"
        );
        assert_eq!(
            index_resp.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-cache"
        );
        let index_bytes = axum::body::to_bytes(index_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(index_bytes.as_ref(), b"<!doctype html><h1>Deck UI</h1>");

        let css_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/styles.css")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(css_resp.status(), StatusCode::OK);
        assert_eq!(
            css_resp.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/css; charset=utf-8"
        );
        assert_eq!(
            css_resp.headers().get(header::CACHE_CONTROL).unwrap(),
            "no-cache"
        );
        let css_bytes = axum::body::to_bytes(css_resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(css_bytes.as_ref(), b"body { color: white; }");

        let traversal_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/../etc/passwd")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(
            traversal_resp.status() == StatusCode::BAD_REQUEST
                || traversal_resp.status() == StatusCode::NOT_FOUND
        );

        let encoded_traversal_resp = app
            .oneshot(
                Request::builder()
                    .uri("/%2e%2e/etc/passwd")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(
            encoded_traversal_resp.status() == StatusCode::BAD_REQUEST
                || encoded_traversal_resp.status() == StatusCode::NOT_FOUND
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn timer_lifecycle_create_pause_resume_dismiss_delete() {
        let app = test_app();

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/timers")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"label":"Pasta","duration_secs":300}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CREATED);
        let body = json_body(resp).await;
        let id = body["timer"]["id"].as_str().unwrap().to_string();
        assert_eq!(body["timer"]["status"], "running");

        let pause_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/timers/{id}/pause"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(pause_resp.status(), StatusCode::OK);
        assert_eq!(json_body(pause_resp).await["timer"]["status"], "paused");

        let resume_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/timers/{id}/resume"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resume_resp.status(), StatusCode::OK);
        assert_eq!(json_body(resume_resp).await["timer"]["status"], "running");

        let dismiss_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/timers/{id}/dismiss"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(dismiss_resp.status(), StatusCode::OK);
        assert_eq!(json_body(dismiss_resp).await["timer"]["status"], "dismissed");

        let del_resp = app
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/api/timers/{id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(del_resp.status(), StatusCode::OK);
        assert!(json_body(del_resp).await["snapshot"]["timers"]
            .as_array()
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn smarthome_toggle_and_brightness_updates_demo_state() {
        let app = test_app();
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/smarthome/action")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"entity_id":"light.living_room","service":"turn_off"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_body(resp).await;
        let light = body["snapshot"]["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["entity_id"] == "light.living_room")
            .unwrap();
        assert_eq!(light["state"], "off");

        let bright_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/smarthome/action")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"entity_id":"light.living_room","service":"turn_on","data":{"brightness_pct":42}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bright_resp.status(), StatusCode::OK);
        let body2 = json_body(bright_resp).await;
        let light2 = body2["snapshot"]["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["entity_id"] == "light.living_room")
            .unwrap();
        assert_eq!(light2["state"], "on");
        assert_eq!(light2["attributes"]["brightness_pct"], 42);
    }

    #[tokio::test]
    async fn voice_prompt_routes_all_turns_to_harness() {
        let app = test_app();

        for text in ["set a 2 minute timer", "hello assistant harness"] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/voice/prompt")
                        .header("content-type", "application/json")
                        .body(Body::from(json!({ "text": text }).to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let body = json_body(resp).await;
            assert_eq!(body["handled_locally"], false);
            assert_eq!(body["reply"], text);
        }
    }

    #[tokio::test]
    async fn session_switch_dry_run_succeeds() {
        let app = test_app();
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/session/switch")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"target":"gamescope","dry_run":true}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_body(resp).await;
        assert_eq!(body["ok"], true);
        assert_eq!(body["target"], "gamescope");
    }

    #[test]
    fn wake_sample_filename_generation() {
        assert_eq!(
            generate_sample_filename("wake", 2.0, Some("Hey Deck!"), 1700000000123),
            "wake_2m_hey_deck_1700000000123.wav"
        );
        assert_eq!(
            generate_sample_filename("neg", 1.5, None, 1700000000456),
            "neg_1.5m_1700000000456.wav"
        );
        assert_eq!(
            generate_sample_filename("wake", 3.0, Some("   "), 1700000000789),
            "wake_3m_1700000000789.wav"
        );
    }

    #[test]
    fn wake_sample_directory_counting_and_dedup() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("deck-wake-samples-test-{unique}"));
        std::fs::create_dir_all(&dir).unwrap();

        // Paired .wav + .json with same stem should count once and prefer .wav
        std::fs::write(dir.join("wake_1m_hey_deck_1001.wav"), b"RIFF1234").unwrap();
        std::fs::write(dir.join("wake_1m_hey_deck_1001.json"), b"{}").unwrap();
        // Standalone wake .wav
        std::fs::write(dir.join("wake_2m_1002.wav"), b"RIFF5678").unwrap();
        // Standalone neg .wav and neg .json
        std::fs::write(dir.join("neg_1m_1003.wav"), b"RIFF0000").unwrap();
        std::fs::write(dir.join("neg_3m_1004.json"), b"{}").unwrap();
        // Non-sample file should be ignored
        std::fs::write(dir.join("notes.txt"), b"ignore me").unwrap();

        let summary = scan_wake_samples(&dir);
        assert_eq!(summary.total, 4);
        assert_eq!(summary.wake_count, 2);
        assert_eq!(summary.neg_count, 2);
        assert_eq!(summary.recent.len(), 4);
        assert!(summary
            .recent
            .iter()
            .any(|e| e.name == "wake_1m_hey_deck_1001.wav" && e.label == "wake"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn wake_endpoints_list_and_validate() {
        let app = test_app();

        let list_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/wake/samples")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(list_resp.status(), StatusCode::OK);
        let list_body = json_body(list_resp).await;
        assert!(list_body["dir"].is_string());
        assert!(list_body["total"].is_number());
        assert!(list_body["wake_count"].is_number());
        assert!(list_body["neg_count"].is_number());
        assert!(list_body["recent"].is_array());

        let bad_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/wake/record")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"label":"invalid","distance_m":1.0,"duration_secs":3.0}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);
        let bad_body = json_body(bad_resp).await;
        assert_eq!(bad_body["ok"], false);
    }

    #[tokio::test]
    async fn voice_wake_supports_idempotent_external_actions() {
        let app = test_app();

        // First listen triggers transition
        let r1 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/wake")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"action":"listen","keyword":"花花","source":"sherpa-kws"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);
        let b1 = json_body(r1).await;
        assert_eq!(b1["assistant_state"], "listening");
        assert_eq!(b1["changed"], true);

        // Duplicate listen is a no-op
        let r2 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/wake")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"action":"listen"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::OK);
        let b2 = json_body(r2).await;
        assert_eq!(b2["assistant_state"], "listening");
        assert_eq!(b2["changed"], false);

        // Idle resets cleanly
        let r3 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/wake")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"action":"idle"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r3.status(), StatusCode::OK);
        let b3 = json_body(r3).await;
        assert_eq!(b3["assistant_state"], "idle");
        assert_eq!(b3["changed"], true);

        // Empty body remains backwards-compatible toggle
        let r4 = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/wake")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r4.status(), StatusCode::OK);
        let b4 = json_body(r4).await;
        assert_eq!(b4["assistant_state"], "listening");
        assert_eq!(b4["changed"], true);
    }

    #[tokio::test]
    async fn training_mode_unconfigured_reports_unavailable_and_errors() {
        let app = test_app();

        let status_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/training/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(status_resp.status(), StatusCode::OK);
        let status_body = json_body(status_resp).await;
        assert_eq!(status_body["available"], false);
        assert_eq!(status_body["enabled"], false);
        assert_eq!(status_body["clips_count"], 0);
        assert_eq!(status_body["disk_mb"], 0.0);

        let toggle_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/training/toggle")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"enabled":true}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(toggle_resp.status(), StatusCode::BAD_REQUEST);
        let toggle_body = json_body(toggle_resp).await;
        assert!(toggle_body["error"].is_string());
    }

    #[tokio::test]
    async fn training_mode_toggle_spawns_and_stops_configured_command() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let inbox = std::env::temp_dir().join(format!("deck-training-inbox-test-{unique}"));
        std::fs::create_dir_all(&inbox).unwrap();
        std::fs::write(inbox.join("utt_001.wav"), vec![0u8; 2048]).unwrap();
        std::fs::write(inbox.join("utt_001.json"), b"{}").unwrap();

        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        cfg.training.command = Some("sleep".into());
        cfg.training.args = vec!["5".into()];
        cfg.training.inbox_dir = Some(inbox.to_string_lossy().into_owned());
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(state);

        let st_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/training/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(st_resp.status(), StatusCode::OK);
        let st_body = json_body(st_resp).await;
        assert_eq!(st_body["available"], true);
        assert_eq!(st_body["enabled"], false);
        assert_eq!(st_body["clips_count"], 1);
        assert!(st_body["disk_mb"].as_f64().unwrap() > 0.0);

        let on_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/training/toggle")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"enabled":true}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(on_resp.status(), StatusCode::OK);
        let on_body = json_body(on_resp).await;
        assert_eq!(on_body["training"]["enabled"], true);
        assert_eq!(on_body["snapshot"]["training"]["enabled"], true);

        let off_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/training/toggle")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"enabled":false}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(off_resp.status(), StatusCode::OK);
        let off_body = json_body(off_resp).await;
        assert_eq!(off_body["training"]["enabled"], false);
        assert_eq!(off_body["snapshot"]["training"]["enabled"], false);

        let _ = std::fs::remove_dir_all(&inbox);
    }

    #[tokio::test]
    async fn tts_endpoint_validates_text_and_returns_ok() {
        let app = test_app();

        let empty_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tts")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"   "}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(empty_resp.status(), StatusCode::BAD_REQUEST);

        let ok_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tts")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"hello deck"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let body = json_body(ok_resp).await;
        assert_eq!(body["ok"], true);

        let stop_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/tts/stop")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(stop_resp.status(), StatusCode::OK);
        let stop_body = json_body(stop_resp).await;
        assert_eq!(stop_body["ok"], true);
    }

    #[tokio::test]
    async fn followup_window_sets_on_voice_reply_and_clears_on_mic_mute() {
        let app = test_app();

        let local_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/prompt")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"set a 1 minute timer"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(local_resp.status(), StatusCode::OK);
        let local_body = json_body(local_resp).await;
        let local_until = local_body["snapshot"]["followup_until_unix"]
            .as_u64()
            .expect("followup_until_unix should be set after harness reply");
        assert!(local_until >= unix_now());

        let harness_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/prompt")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"hello followup"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(harness_resp.status(), StatusCode::OK);
        let harness_body = json_body(harness_resp).await;
        let harness_until = harness_body["snapshot"]["followup_until_unix"]
            .as_u64()
            .expect("followup_until_unix should be set after harness reply");
        assert!(harness_until >= unix_now());

        let mute_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/device/mic-mute")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"muted":true}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(mute_resp.status(), StatusCode::OK);
        let mute_body = json_body(mute_resp).await;
        assert!(mute_body["snapshot"]["followup_until_unix"].is_null());
    }

    #[tokio::test]
    async fn avatars_list_select_and_static_serving() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("deck-avatars-test-{unique}"));
        let custom_dir = dir.join("neko");
        std::fs::create_dir_all(&custom_dir).unwrap();
        std::fs::write(
            custom_dir.join("manifest.json"),
            r#"{"id":"neko","name":"Neko Bot","kind":"iframe","entry":"index.html"}"#,
        )
        .unwrap();
        std::fs::write(custom_dir.join("index.html"), "<h1>Neko</h1>").unwrap();
        std::fs::write(custom_dir.join("model.vrm"), b"glTF").unwrap();

        // Invalid manifest should be skipped gracefully
        let bad_dir = dir.join("broken");
        std::fs::create_dir_all(&bad_dir).unwrap();
        std::fs::write(bad_dir.join("manifest.json"), "{not json").unwrap();

        // Colliding built-in id should be skipped
        let orb_dir = dir.join("orb");
        std::fs::create_dir_all(&orb_dir).unwrap();
        std::fs::write(
            orb_dir.join("manifest.json"),
            r#"{"id":"orb","name":"Fake Orb","kind":"orb"}"#,
        )
        .unwrap();

        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        cfg.web.avatars_dir = Some(dir.to_string_lossy().into_owned());
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(state);

        let list_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/avatars")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(list_resp.status(), StatusCode::OK);
        let list_body = json_body(list_resp).await;
        assert_eq!(list_body["active_id"], "orb");
        let ids: Vec<&str> = list_body["avatars"]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["orb", "face", "neko"]);

        let missing_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/avatar/select")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"id":"does-not-exist"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing_resp.status(), StatusCode::NOT_FOUND);

        let select_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/avatar/select")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"id":"neko"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(select_resp.status(), StatusCode::OK);
        let select_body = json_body(select_resp).await;
        assert_eq!(select_body["active_id"], "neko");
        assert_eq!(select_body["snapshot"]["active_avatar"], "neko");

        let html_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/avatars/neko/index.html")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(html_resp.status(), StatusCode::OK);
        assert_eq!(
            html_resp.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/html; charset=utf-8"
        );

        let vrm_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/avatars/neko/model.vrm")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(vrm_resp.status(), StatusCode::OK);
        assert_eq!(
            vrm_resp.headers().get(header::CONTENT_TYPE).unwrap(),
            "model/gltf-binary"
        );

        let traversal_resp = app
            .oneshot(
                Request::builder()
                    .uri("/avatars/neko/%2e%2e/broken/manifest.json")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(
            traversal_resp.status() == StatusCode::BAD_REQUEST
                || traversal_resp.status() == StatusCode::NOT_FOUND
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn voice_prompt_extracts_emotion_tag_and_strips_reply() {
        let app = test_app();
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/prompt")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"[happy] Hello there!"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_body(resp).await;
        assert_eq!(body["reply"], "Hello there!");
        assert_eq!(body["snapshot"]["avatar_emotion"], "happy");
    }

    #[tokio::test]
    async fn avatar_emotion_endpoint_validates_and_updates_snapshot() {
        let app = test_app();

        let bad_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/avatar/emotion")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"emotion":"angry"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

        let ok_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/avatar/emotion")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"emotion":"HAPPY"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let body = json_body(ok_resp).await;
        assert_eq!(body["emotion"], "happy");
        assert_eq!(body["snapshot"]["avatar_emotion"], "happy");
    }

    #[tokio::test]
    async fn voice_prompt_resets_emotion_to_neutral_and_skips_empty_turn() {
        let app = test_app();

        let r1 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/prompt")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"[happy] Hi!"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);
        let b1 = json_body(r1).await;
        assert_eq!(b1["snapshot"]["avatar_emotion"], "happy");

        let r2 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/prompt")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"Plain reply"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::OK);
        let b2 = json_body(r2).await;
        assert_eq!(b2["snapshot"]["avatar_emotion"], "neutral");

        let turns_before = b2["snapshot"]["conversation"].as_array().unwrap().len();
        let r3 = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/prompt")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"[excited]"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r3.status(), StatusCode::OK);
        let b3 = json_body(r3).await;
        assert_eq!(b3["reply"], "");
        assert_eq!(b3["snapshot"]["avatar_emotion"], "excited");
        // Only the user turn should have been pushed, not an empty assistant turn
        let turns_after = b3["snapshot"]["conversation"].as_array().unwrap().len();
        assert_eq!(turns_after, turns_before + 1);
    }

    #[tokio::test]
    async fn serve_avatar_asset_blocks_symlink_escape_and_requires_manifest() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("deck-avatar-sec-test-{unique}"));
        let avatars_dir = root.join("avatars");
        let neko_dir = avatars_dir.join("neko");
        let no_manifest_dir = avatars_dir.join("raw");
        let secret_file = root.join("secret.txt");
        std::fs::create_dir_all(&neko_dir).unwrap();
        std::fs::create_dir_all(&no_manifest_dir).unwrap();
        std::fs::write(
            neko_dir.join("manifest.json"),
            r#"{"id":"neko","name":"Neko","kind":"iframe","entry":"index.html"}"#,
        )
        .unwrap();
        std::fs::write(neko_dir.join("index.html"), "<h1>Safe</h1>").unwrap();
        std::fs::write(no_manifest_dir.join("index.html"), "<h1>No Manifest</h1>").unwrap();
        std::fs::write(&secret_file, "TOP_SECRET").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&secret_file, neko_dir.join("leak.txt")).unwrap();

        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        cfg.web.avatars_dir = Some(avatars_dir.to_string_lossy().into_owned());
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(state);

        #[cfg(unix)]
        {
            let leak_resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/avatars/neko/leak.txt")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(leak_resp.status(), StatusCode::BAD_REQUEST);
        }

        let no_manifest_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/avatars/raw/index.html")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(no_manifest_resp.status(), StatusCode::NOT_FOUND);

        let head_resp = app
            .oneshot(
                Request::builder()
                    .method("HEAD")
                    .uri("/avatars/neko/index.html")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(head_resp.status(), StatusCode::OK);
        assert_eq!(
            head_resp.headers().get(header::CONTENT_LENGTH).unwrap(),
            "13"
        );
        let head_body = axum::body::to_bytes(head_resp.into_body(), 1024)
            .await
            .unwrap();
        assert!(head_body.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    fn collect_demux_text(events: Vec<DemuxEvent>) -> Option<String> {
        let mut s = String::new();
        for ev in events {
            if let DemuxEvent::Text(t) = ev {
                s.push_str(&t);
            }
        }
        (!s.is_empty()).then_some(s)
    }

    #[test]
    fn streaming_tag_demuxer_handles_split_and_duplicate_tags() {
        let mut s = StreamingTagDemuxer::default();
        assert_eq!(s.push("[hap"), vec![]);
        assert_eq!(s.push("py] "), vec![DemuxEvent::Emotion("happy".into())]);
        assert_eq!(s.emotion(), Some("happy"));
        assert_eq!(s.push("Hello!"), vec![DemuxEvent::Text("Hello!".into())]);
        assert_eq!(s.push(" More"), vec![DemuxEvent::Text(" More".into())]);

        let mut s2 = StreamingTagDemuxer::default();
        assert_eq!(
            s2.push("【happy】 [curious] Hi!"),
            vec![
                DemuxEvent::Emotion("happy".into()),
                DemuxEvent::Emotion("curious".into()),
                DemuxEvent::Text("Hi!".into()),
            ]
        );
        assert_eq!(s2.emotion(), Some("curious"));

        let mut s3 = StreamingTagDemuxer::default();
        assert_eq!(
            collect_demux_text(s3.push("[unknown] Keep")),
            Some("[unknown] Keep".into())
        );
        assert_eq!(s3.emotion(), None);

        let mut s4 = StreamingTagDemuxer::default();
        assert_eq!(
            collect_demux_text(s4.push("[incomplete")),
            Some("[incomplete".into())
        );
        assert_eq!(s4.finish(), vec![]);
    }

    #[test]
    fn streaming_tag_demuxer_handles_bpe_split_tokens_and_whitespace_tail() {
        let mut s = StreamingTagDemuxer::default();
        let mut reply = String::new();
        for chunk in ["[", "happy", "]", " Hello"] {
            if let Some(clean) = collect_demux_text(s.push(chunk)) {
                reply.push_str(&clean);
            }
        }
        if let Some(tail) = collect_demux_text(s.finish()) {
            reply.push_str(&tail);
        }
        assert_eq!(reply, "Hello");
        assert_eq!(s.emotion(), Some("happy"));

        let mut s_ws = StreamingTagDemuxer::default();
        assert_eq!(s_ws.push("["), vec![]);
        assert_eq!(s_ws.push("curious"), vec![]);
        assert_eq!(s_ws.push("]"), vec![DemuxEvent::Emotion("curious".into())]);
        assert_eq!(s_ws.push("   \n\t "), vec![]);
        assert_eq!(s_ws.finish(), vec![]);
        assert_eq!(s_ws.emotion(), Some("curious"));
    }

    #[test]
    fn streaming_tag_demuxer_emits_moods_and_vocal_cues_and_strips_xml() {
        // [thinking] is treated strictly as an avatar emotion tag, never suppressing speech
        let mut f = StreamingTagDemuxer::default();
        assert_eq!(
            f.push("[thinking] final answer"),
            vec![
                DemuxEvent::Emotion("thinking".into()),
                DemuxEvent::Text("final answer".into()),
            ]
        );
        assert_eq!(f.take_emotion_update().as_deref(), Some("thinking"));
        assert_eq!(f.take_emotion_update(), None);
        assert_eq!(f.finish(), vec![]);

        // Inline tag transition emits both texts and updates emotion live
        let mut f2 = StreamingTagDemuxer::default();
        assert_eq!(
            f2.push("[thinking] step 1 "),
            vec![
                DemuxEvent::Emotion("thinking".into()),
                DemuxEvent::Text("step 1 ".into()),
            ]
        );
        assert_eq!(f2.take_emotion_update().as_deref(), Some("thinking"));
        assert_eq!(
            f2.push("[happy] done"),
            vec![
                DemuxEvent::Emotion("happy".into()),
                DemuxEvent::Text("done".into()),
            ]
        );
        assert_eq!(f2.take_emotion_update().as_deref(), Some("happy"));
        assert_eq!(f2.finish(), vec![]);

        // Chunk-split tags
        let mut f3 = StreamingTagDemuxer::default();
        assert_eq!(f3.push("[thin"), vec![]);
        assert_eq!(f3.push("king] "), vec![DemuxEvent::Emotion("thinking".into())]);
        assert_eq!(f3.take_emotion_update().as_deref(), Some("thinking"));
        assert_eq!(f3.push("visible"), vec![DemuxEvent::Text("visible".into())]);
        assert_eq!(f3.push("[sa"), vec![]);
        assert_eq!(
            f3.push("d] ok"),
            vec![
                DemuxEvent::Emotion("sad".into()),
                DemuxEvent::Text("ok".into()),
            ]
        );
        assert_eq!(f3.take_emotion_update().as_deref(), Some("sad"));

        // Full-width emotion tags
        let mut f4 = StreamingTagDemuxer::default();
        assert_eq!(
            f4.push("【thinking】hello【sad】ok"),
            vec![
                DemuxEvent::Emotion("thinking".into()),
                DemuxEvent::Text("hello".into()),
                DemuxEvent::Emotion("sad".into()),
                DemuxEvent::Text("ok".into()),
            ]
        );
        assert_eq!(f4.emotion(), Some("sad"));

        // Vocal cues [sigh] / [laugh] / 【laugh】 (case-insensitive, chunk-split)
        let mut fc = StreamingTagDemuxer::default();
        assert_eq!(
            fc.push("[sigh] rough day. 【LAUGH】 [la"),
            vec![
                DemuxEvent::VocalCue("sigh".into()),
                DemuxEvent::Text("rough day. ".into()),
                DemuxEvent::VocalCue("laugh".into()),
            ]
        );
        assert_eq!(
            fc.push("ugh] jk!"),
            vec![
                DemuxEvent::VocalCue("laugh".into()),
                DemuxEvent::Text("jk!".into()),
            ]
        );
        assert_eq!(fc.emotion(), None);

        // XML <think>...</think> and <thinking>...</thinking> remain stripped
        let mut f5 = StreamingTagDemuxer::default();
        assert_eq!(
            collect_demux_text(f5.push("<think>inner</think>outer")),
            Some("outer".into())
        );
        assert_eq!(
            collect_demux_text(f5.push(" <thinking>more</thinking>end")),
            Some(" end".into())
        );

        let mut f6 = StreamingTagDemuxer::default();
        let mut out = String::new();
        for chunk in ["<thi", "nk>inner</th", "ink>outer"] {
            if let Some(s) = collect_demux_text(f6.push(chunk)) {
                out.push_str(&s);
            }
        }
        if let Some(tail) = collect_demux_text(f6.finish()) {
            out.push_str(&tail);
        }
        assert_eq!(out, "outer");

        // Unknown tags and comparisons preserved
        let mut f7 = StreamingTagDemuxer::default();
        assert_eq!(
            collect_demux_text(f7.push("[1] [foo] bar")),
            Some("[1] [foo] bar".into())
        );
        assert_eq!(
            collect_demux_text(f7.push(" 2 < 3 and 4 > 1")),
            Some(" 2 < 3 and 4 > 1".into())
        );
        assert_eq!(
            collect_demux_text(f7.push(" [2026-12-30] log")),
            Some(" [2026-12-30] log".into())
        );

        // Safety cap (>16 chars unclosed '[' flushed immediately)
        let mut f_cap = StreamingTagDemuxer::default();
        let long_open = format!("[{}", " ".repeat(17));
        assert_eq!(
            collect_demux_text(f_cap.push(&long_open)),
            Some(long_open)
        );
        assert_eq!(f_cap.finish(), vec![]);

        // Nested '<' inside <think> resyncs to closing tag
        let mut f8 = StreamingTagDemuxer::default();
        assert_eq!(
            collect_demux_text(f8.push("<think>a < 5</think>outer")),
            Some("outer".into())
        );
        assert_eq!(f8.finish(), vec![]);

        // Case-insensitive multiline <THINK>...</THINK>
        let mut f9 = StreamingTagDemuxer::default();
        assert_eq!(
            collect_demux_text(f9.push("<THINK>\nline1\nline2\n</THINK>done")),
            Some("done".into())
        );
        assert_eq!(f9.finish(), vec![]);

        // reset_segment() clears partial buffered tag without dropping current_emotion
        let mut f10 = StreamingTagDemuxer::default();
        let _ = f10.push("[happy] hi ");
        assert_eq!(f10.push("[thin"), vec![]);
        f10.reset_segment();
        assert_eq!(f10.push("hello"), vec![DemuxEvent::Text("hello".into())]);
        assert_eq!(f10.emotion(), Some("happy"));
        assert_eq!(f10.finish(), vec![]);

        // [thinking] with no following text yields no text at finish()
        let mut f11 = StreamingTagDemuxer::default();
        assert_eq!(f11.push("[thinking]"), vec![DemuxEvent::Emotion("thinking".into())]);
        assert_eq!(f11.finish(), vec![]);
        assert_eq!(f11.emotion(), Some("thinking"));

        // XML <think>...</think> with no following text never emits text
        let mut f12 = StreamingTagDemuxer::default();
        assert_eq!(f12.push("<think>secret</think>"), vec![]);
        assert_eq!(f12.finish(), vec![]);
    }

    #[test]
    fn mood_clause_chunker_splits_on_emotion_and_attaches_nonverbals() {
        let mut chunker = MoodClauseChunker::default();
        let mut out = Vec::new();
        out.extend(chunker.push(DemuxEvent::Text("Oof, rough. ".into())));
        out.extend(chunker.push(DemuxEvent::Emotion("sad".into())));
        out.extend(chunker.push(DemuxEvent::Text("Can you check?".into())));
        out.extend(chunker.finish());
        assert_eq!(
            out,
            vec![
                VoiceClause {
                    index: 0,
                    text: "Oof, rough.".into(),
                    emotion: "neutral".into(),
                    nonverbals: vec![],
                },
                VoiceClause {
                    index: 1,
                    text: "Can you check?".into(),
                    emotion: "sad".into(),
                    nonverbals: vec![],
                },
            ]
        );

        let mut chunker2 = MoodClauseChunker::default();
        let mut out2 = Vec::new();
        out2.extend(chunker2.push(DemuxEvent::VocalCue("laugh".into())));
        out2.extend(chunker2.push(DemuxEvent::Emotion("happy".into())));
        out2.extend(chunker2.push(DemuxEvent::Text("Nice!".into())));
        out2.extend(chunker2.finish());
        assert_eq!(
            out2,
            vec![VoiceClause {
                index: 0,
                text: "Nice!".into(),
                emotion: "happy".into(),
                nonverbals: vec!["laugh".into()],
            }]
        );

        // Mid-sentence emotion tag force-flushes buffered text with the OLD emotion first
        let mut chunker3 = MoodClauseChunker::default();
        let mut out3 = Vec::new();
        out3.extend(chunker3.push(DemuxEvent::Text("Wait a second ".into())));
        out3.extend(chunker3.push(DemuxEvent::Emotion("surprised".into())));
        out3.extend(chunker3.push(DemuxEvent::Text("it worked!".into())));
        out3.extend(chunker3.finish());
        assert_eq!(
            out3,
            vec![
                VoiceClause {
                    index: 0,
                    text: "Wait a second".into(),
                    emotion: "neutral".into(),
                    nonverbals: vec![],
                },
                VoiceClause {
                    index: 1,
                    text: "it worked!".into(),
                    emotion: "surprised".into(),
                    nonverbals: vec![],
                },
            ]
        );
    }

    #[test]
    fn streaming_clause_splitter_preserves_decimals_across_chunks() {
        let mut s = StreamingClauseSplitter::default();
        let mut out = Vec::new();
        for chunk in ["气温2", ".", "7度", "，湿度百分之96。"] {
            out.extend(s.push(chunk).into_iter().map(|(_, c)| c));
        }
        out.extend(s.finish().into_iter().map(|(_, c)| c));
        assert_eq!(out, vec!["气温2.7度，湿度百分之96。"]);
    }

    #[tokio::test]
    async fn cors_restricts_api_to_localhost_and_allows_opaque_avatar_origins() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("deck-cors-test-{unique}"));
        let neko_dir = dir.join("neko");
        std::fs::create_dir_all(&neko_dir).unwrap();
        std::fs::write(
            neko_dir.join("manifest.json"),
            r#"{"id":"neko","name":"Neko","kind":"iframe","entry":"index.html"}"#,
        )
        .unwrap();
        std::fs::write(neko_dir.join("model.vrm"), b"glTF").unwrap();

        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        cfg.web.avatars_dir = Some(dir.to_string_lossy().into_owned());
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(state);

        // Evil, opaque, and lookalike origins must not receive ACAO on /api/health
        for blocked_origin in [
            "https://evil.example",
            "null",
            "http://localhost.evil.example",
            "http://127.0.0.1.evil.example",
            "http://localhost@evil.example",
            "http://localhost:8930/extra",
        ] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/api/health")
                        .header(header::ORIGIN, blocked_origin)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert!(
                resp.headers()
                    .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                    .is_none(),
                "expected no ACAO header for blocked origin {blocked_origin}"
            );
        }

        // Preflight from evil origin on /api/health must not allow it
        let evil_preflight = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::OPTIONS)
                    .uri("/api/health")
                    .header(header::ORIGIN, "https://evil.example")
                    .header(header::ACCESS_CONTROL_REQUEST_METHOD, "GET")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(evil_preflight
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none());

        // Localhost origins are echoed back on /api/health (and preflight)
        for allowed_origin in [
            "http://127.0.0.1",
            "http://127.0.0.1:8930",
            "https://127.0.0.1:8443",
            "http://localhost",
            "http://localhost:5173",
            "https://localhost:8443",
        ] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/api/health")
                        .header(header::ORIGIN, allowed_origin)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(
                resp.headers()
                    .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                    .and_then(|v| v.to_str().ok()),
                Some(allowed_origin),
                "expected ACAO echo for allowed origin {allowed_origin}"
            );
        }

        let local_preflight = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::OPTIONS)
                    .uri("/api/voice/prompt")
                    .header(header::ORIGIN, "http://127.0.0.1:8930")
                    .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            local_preflight
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("http://127.0.0.1:8930")
        );

        // Requests without an Origin header (native UI, curl, deck-cli) work normally
        let no_origin_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(no_origin_resp.status(), StatusCode::OK);
        assert!(no_origin_resp
            .headers()
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none());

        // /avatars/* keeps wildcard CORS so sandboxed opaque-origin iframes can fetch assets
        let avatar_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/avatars/neko/model.vrm")
                    .header(header::ORIGIN, "null")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(avatar_resp.status(), StatusCode::OK);
        assert_eq!(
            avatar_resp
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );

        let avatar_preflight = app
            .oneshot(
                Request::builder()
                    .method(Method::OPTIONS)
                    .uri("/avatars/neko/model.vrm")
                    .header(header::ORIGIN, "null")
                    .header(header::ACCESS_CONTROL_REQUEST_METHOD, "GET")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            avatar_preflight
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn voice_event_updates_state_and_broadcasts_ws_voice_event() {
        let cfg = AppConfig::default();
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let mut ws_rx = state.ws_tx.subscribe();
        let app = build_router(state);

        let cases = [
            (r#"{"event":"wake","keyword":"花花","source":"kws"}"#, "listening"),
            (r#"{"event":"speech_end","source":"asr"}"#, "processing"),
            (r#"{"event":"speak_start","emotion":"happy"}"#, "speaking"),
            (r#"{"event":"finish","followup_secs":8}"#, "idle"),
            (r#"{"event":"error","reason":"asr_fail"}"#, "error"),
            (r#"{"event":"cancel"}"#, "idle"),
        ];

        for (payload, expected_state) in cases {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/voice/event")
                        .header("content-type", "application/json")
                        .body(Body::from(payload))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let body = json_body(resp).await;
            assert_eq!(body["ok"], true);
            assert_eq!(body["assistant_state"], expected_state);
        }

        let mut saw_voice_events = 0usize;
        while let Ok(msg) = ws_rx.try_recv() {
            if matches!(msg, WsMessage::VoiceEvent { .. }) {
                saw_voice_events += 1;
            }
        }
        assert_eq!(saw_voice_events, cases.len());
    }

    struct ChunkedMockHarness;

    #[async_trait::async_trait]
    impl deck_harness::AgentHarness for ChunkedMockHarness {
        async fn send_turn(
            &self,
            _prompt: &str,
        ) -> Result<mpsc::Receiver<HarnessEvent>, deck_harness::HarnessError> {
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                for chunk in ["[hap", "py] 你好！", "今天天气", "很不错。"] {
                    let _ = tx.send(HarnessEvent::Delta(chunk.into())).await;
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                let _ = tx.send(HarnessEvent::Done).await;
            });
            Ok(rx)
        }
    }

    #[tokio::test]
    async fn voice_turn_sse_routes_all_turns_to_harness_and_streams_clauses() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let mut state = AppState::new(&cfg, Box::new(ChunkedMockHarness), false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(state);

        // Even phrase-like inputs route straight to the harness (no local regex interception).
        for text in ["音量调到五十", "跟我聊聊天"] {
            let stream_resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/voice/turn")
                        .header("content-type", "application/json")
                        .body(Body::from(json!({ "text": text }).to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(stream_resp.status(), StatusCode::OK);
            assert!(stream_resp
                .headers()
                .get(header::CONTENT_TYPE)
                .unwrap()
                .to_str()
                .unwrap()
                .contains("text/event-stream"));
            let stream_body = String::from_utf8(
                axum::body::to_bytes(stream_resp.into_body(), 1024 * 1024)
                    .await
                    .unwrap()
                    .to_vec(),
            )
            .unwrap();
            assert!(stream_body.contains("\"emotion\":\"happy\""), "{stream_body}");
            assert!(stream_body.contains("\"clause\":\"你好！\""), "{stream_body}");
            assert!(
                stream_body.contains("\"clause\":\"今天天气很不错。\""),
                "{stream_body}"
            );
            assert!(
                stream_body.contains("\"handled_locally\":false"),
                "{stream_body}"
            );
            assert!(
                stream_body.contains("\"reply\":\"你好！今天天气很不错。\""),
                "{stream_body}"
            );
        }
    }

    struct MultiMoodMockHarness;

    #[async_trait::async_trait]
    impl deck_harness::AgentHarness for MultiMoodMockHarness {
        async fn send_turn(
            &self,
            _prompt: &str,
        ) -> Result<mpsc::Receiver<HarnessEvent>, deck_harness::HarnessError> {
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                for chunk in ["Oof, rough. ", "[sad] Can you check? ", "[laugh] [happy] Nice!"] {
                    let _ = tx.send(HarnessEvent::Delta(chunk.into())).await;
                }
                let _ = tx.send(HarnessEvent::Done).await;
            });
            Ok(rx)
        }
    }

    #[tokio::test]
    async fn voice_turn_sse_emits_per_clause_emotion_and_nonverbals() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let mut state = AppState::new(&cfg, Box::new(MultiMoodMockHarness), false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(state);

        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/turn")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "text": "status?" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = String::from_utf8(
            axum::body::to_bytes(resp.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();

        let mut clauses = Vec::new();
        let mut delta_text = String::new();
        let mut done_reply = String::new();
        let mut cur_event = String::new();
        for line in body.lines() {
            if let Some(ev) = line.strip_prefix("event: ") {
                cur_event = ev.trim().to_string();
            } else if let Some(data) = line.strip_prefix("data: ") {
                let v: Value = serde_json::from_str(data).unwrap();
                match cur_event.as_str() {
                    "clause" => clauses.push(v),
                    "delta" => delta_text.push_str(v["delta"].as_str().unwrap_or("")),
                    "done" => done_reply = v["reply"].as_str().unwrap_or("").to_string(),
                    _ => {}
                }
            }
        }

        assert_eq!(delta_text, "Oof, rough. Can you check? Nice!");
        assert_eq!(done_reply, "Oof, rough. Can you check? Nice!");
        assert_eq!(clauses.len(), 3, "body: {body}");
        assert_eq!(clauses[0]["clause"], "Oof, rough.");
        assert_eq!(clauses[0]["emotion"], "neutral");
        assert!(clauses[0].get("nonverbals").is_none());
        assert_eq!(clauses[1]["clause"], "Can you check?");
        assert_eq!(clauses[1]["emotion"], "sad");
        assert!(clauses[1].get("nonverbals").is_none());
        assert_eq!(clauses[2]["clause"], "Nice!");
        assert_eq!(clauses[2]["emotion"], "happy");
        assert_eq!(clauses[2]["nonverbals"], json!(["laugh"]));
    }

    #[tokio::test]
    async fn tts_edge_and_pcm_alias_serve_cached_audio_and_validate_params() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let cache_dir = std::env::temp_dir().join(format!("deck-web-tts-test-{unique}"));
        std::fs::create_dir_all(&cache_dir).unwrap();

        let voice = "zh-CN-XiaoxiaoNeural";
        let text = "hello";
        let key = tts_cache::cache_key(voice, text);
        let fake_pcm = vec![0x11u8, 0x22, 0x33, 0x44];
        std::fs::write(cache_dir.join(format!("{key}.pcm")), &fake_pcm).unwrap();

        let mut cfg = AppConfig::default();
        cfg.tts.edge_cache_dir = Some(cache_dir.to_string_lossy().into_owned());
        cfg.tts.edge_voice = Some(voice.into());
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(state);

        for path in ["/api/tts/edge?text=hello", "/api/tts/pcm?text=hello"] {
            let resp = app
                .clone()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(
                resp.headers().get("x-tts-cache").unwrap(),
                "hit"
            );
            assert_eq!(
                resp.headers().get("x-tts-sample-rate").unwrap(),
                "24000"
            );
            let bytes = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
            assert_eq!(bytes.as_ref(), fake_pcm.as_slice());
        }

        let bad_voice = app
            .oneshot(
                Request::builder()
                    .uri("/api/tts/edge?text=hello&voice=..%2Fbad")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_voice.status(), StatusCode::BAD_REQUEST);

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[tokio::test]
    async fn voice_vad_get_post_clamps_and_broadcasts() {
        let cfg = AppConfig::default();
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let mut ws_rx = state.ws_tx.subscribe();
        let app = build_router(state);

        let get_default = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/voice/vad")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(get_default.status(), StatusCode::OK);
        let default_body = json_body(get_default).await;
        assert_eq!(default_body["sensitivity_pct"], 60);
        assert_eq!(default_body["params"]["sensitivity_pct"], 60);

        let post_85 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/vad")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"sensitivity_pct":85}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(post_85.status(), StatusCode::OK);
        let post_85_body = json_body(post_85).await;
        assert_eq!(post_85_body["ok"], true);
        assert_eq!(post_85_body["sensitivity_pct"], 85);
        assert_eq!(post_85_body["params"]["sensitivity_pct"], 85);

        let ws_msg = ws_rx.try_recv().unwrap();
        let ws_json = serde_json::to_value(&ws_msg).unwrap();
        assert_eq!(ws_json["type"], "vad_config");
        assert_eq!(ws_json["sensitivity_pct"], 85);
        assert_eq!(ws_json["params"]["sensitivity_pct"], 85);

        let get_85 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/voice/vad")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(get_85.status(), StatusCode::OK);
        let get_85_body = json_body(get_85).await;
        assert_eq!(get_85_body["sensitivity_pct"], 85);
        assert_eq!(get_85_body["params"], post_85_body["params"]);

        let post_150 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/vad")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"sensitivity_pct":150}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(post_150.status(), StatusCode::OK);
        let post_150_body = json_body(post_150).await;
        assert_eq!(post_150_body["ok"], true);
        assert_eq!(post_150_body["sensitivity_pct"], 100);
        assert_eq!(post_150_body["params"]["sensitivity_pct"], 100);
        assert_eq!(post_150_body["params"]["min_speech_ms"], 140);
        assert_eq!(post_150_body["params"]["hangover_ms"], 900);

        let get_100 = app
            .oneshot(
                Request::builder()
                    .uri("/api/voice/vad")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(get_100.status(), StatusCode::OK);
        let get_100_body = json_body(get_100).await;
        assert_eq!(get_100_body["sensitivity_pct"], 100);
        assert_eq!(get_100_body["params"]["sensitivity_pct"], 100);
    }

    async fn read_ws_text_frame(
        stream: &mut tokio::net::TcpStream,
    ) -> serde_json::Value {
        use tokio::io::AsyncReadExt;
        let mut hdr = [0u8; 2];
        stream.read_exact(&mut hdr).await.unwrap();
        assert_eq!(hdr[0] & 0x0f, 0x1, "expected text frame");
        assert_eq!(hdr[1] & 0x80, 0, "server frames must be unmasked");
        let len_code = hdr[1] & 0x7f;
        let len = match len_code {
            126 => {
                let mut ext = [0u8; 2];
                stream.read_exact(&mut ext).await.unwrap();
                u16::from_be_bytes(ext) as usize
            }
            127 => {
                let mut ext = [0u8; 8];
                stream.read_exact(&mut ext).await.unwrap();
                u64::from_be_bytes(ext) as usize
            }
            n => n as usize,
        };
        let mut payload = vec![0u8; len];
        stream.read_exact(&mut payload).await.unwrap();
        serde_json::from_slice(&payload).unwrap()
    }

    #[tokio::test]
    async fn voice_settings_get_patch_persistence_and_ws_initial_sync() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("deck-audio-settings-test-{unique}"));
        let settings_path = dir.join("nested").join("audio_settings.json");

        let cfg = AppConfig::default();
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        {
            let st = Arc::get_mut(&mut state).unwrap();
            st.ui_state_path = None;
            st.audio_settings_path = settings_path.clone();
        }
        let app = build_router(state);

        // 1. Defaults on GET /api/voice/settings
        let get_default = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/voice/settings")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(get_default.status(), StatusCode::OK);
        let def_body = json_body(get_default).await;
        assert_eq!(def_body["settings"]["vad_sensitivity_pct"], 60);
        assert_eq!(def_body["settings"]["wake_sensitivity_pct"], 60);
        assert!(def_body["settings"]["hangover_ms_override"].is_null());
        assert_eq!(def_body["settings"]["barge_in_enabled"], true);
        assert_eq!(def_body["settings"]["barge_in_sensitivity_pct"], 50);
        assert_eq!(def_body["settings"]["follow_up_window_secs"], 0);
        assert_eq!(def_body["settings"]["night_volume_cap_enabled"], false);
        assert_eq!(def_body["settings"]["night_start_hour"], 22);
        assert_eq!(def_body["settings"]["night_end_hour"], 7);

        // 2. Partial POST updates specified fields while preserving untouched fields
        let patch = json!({
            "wake_sensitivity_pct": 80,
            "hangover_ms_override": 1200,
            "barge_in_enabled": false,
            "follow_up_window_secs": 8,
            "asr_hotwords": ["  花花 ", "", "开灯", "花花", "台灯"],
            "tts_gain": 1.35,
            "night_volume_cap_enabled": true,
            "night_tts_gain": 0.45,
            "night_start_hour": 23,
            "night_end_hour": 6
        });
        let post_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/settings")
                    .header("content-type", "application/json")
                    .body(Body::from(patch.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(post_resp.status(), StatusCode::OK);
        let post_body = json_body(post_resp).await;
        assert_eq!(post_body["ok"], true);
        assert_eq!(post_body["settings"]["vad_sensitivity_pct"], 60);
        assert_eq!(post_body["settings"]["wake_sensitivity_pct"], 80);
        assert_eq!(post_body["settings"]["hangover_ms_override"], 1200);
        assert_eq!(post_body["params"]["vad"]["hangover_ms"], 1200);
        assert_eq!(post_body["settings"]["barge_in_enabled"], false);
        assert_eq!(post_body["params"]["barge_in"]["enabled"], false);
        assert_eq!(post_body["settings"]["barge_in_sensitivity_pct"], 50);
        assert_eq!(post_body["settings"]["follow_up_window_secs"], 8);
        assert_eq!(
            post_body["settings"]["asr_hotwords"],
            json!(["花花", "开灯", "台灯"])
        );
        assert_eq!(post_body["params"]["asr_prompt"], "花花，开灯，台灯");
        assert!((post_body["settings"]["tts_gain"].as_f64().unwrap() - 1.35).abs() < 1e-5);
        assert_eq!(post_body["settings"]["night_volume_cap_enabled"], true);
        assert!((post_body["settings"]["night_tts_gain"].as_f64().unwrap() - 0.45).abs() < 1e-5);
        assert_eq!(post_body["settings"]["night_start_hour"], 23);
        assert_eq!(post_body["settings"]["night_end_hour"], 6);

        // 3. Clearing hangover_ms_override with explicit null restores curve hangover
        let clear_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/settings")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"hangover_ms_override":null}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(clear_resp.status(), StatusCode::OK);
        let clear_body = json_body(clear_resp).await;
        assert!(clear_body["settings"]["hangover_ms_override"].is_null());
        assert_eq!(clear_body["params"]["vad"]["hangover_ms"], 720);
        assert_eq!(clear_body["settings"]["wake_sensitivity_pct"], 80);

        // 4. Atomic persistence round-trip
        let loaded = crate::state::load_audio_settings(&settings_path, 25);
        assert_eq!(loaded.wake_sensitivity_pct, 80);
        assert_eq!(loaded.hangover_ms_override, None);
        assert!(!loaded.barge_in_enabled);
        assert_eq!(loaded.follow_up_window_secs, 8);
        assert_eq!(loaded.asr_hotwords, vec!["花花", "开灯", "台灯"]);
        assert!(loaded.night_volume_cap_enabled);
        let tmp_leftovers: Vec<_> = std::fs::read_dir(dir.join("nested"))
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(tmp_leftovers.is_empty());

        let mut manual_saved = loaded.clone();
        manual_saved.follow_up_window_secs = 12;
        crate::state::save_audio_settings(&settings_path, &manual_saved).unwrap();
        assert_eq!(
            crate::state::load_audio_settings(&settings_path, 25).follow_up_window_secs,
            12
        );

        // 5. Initial WS connect receives snapshot -> vad_config -> audio_settings without POST
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "GET /ws HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp_buf = Vec::new();
        let mut byte = [0u8; 1];
        while !resp_buf.ends_with(b"\r\n\r\n") {
            stream.read_exact(&mut byte).await.unwrap();
            resp_buf.push(byte[0]);
        }
        let head = String::from_utf8_lossy(&resp_buf);
        assert!(head.contains("101 Switching Protocols"), "{head}");

        let msg1 = read_ws_text_frame(&mut stream).await;
        let msg2 = read_ws_text_frame(&mut stream).await;
        let msg3 = read_ws_text_frame(&mut stream).await;
        assert_eq!(msg1["type"], "snapshot");
        assert_eq!(msg2["type"], "vad_config");
        assert_eq!(msg2["sensitivity_pct"], 60);
        assert_eq!(msg3["type"], "audio_settings");
        assert_eq!(msg3["settings"]["wake_sensitivity_pct"], 80);
        assert_eq!(msg3["settings"]["barge_in_enabled"], false);
        assert_eq!(msg3["params"]["asr_prompt"], "花花，开灯，台灯");

        drop(stream);
        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn test_state_and_app() -> (Arc<AppState>, Router) {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(Arc::clone(&state));
        (state, app)
    }

    async fn post_json(app: &Router, uri: &str, payload: Value) -> (StatusCode, Value) {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let body = json_body(resp).await;
        (status, body)
    }

    #[tokio::test]
    async fn voice_floor_endpoint_returns_defaults_and_schema() {
        let (state, app) = test_state_and_app();
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/voice/floor")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_body(resp).await;
        assert_eq!(body["floor_state"], "dormant");
        assert_eq!(body["assistant_state"], "idle");
        assert_eq!(body["topic_epoch"], 0);
        assert!(body["active_turn_id"].is_null());
        assert_eq!(body["active_window_secs"], 12.0);
        assert!(body["active_window_deadline"].is_null());
        assert!(body["last_dormant_at"].is_null());
        assert_eq!(body["belief_state"]["session_key"], "voice_deck_main");
        assert_eq!(body["belief_state"]["topic_epoch"], 0);
        assert_eq!(body["belief_state"]["pending_jobs"], json!([]));
        assert_eq!(body["belief_state"]["ready_results"], json!([]));
        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn voice_control_roundtrip_handles_cursor_cancel_reasoner_and_timeout() {
        use deck_core::{FloorEvent, FloorState};

        let (state, app) = test_state_and_app();
        let mut ws_rx = state.ws_tx.subscribe();

        // Seed assistant turn and put FSM into speaking state.
        state
            .push_turn("assistant", "The living room lights are now on.".into(), "harness")
            .await;
        {
            let mut rt = state.continuous_voice.lock().await;
            rt.fsm.transition(&FloorEvent::Wake, 100.0, Some("turn_001".into())).unwrap();
            rt.fsm.transition(&FloorEvent::EndOfTurn, 101.0, None).unwrap();
            rt.fsm.transition(&FloorEvent::FirstTtsChunk, 102.0, None).unwrap();
            rt.belief.bump_topic_epoch(Some("lights".into()));
            rt.fsm.topic_epoch = rt.belief.topic_epoch;
        }

        // 1. barge_in_suspect leaves state intact.
        let (st, body) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "barge_in_suspect",
                "timestamp": 103.0,
                "rms": 0.042,
                "turn_id": "turn_001"
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["ok"], true);
        assert_eq!(body["kind"], "barge_in_suspect");
        assert!(body["decision"].is_null());
        assert_eq!(body["floor_state"], "speaking");
        assert_eq!(body["assistant_state"], "speaking");
        assert_eq!(
            state.continuous_voice.lock().await.last_barge_in_suspect_ts,
            Some(103.0)
        );
        // follow_up_window_secs == 0 keeps DEFAULT_ACTIVE_WINDOW_SECS (12.0).
        assert_eq!(state.continuous_voice.lock().await.fsm.active_window_secs, 12.0);
        // Non-state-changing control frames must not broadcast WsMessage::FloorState.
        assert!(ws_rx.try_recv().is_err());

        // 2a. Mismatched turn_id cursor must not truncate the active turn, and is cleared.
        let (st, _) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "playback_cursor",
                "timestamp": 103.1,
                "turn_id": "turn_999",
                "played_chars": 4,
                "total_chars": 34,
                "text_prefix": "Wrong"
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let (st, body) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "cancel_generation",
                "timestamp": 103.2,
                "reason": "barge_in",
                "turn_id": "turn_001"
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["floor_state"], "listening");
        {
            let hub = state.hub.read().await;
            let last_assistant = hub
                .conversation
                .iter()
                .rev()
                .find(|t| t.role == "assistant")
                .unwrap();
            assert_eq!(last_assistant.text, "The living room lights are now on.");
        }
        assert!(state.continuous_voice.lock().await.last_cursor.is_none());
        // Drain the speaking -> listening FloorState broadcast and return to speaking.
        let _ = ws_rx.try_recv().unwrap();
        {
            let mut rt = state.continuous_voice.lock().await;
            rt.fsm.transition(&FloorEvent::EndOfTurn, 103.22, None).unwrap();
            rt.fsm.transition(&FloorEvent::FirstTtsChunk, 103.24, None).unwrap();
        }
        assert!(ws_rx.try_recv().is_err());

        // 2b. playback_cursor + cancel_generation transitions speaking -> listening & truncates turn.
        let (st, body) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "playback_cursor",
                "timestamp": 103.3,
                "turn_id": "turn_001",
                "played_chars": 15,
                "total_chars": 34,
                "text_prefix": "The living room "
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["kind"], "playback_cursor");
        assert!(body["decision"].is_null());
        assert_eq!(body["floor_state"], "speaking");

        let (st, body) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "cancel_generation",
                "timestamp": 103.5,
                "reason": "barge_in",
                "turn_id": "turn_001"
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["kind"], "cancel_generation");
        assert!(body["decision"].is_null());
        assert_eq!(body["floor_state"], "listening");
        assert_eq!(body["assistant_state"], "listening");
        assert_eq!(body["topic_epoch"], 1);
        assert_eq!(body["active_turn_id"], "turn_001");
        {
            let hub = state.hub.read().await;
            let last_assistant = hub
                .conversation
                .iter()
                .rev()
                .find(|t| t.role == "assistant")
                .unwrap();
            assert_eq!(last_assistant.text, "The living room [interrupted]");
            assert_eq!(hub.assistant_state, AssistantState::Listening);
        }
        assert!(state.continuous_voice.lock().await.last_cursor.is_none());
        assert!(
            state
                .continuous_voice
                .lock()
                .await
                .last_barge_in_suspect_ts
                .is_none()
        );
        match ws_rx.try_recv().unwrap() {
            WsMessage::FloorState {
                floor_state,
                assistant_state,
                topic_epoch,
                active_turn_id,
                ..
            } => {
                assert_eq!(floor_state, FloorState::Listening);
                assert_eq!(assistant_state, AssistantState::Listening);
                assert_eq!(topic_epoch, 1);
                assert_eq!(active_turn_id.as_deref(), Some("turn_001"));
            }
            other => panic!("expected WsMessage::FloorState, got {other:?}"),
        }

        // 3. reasoner_update returns "discarded" on stale epoch and leaves belief state untouched.
        let (st, body) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "reasoner_update",
                "job_id": "job_old",
                "topic_epoch": 0,
                "summary": "stale result",
                "facts": ["old"],
                "timestamp": 104.0
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["kind"], "reasoner_update");
        assert_eq!(body["decision"], "discarded");
        assert_eq!(body["floor_state"], "listening");
        {
            let rt = state.continuous_voice.lock().await;
            assert!(rt.belief.ready_results.is_empty());
            assert!(rt.belief.verified_facts.is_empty());
        }
        assert!(ws_rx.try_recv().is_err());

        // 4. reasoner_update returns "queued" in listening and speaking.
        let (st, body) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "reasoner_update",
                "job_id": "job_listen",
                "topic_epoch": 1,
                "summary": "ready during listen",
                "facts": ["fact1"],
                "timestamp": 104.5
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["decision"], "queued");
        assert_eq!(body["floor_state"], "listening");

        {
            let mut rt = state.continuous_voice.lock().await;
            rt.fsm.transition(&FloorEvent::EndOfTurn, 105.0, None).unwrap();
            rt.fsm.transition(&FloorEvent::FirstTtsChunk, 105.5, None).unwrap();
        }
        let (st, body) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "reasoner_update",
                "job_id": "job_speak",
                "topic_epoch": 1,
                "summary": "ready during speak",
                "facts": ["fact2"],
                "timestamp": 106.0
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["decision"], "queued");
        assert_eq!(body["floor_state"], "speaking");

        // 5. reasoner_update returns "speak_now" in active_window and transitions to thinking.
        {
            let mut rt = state.continuous_voice.lock().await;
            rt.fsm.transition(&FloorEvent::PlaybackFinished, 107.0, None).unwrap();
        }
        let (st, body) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "reasoner_update",
                "job_id": "job_now",
                "topic_epoch": 1,
                "summary": "answer ready",
                "facts": ["fact3"],
                "timestamp": 108.0
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["decision"], "speak_now");
        assert_eq!(body["floor_state"], "thinking");
        assert_eq!(body["assistant_state"], "processing");

        // 6. window_timeout transitions active_window -> dormant.
        {
            let mut rt = state.continuous_voice.lock().await;
            rt.fsm.transition(&FloorEvent::FirstTtsChunk, 108.5, None).unwrap();
            rt.fsm.transition(&FloorEvent::PlaybackFinished, 109.0, None).unwrap();
        }
        let (st, body) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "window_timeout",
                "timestamp": 122.0,
                "turn_id": null
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["kind"], "window_timeout");
        assert!(body["decision"].is_null());
        assert_eq!(body["floor_state"], "dormant");
        assert_eq!(body["assistant_state"], "idle");
        assert_eq!(state.hub.read().await.assistant_state, AssistantState::Idle);
        // Drain the two expected transitions (active_window -> thinking -> dormant).
        let _ = ws_rx.try_recv().unwrap();
        let _ = ws_rx.try_recv().unwrap();

        // 7. cancel_generation while already dormant must not truncate or broadcast.
        let (st, _) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "playback_cursor",
                "timestamp": 123.0,
                "turn_id": "turn_001",
                "played_chars": 5,
                "total_chars": 34,
                "text_prefix": "Stale"
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let (st, body) = post_json(
            &app,
            "/api/voice/control",
            json!({
                "kind": "cancel_generation",
                "timestamp": 123.1,
                "reason": "barge_in",
                "turn_id": null
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["floor_state"], "dormant");
        assert!(state.continuous_voice.lock().await.last_cursor.is_none());
        assert!(ws_rx.try_recv().is_err());
        {
            let hub = state.hub.read().await;
            let last_assistant = hub
                .conversation
                .iter()
                .rev()
                .find(|t| t.role == "assistant")
                .unwrap();
            assert_eq!(last_assistant.text, "The living room [interrupted]");
        }
        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn voice_event_no_reply_preserves_active_window_and_interrupted_text_truncates() {
        use deck_core::{FloorEvent, FloorState};

        let (state, app) = test_state_and_app();
        state
            .push_turn("assistant", "Full original answer text.".into(), "harness")
            .await;

        // Put FSM in active_window with a deadline and followup_until_unix set.
        let deadline = unix_now_f64() + 12.0;
        let followup = unix_now() + 12;
        {
            let mut rt = state.continuous_voice.lock().await;
            rt.fsm.state = FloorState::ActiveWindow;
            rt.fsm.active_window_deadline = Some(deadline);
            state.hub.write().await.followup_until_unix = Some(followup);
        }

        let (st, body) = post_json(
            &app,
            "/api/voice/event",
            json!({
                "event": "finish",
                "no_reply": true,
                "floor_state": "active_window"
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["ok"], true);
        assert_eq!(body["assistant_state"], "idle");
        {
            let rt = state.continuous_voice.lock().await;
            assert_eq!(rt.fsm.state, FloorState::ActiveWindow);
            assert_eq!(rt.fsm.active_window_deadline, Some(deadline));
        }
        assert_eq!(state.hub.read().await.followup_until_unix, Some(followup));

        // Transition to speaking and send barge_in with interrupted_text.
        {
            let mut rt = state.continuous_voice.lock().await;
            rt.fsm.transition(&FloorEvent::SpeechOnset, unix_now_f64(), None).unwrap();
            rt.fsm.transition(&FloorEvent::EndOfTurn, unix_now_f64(), None).unwrap();
            rt.fsm.transition(&FloorEvent::FirstTtsChunk, unix_now_f64(), None).unwrap();
            rt.last_cursor = Some(deck_core::CursorSnapshot {
                timestamp: unix_now_f64(),
                turn_id: "turn_001".into(),
                played_chars: 5,
                total_chars: 10,
                text_prefix: "Full ".into(),
            });
            rt.last_barge_in_suspect_ts = Some(unix_now_f64());
        }
        let (st, body) = post_json(
            &app,
            "/api/voice/event",
            json!({
                "event": "barge_in",
                "interrupted_text": "Full original [interrupted]"
            }),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["ok"], true);
        assert_eq!(body["assistant_state"], "listening");
        assert_eq!(state.hub.read().await.assistant_state, AssistantState::Listening);
        {
            let rt = state.continuous_voice.lock().await;
            assert_eq!(rt.fsm.state, FloorState::Listening);
            assert!(rt.last_cursor.is_none());
            assert!(rt.last_barge_in_suspect_ts.is_none());
        }
        {
            let hub = state.hub.read().await;
            let last_assistant = hub
                .conversation
                .iter()
                .rev()
                .find(|t| t.role == "assistant")
                .unwrap();
            assert_eq!(last_assistant.text, "Full original [interrupted]");
        }

        // Error event resets FSM to dormant while keeping assistant_state = error.
        let (st, body) = post_json(&app, "/api/voice/event", json!({ "event": "error" })).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["assistant_state"], "error");
        assert_eq!(state.hub.read().await.assistant_state, AssistantState::Error);
        assert_eq!(state.continuous_voice.lock().await.fsm.state, FloorState::Dormant);
        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn ws_initial_sync_includes_floor_state_after_audio_settings() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let (state, app) = test_state_and_app();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = format!(
            "GET /ws HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await.unwrap();
        let mut resp_buf = Vec::new();
        let mut byte = [0u8; 1];
        while !resp_buf.ends_with(b"\r\n\r\n") {
            stream.read_exact(&mut byte).await.unwrap();
            resp_buf.push(byte[0]);
        }

        let msg1 = read_ws_text_frame(&mut stream).await;
        let msg2 = read_ws_text_frame(&mut stream).await;
        let msg3 = read_ws_text_frame(&mut stream).await;
        let msg4 = read_ws_text_frame(&mut stream).await;
        assert_eq!(msg1["type"], "snapshot");
        assert_eq!(msg2["type"], "vad_config");
        assert_eq!(msg3["type"], "audio_settings");
        assert_eq!(msg4["type"], "floor_state");
        assert_eq!(msg4["floor_state"], "dormant");
        assert_eq!(msg4["assistant_state"], "idle");
        assert_eq!(msg4["topic_epoch"], 0);

        drop(stream);
        server.abort();
        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn voice_hs_status_endpoint_returns_non_secret_config_and_records() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        let state_mut = Arc::get_mut(&mut state).unwrap();
        state_mut.ui_state_path = None;
        state_mut.hs_services = Arc::new(crate::hs_services::HsServicesClient::new(
            crate::hs_services::HsConfig {
                api_key: Some("super-secret-token".into()),
                ..crate::hs_services::HsConfig::default()
            },
        ));
        let app = build_router(state.clone());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/voice/hs/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let raw = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(
            !raw.contains("super-secret-token"),
            "api_key must never appear in /api/voice/hs/status response"
        );
        let body: Value = serde_json::from_str(&raw).unwrap();
        assert!(body["config"].is_object());
        assert!(body["config"].get("api_key").is_none());
        assert_eq!(body["config"]["api_key_configured"], true);
        assert_eq!(body["config"]["decide_model"], "hs-decide-1-flash");
        assert!(body["config"]["retain_threshold"].is_number());
        assert_eq!(body["config"]["embed_timeout_ms"], 200);
        assert_eq!(body["config"]["rerank_timeout_ms"], 250);
        assert_eq!(body["config"]["decide_timeout_ms"], 5000);
        assert!(body["last_retain_hygiene"].is_null());
        assert!(body["last_reasoner_triage"].is_null());
        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn voice_event_done_and_control_reasoner_update_dispatch_hs_decide() {
        use axum::routing::post;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::net::TcpListener;

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_srv = Arc::clone(&calls);
        let mock_app = Router::new().route(
            "/v1/systemone",
            post(move |Json(body): Json<Value>| {
                let calls = Arc::clone(&calls_srv);
                async move {
                    calls.fetch_add(1, Ordering::Relaxed);
                    let questions = body["questions"].as_object().unwrap();
                    let mut answers = serde_json::Map::new();
                    if questions.contains_key("worth_remembering") {
                        answers.insert(
                            "worth_remembering".into(),
                            json!({ "type": "noul", "noul": 0.91 }),
                        );
                    }
                    if questions.contains_key("bank_scope") {
                        answers.insert(
                            "bank_scope".into(),
                            json!({ "type": "choice", "choice": "personal", "confidence": 0.88 }),
                        );
                    }
                    if questions.contains_key("delivery") {
                        answers.insert(
                            "delivery".into(),
                            json!({ "type": "choice", "choice": "speak_now", "confidence": 0.95 }),
                        );
                    }
                    if questions.contains_key("urgency") {
                        answers.insert(
                            "urgency".into(),
                            json!({ "type": "score", "score": 2.1, "confidence": 0.82 }),
                        );
                    }
                    Json(json!({
                        "model": "hs-decide-1-flash",
                        "answers": answers
                    }))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        let state_mut = Arc::get_mut(&mut state).unwrap();
        state_mut.ui_state_path = None;
        state_mut.hs_services = Arc::new(crate::hs_services::HsServicesClient::new(
            crate::hs_services::HsConfig {
                decide_url: Some(format!("http://{addr}")),
                api_key: Some("secret-integration-key".into()),
                ..crate::hs_services::HsConfig::default()
            },
        ));
        let app = build_router(state.clone());

        // 1. Seed a user turn and POST /api/voice/event with event=done
        state
            .push_turn("user", "Remind me I prefer dark mode".into(), "voice")
            .await;
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/event")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "event": "done", "text": "Noted, dark mode preference saved." })
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        // Wait for background retain hygiene task
        let mut status_val = Value::Null;
        for _ in 0..50 {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/api/voice/hs/status")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            status_val = json_body(resp).await;
            if !status_val["last_retain_hygiene"].is_null() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(status_val["last_retain_hygiene"]["should_retain"], true);
        assert_eq!(status_val["last_retain_hygiene"]["bank_scope"], "personal");
        let calls_after_done = calls.load(Ordering::Relaxed);
        assert_eq!(calls_after_done, 1);

        // 2. Discarded reasoner_update (stale topic_epoch) must NOT call hs-decide
        {
            let mut rt = state.continuous_voice.lock().await;
            rt.fsm.state = deck_core::FloorState::ActiveWindow;
            rt.fsm.topic_epoch = 5;
            rt.belief.topic_epoch = 5;
        }
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/control")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "kind": "reasoner_update",
                            "job_id": "job-stale",
                            "topic_epoch": 2,
                            "summary": "old answer",
                            "facts": [],
                            "timestamp": unix_now_f64()
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let ctrl_discarded = json_body(resp).await;
        assert_eq!(ctrl_discarded["decision"], "discarded");
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(calls.load(Ordering::Relaxed), calls_after_done);

        // 3. Non-discarded reasoner_update from ActiveWindow transitions to Thinking,
        //    but must pass pre-transition floor_state (ActiveWindow) to triage!
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/control")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "kind": "reasoner_update",
                            "job_id": "job-fresh",
                            "topic_epoch": 5,
                            "summary": "fresh answer",
                            "facts": ["fact one"],
                            "timestamp": unix_now_f64()
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let ctrl_fresh = json_body(resp).await;
        assert_eq!(ctrl_fresh["decision"], "speak_now");
        assert_eq!(ctrl_fresh["decision_floor_state"], "active_window");
        assert_eq!(ctrl_fresh["floor_state"], "thinking");

        let mut status_after = Value::Null;
        for _ in 0..50 {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/api/voice/hs/status")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            status_after = json_body(resp).await;
            if !status_after["last_reasoner_triage"].is_null() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(status_after["last_reasoner_triage"]["job_id"], "job-fresh");
        assert_eq!(
            status_after["last_reasoner_triage"]["floor_state"],
            "active_window"
        );
        assert_eq!(
            status_after["last_reasoner_triage"]["delivery"],
            "speak_now"
        );
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn voice_feedback_settings_and_event_broadcasts() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let mut ws_rx = state.ws_tx.subscribe();
        let app = build_router(Arc::clone(&state));

        // 1. GET defaults
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/voice/feedback/settings")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let initial = json_body(resp).await;
        assert_eq!(initial["config"]["enabled"], true);
        assert_eq!(initial["config"]["initial_delay_ms"], 2500);
        assert_eq!(initial["config"]["local_llm_api_key_configured"], false);

        // 2. POST patch clamps values and hides secret key
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/feedback/settings")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "initial_delay_ms": 100,
                            "backoff_multiplier": 99.0,
                            "max_delay_ms": 100000,
                            "max_reminders": 50,
                            "local_llm_url": "http://127.0.0.1:11434/",
                            "local_llm_api_key": "top-secret-key"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let updated = json_body(resp).await;
        assert_eq!(updated["config"]["initial_delay_ms"], 500);
        assert_eq!(updated["config"]["backoff_multiplier"], 5.0);
        assert_eq!(updated["config"]["max_delay_ms"], 60000);
        assert_eq!(updated["config"]["max_reminders"], 12);
        assert_eq!(
            updated["config"]["local_llm_url"],
            "http://127.0.0.1:11434"
        );
        assert_eq!(updated["config"]["local_llm_api_key_configured"], true);
        assert!(
            !updated.to_string().contains("top-secret-key"),
            "secret must never leak in HTTP response"
        );

        // 3. wake emits listening, cancel emits cleared
        let (st, _) = post_json(&app, "/api/voice/event", json!({ "event": "wake" })).await;
        assert_eq!(st, StatusCode::OK);
        let mut saw_listening = false;
        while let Ok(msg) = ws_rx.try_recv() {
            if let WsMessage::VoiceFeedback { stage, cue, .. } = msg {
                if stage == "listening" {
                    saw_listening = true;
                    assert_eq!(cue.as_deref(), Some("listening"));
                }
            }
        }
        assert!(saw_listening, "expected VoiceFeedback listening on wake");

        let (st, _) = post_json(&app, "/api/voice/event", json!({ "event": "cancel" })).await;
        assert_eq!(st, StatusCode::OK);
        let mut saw_cleared = false;
        while let Ok(msg) = ws_rx.try_recv() {
            if let WsMessage::VoiceFeedback { stage, .. } = msg {
                if stage == "cleared" {
                    saw_cleared = true;
                }
            }
        }
        assert!(saw_cleared, "expected VoiceFeedback cleared on cancel");

        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn voice_turn_emits_feedback_and_triggers_retain_hygiene() {
        use axum::routing::post;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::net::TcpListener;

        let calls = Arc::new(AtomicUsize::new(0));
        let calls_srv = Arc::clone(&calls);
        let mock_app = Router::new().route(
            "/v1/systemone",
            post(move |Json(body): Json<Value>| {
                let calls = Arc::clone(&calls_srv);
                async move {
                    calls.fetch_add(1, Ordering::Relaxed);
                    let questions = body["questions"].as_object().unwrap();
                    let mut answers = serde_json::Map::new();
                    if questions.contains_key("worth_remembering") {
                        answers.insert(
                            "worth_remembering".into(),
                            json!({ "type": "noul", "noul": 0.91 }),
                        );
                    }
                    if questions.contains_key("bank_scope") {
                        answers.insert(
                            "bank_scope".into(),
                            json!({ "type": "choice", "choice": "personal", "confidence": 0.88 }),
                        );
                    }
                    Json(json!({
                        "model": "hs-decide-1-flash",
                        "answers": answers
                    }))
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let harness = build_harness(&cfg.harness).unwrap();
        let mut state = AppState::new(&cfg, harness, false);
        let state_mut = Arc::get_mut(&mut state).unwrap();
        state_mut.ui_state_path = None;
        state_mut.hs_services = Arc::new(crate::hs_services::HsServicesClient::new(
            crate::hs_services::HsConfig {
                decide_url: Some(format!("http://{addr}")),
                decide_timeout_ms: 1000,
                ..crate::hs_services::HsConfig::default()
            },
        ));
        let app = build_router(Arc::clone(&state));
        let mut ws_rx = state.ws_tx.subscribe();

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/turn")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "text": "hello assistant",
                            "source": "voice"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sse_text = String::from_utf8(body_bytes.to_vec()).unwrap();
        assert!(
            sse_text.contains("event: feedback") && sse_text.contains("\"stage\":\"thinking\""),
            "expected SSE feedback thinking event, got: {sse_text}"
        );
        assert!(
            sse_text.contains("\"handled_locally\":false"),
            "handled_locally must stay false, got: {sse_text}"
        );

        let mut saw_thinking = false;
        let mut saw_cleared = false;
        for _ in 0..20 {
            while let Ok(msg) = ws_rx.try_recv() {
                if let WsMessage::VoiceFeedback { stage, .. } = msg {
                    if stage == "thinking" {
                        saw_thinking = true;
                    } else if stage == "cleared" {
                        saw_cleared = true;
                    }
                }
            }
            if saw_thinking && saw_cleared {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(saw_thinking, "expected WS VoiceFeedback thinking");
        assert!(saw_cleared, "expected WS VoiceFeedback cleared");

        let mut hygiene_seen = false;
        for _ in 0..50 {
            let status = state.hs_services.status().await;
            if status.last_retain_hygiene.is_some() {
                hygiene_seen = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            hygiene_seen,
            "expected post_voice_turn to trigger last_retain_hygiene"
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    struct DelayedDeltaHarness {
        first_delay: Duration,
        tail_delay: Duration,
    }

    #[async_trait::async_trait]
    impl deck_harness::AgentHarness for DelayedDeltaHarness {
        async fn send_turn(
            &self,
            _prompt: &str,
        ) -> Result<mpsc::Receiver<HarnessEvent>, deck_harness::HarnessError> {
            let (tx, rx) = mpsc::channel(8);
            let first_delay = self.first_delay;
            let tail_delay = self.tail_delay;
            tokio::spawn(async move {
                tokio::time::sleep(first_delay).await;
                let _ = tx.send(HarnessEvent::Delta("Ready now.".into())).await;
                tokio::time::sleep(tail_delay).await;
                let _ = tx.send(HarnessEvent::Done).await;
            });
            Ok(rx)
        }
    }

    #[tokio::test]
    async fn voice_turn_emits_waiting_and_cancels_on_done() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let harness = Box::new(DelayedDeltaHarness {
            first_delay: Duration::from_millis(650),
            tail_delay: Duration::from_millis(650),
        });
        let mut state = AppState::new(&cfg, harness, false);
        let state_mut = Arc::get_mut(&mut state).unwrap();
        state_mut.ui_state_path = None;
        state_mut.voice_feedback = Arc::new(crate::voice_feedback::VoiceFeedbackRuntime::new(
            crate::voice_feedback::VoiceFeedbackConfig {
                enabled: true,
                initial_delay_ms: 500,
                backoff_multiplier: 1.0,
                max_delay_ms: 500,
                max_reminders: 3,
                cue_sound_enabled: true,
                use_local_llm: false,
                ..crate::voice_feedback::VoiceFeedbackConfig::default()
            },
        ));
        let app = build_router(Arc::clone(&state));
        let mut ws_rx = state.ws_tx.subscribe();

        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/turn")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "text": "check the slow task",
                            "source": "voice"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sse_text = String::from_utf8(body_bytes.to_vec()).unwrap();

        let sse_waiting_count = sse_text.matches("\"stage\":\"waiting\"").count();
        assert_eq!(
            sse_waiting_count, 2,
            "expected waiting feedback to remain active until Done (2 events over ~1300ms), got: {sse_text}"
        );
        assert!(
            sse_text.contains("event: feedback") && sse_text.contains("\"stage\":\"thinking\""),
            "expected SSE feedback thinking event, got: {sse_text}"
        );

        let mut ws_waiting_count = 0usize;
        let mut ws_saw_cleared = false;
        for _ in 0..20 {
            while let Ok(msg) = ws_rx.try_recv() {
                if let WsMessage::VoiceFeedback { stage, .. } = msg {
                    if stage == "waiting" {
                        ws_waiting_count += 1;
                    } else if stage == "cleared" {
                        ws_saw_cleared = true;
                    }
                }
            }
            if ws_waiting_count >= 2 && ws_saw_cleared {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            ws_waiting_count, 2,
            "expected 2 WS VoiceFeedback waiting events before Done"
        );
        assert!(ws_saw_cleared, "expected WS VoiceFeedback cleared event");

        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    struct ThinkingSegmentBoundaryHarness;

    #[async_trait::async_trait]
    impl deck_harness::AgentHarness for ThinkingSegmentBoundaryHarness {
        async fn send_turn(
            &self,
            _prompt: &str,
        ) -> Result<mpsc::Receiver<HarnessEvent>, deck_harness::HarnessError> {
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                let _ = tx
                    .send(HarnessEvent::Delta("[thinking] Checking logs...".into()))
                    .await;
                let _ = tx.send(HarnessEvent::SegmentBoundary).await;
                let _ = tx
                    .send(HarnessEvent::ToolCall {
                        name: "lookup".into(),
                        args: json!({ "id": 1 }),
                    })
                    .await;
                tokio::time::sleep(Duration::from_millis(650)).await;
                let _ = tx
                    .send(HarnessEvent::Delta(
                        "[thinking] Everything is healthy.".into(),
                    ))
                    .await;
                let _ = tx.send(HarnessEvent::Done).await;
            });
            Ok(rx)
        }
    }

    #[tokio::test]
    async fn voice_turn_discards_interim_thinking_segment_and_keeps_feedback_until_done() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let harness = Box::new(ThinkingSegmentBoundaryHarness);
        let mut state = AppState::new(&cfg, harness, false);
        let state_mut = Arc::get_mut(&mut state).unwrap();
        state_mut.ui_state_path = None;
        state_mut.voice_feedback = Arc::new(crate::voice_feedback::VoiceFeedbackRuntime::new(
            crate::voice_feedback::VoiceFeedbackConfig {
                enabled: true,
                initial_delay_ms: 400,
                backoff_multiplier: 1.0,
                max_delay_ms: 400,
                max_reminders: 3,
                cue_sound_enabled: true,
                use_local_llm: false,
                ..crate::voice_feedback::VoiceFeedbackConfig::default()
            },
        ));
        let app = build_router(Arc::clone(&state));

        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/turn")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "text": "check logs",
                            "source": "voice"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sse_text = String::from_utf8(body_bytes.to_vec()).unwrap();

        assert!(
            !sse_text.contains("Checking logs"),
            "interim segment leaked into SSE: {sse_text}"
        );
        assert!(
            sse_text.contains("Everything is healthy."),
            "expected final spoken reply in SSE: {sse_text}"
        );
        assert!(
            sse_text.contains("\"emotion\":\"thinking\""),
            "expected thinking emotion event in SSE: {sse_text}"
        );
        assert!(
            sse_text.contains("\"stage\":\"waiting\""),
            "expected waiting feedback not to be cancelled until Done: {sse_text}"
        );
        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    struct NeutralInterimThenHappyFinalHarness;

    #[async_trait::async_trait]
    impl deck_harness::AgentHarness for NeutralInterimThenHappyFinalHarness {
        async fn send_turn(
            &self,
            _prompt: &str,
        ) -> Result<mpsc::Receiver<HarnessEvent>, deck_harness::HarnessError> {
            let (tx, rx) = mpsc::channel(16);
            tokio::spawn(async move {
                let _ = tx
                    .send(HarnessEvent::Delta("[neutral] Looking up news...".into()))
                    .await;
                let _ = tx
                    .send(HarnessEvent::ToolCall {
                        name: "search".into(),
                        args: json!({ "q": "news" }),
                    })
                    .await;
                let _ = tx
                    .send(HarnessEvent::Delta("[happy] Here is the news.".into()))
                    .await;
                let _ = tx.send(HarnessEvent::Done).await;
            });
            Ok(rx)
        }
    }

    #[tokio::test]
    async fn voice_turn_discards_non_thinking_interim_segment_before_tool_call() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let harness = Box::new(NeutralInterimThenHappyFinalHarness);
        let mut state = AppState::new(&cfg, harness, false);
        let state_mut = Arc::get_mut(&mut state).unwrap();
        state_mut.ui_state_path = None;
        let app = build_router(Arc::clone(&state));

        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/turn")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "text": "whats the news",
                            "source": "voice"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sse_text = String::from_utf8(body_bytes.to_vec()).unwrap();

        assert!(
            !sse_text.contains("Looking up news"),
            "neutral interim segment leaked into SSE: {sse_text}"
        );
        assert!(
            sse_text.contains("event: delta")
                && sse_text.contains("Here is the news."),
            "expected final reply delta in SSE: {sse_text}"
        );
        assert!(
            sse_text.contains("\"emotion\":\"neutral\""),
            "expected neutral emotion event in SSE: {sse_text}"
        );
        assert!(
            sse_text.contains("\"emotion\":\"happy\""),
            "expected happy emotion event in SSE: {sse_text}"
        );
        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    struct ApprovalMockHarness {
        events: Vec<HarnessEvent>,
        acked: Arc<tokio::sync::Mutex<Vec<(String, String)>>>,
        responded: Arc<tokio::sync::Mutex<Vec<(String, String, String, Option<String>)>>>,
        respond_ok: bool,
    }

    #[async_trait::async_trait]
    impl deck_harness::AgentHarness for ApprovalMockHarness {
        async fn send_turn(
            &self,
            _prompt: &str,
        ) -> Result<mpsc::Receiver<HarnessEvent>, deck_harness::HarnessError> {
            let (tx, rx) = mpsc::channel(16);
            let events = self.events.clone();
            tokio::spawn(async move {
                for ev in events {
                    let _ = tx.send(ev).await;
                }
            });
            Ok(rx)
        }

        async fn ack_approval(
            &self,
            session_id: &str,
            request_id: &str,
        ) -> Result<bool, deck_harness::HarnessError> {
            self.acked
                .lock()
                .await
                .push((session_id.to_string(), request_id.to_string()));
            Ok(true)
        }

        async fn respond_approval(
            &self,
            session_id: &str,
            request_id: &str,
            choice: &str,
            reason: Option<&str>,
        ) -> Result<usize, deck_harness::HarnessError> {
            self.responded.lock().await.push((
                session_id.to_string(),
                request_id.to_string(),
                choice.to_string(),
                reason.map(String::from),
            ));
            if self.respond_ok {
                Ok(1)
            } else {
                Err(deck_harness::HarnessError::Protocol("boom".into()))
            }
        }
    }

    fn sample_approval_request(request_id: &str) -> deck_harness::ApprovalRequest {
        deck_harness::ApprovalRequest {
            request_id: request_id.into(),
            session_id: "sid-approval".into(),
            command: "systemctl --user restart pipewire".into(),
            description: "Restart PipeWire".into(),
            choices: vec!["once".into(), "deny".into()],
            tool_name: Some("terminal".into()),
            kind: Some("command".into()),
            risk: Some("medium".into()),
            smart_denied: false,
        }
    }

    #[tokio::test]
    async fn voice_turn_approval_request_populates_api_and_emits_ws_and_sse() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let acked = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let responded = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let harness = Box::new(ApprovalMockHarness {
            events: vec![
                HarnessEvent::ApprovalRequest(sample_approval_request("req-1")),
                HarnessEvent::Done,
            ],
            acked: Arc::clone(&acked),
            responded,
            respond_ok: true,
        });
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(Arc::clone(&state));
        let mut ws_rx = state.ws_tx.subscribe();

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/turn")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "text": "restart audio" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sse = String::from_utf8(body.to_vec()).unwrap();
        assert!(
            sse.contains("event: approval") && sse.contains("\"request_id\":\"req-1\""),
            "expected SSE approval event, got: {sse}"
        );

        let get_resp = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/api/approvals")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(get_resp.status(), StatusCode::OK);
        let get_json: Value =
            serde_json::from_slice(&axum::body::to_bytes(get_resp.into_body(), 65536).await.unwrap())
                .unwrap();
        assert_eq!(get_json["pending"].as_array().unwrap().len(), 1);
        assert_eq!(get_json["pending"][0]["request_id"], "req-1");
        assert_eq!(get_json["pending"][0]["session_id"], "sid-approval");

        let mut saw_ws_approval = false;
        while let Ok(msg) = ws_rx.try_recv() {
            if let WsMessage::ApprovalRequest { approval } = msg {
                assert_eq!(approval.request_id, "req-1");
                saw_ws_approval = true;
            }
        }
        assert!(saw_ws_approval, "expected WS ApprovalRequest broadcast");

        // Wait briefly for the spawned best-effort ack_approval task.
        for _ in 0..20 {
            if !acked.lock().await.is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(
            *acked.lock().await,
            vec![("sid-approval".into(), "req-1".into())]
        );

        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn approval_respond_validates_and_resolves_pending_request() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let responded = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let harness = Box::new(ApprovalMockHarness {
            events: Vec::new(),
            acked: Arc::new(tokio::sync::Mutex::new(Vec::new())),
            responded: Arc::clone(&responded),
            respond_ok: true,
        });
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        state
            .upsert_pending_approval(PendingApproval::from_request(
                sample_approval_request("req-2"),
                unix_now_f64(),
            ))
            .await;
        let app = build_router(Arc::clone(&state));
        let mut ws_rx = state.ws_tx.subscribe();

        // Invalid choice -> 400
        let bad_choice = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/approvals/respond")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "request_id": "req-2", "choice": "yolo" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_choice.status(), StatusCode::BAD_REQUEST);

        // Valid global choice but not allowed by req-2's choices -> 400
        let disallowed = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/approvals/respond")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "request_id": "req-2", "choice": "always" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(disallowed.status(), StatusCode::BAD_REQUEST);

        // Unknown request_id without session_id -> 404
        let missing = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/approvals/respond")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "request_id": "req-missing", "choice": "once" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        // Valid choice -> 200, removes pending, broadcasts ApprovalResolved
        let ok_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/approvals/respond")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "request_id": "req-2",
                            "choice": "once",
                            "reason": "user approved"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let ok_json: Value =
            serde_json::from_slice(&axum::body::to_bytes(ok_resp.into_body(), 65536).await.unwrap())
                .unwrap();
        assert_eq!(ok_json["ok"], true);
        assert_eq!(ok_json["request_id"], "req-2");
        assert_eq!(ok_json["choice"], "once");
        assert_eq!(ok_json["resolved"], 1);
        assert!(state.pending_approvals.read().await.is_empty());
        assert_eq!(
            *responded.lock().await,
            vec![(
                "sid-approval".into(),
                "req-2".into(),
                "once".into(),
                Some("user approved".into()),
            )]
        );

        let mut saw_resolved = false;
        while let Ok(msg) = ws_rx.try_recv() {
            if let WsMessage::ApprovalResolved {
                request_id,
                choice,
                resolved,
            } = msg
            {
                assert_eq!(request_id, "req-2");
                assert_eq!(choice.as_deref(), Some("once"));
                assert_eq!(resolved, 1);
                saw_resolved = true;
            }
        }
        assert!(saw_resolved, "expected WS ApprovalResolved broadcast");

        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn voice_turn_approval_cancelled_clears_pending_and_broadcasts_resolved() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let harness = Box::new(ApprovalMockHarness {
            events: vec![
                HarnessEvent::ApprovalRequest(sample_approval_request("req-cancel")),
                HarnessEvent::ApprovalCancelled {
                    request_id: "req-cancel".into(),
                },
                HarnessEvent::Done,
            ],
            acked: Arc::new(tokio::sync::Mutex::new(Vec::new())),
            responded: Arc::new(tokio::sync::Mutex::new(Vec::new())),
            respond_ok: true,
        });
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(Arc::clone(&state));
        let mut ws_rx = state.ws_tx.subscribe();

        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/turn")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "text": "cancel test" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let sse = String::from_utf8(body.to_vec()).unwrap();
        assert!(
            sse.contains("event: approval_cancelled") && sse.contains("req-cancel"),
            "expected SSE approval_cancelled event, got: {sse}"
        );
        assert!(state.pending_approvals.read().await.is_empty());

        let mut saw_resolved = false;
        while let Ok(msg) = ws_rx.try_recv() {
            if let WsMessage::ApprovalResolved {
                request_id,
                choice,
                resolved,
            } = msg
            {
                assert_eq!(request_id, "req-cancel");
                assert_eq!(choice, None);
                assert_eq!(resolved, 0);
                saw_resolved = true;
            }
        }
        assert!(saw_resolved, "expected WS ApprovalResolved broadcast");

        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn approval_respond_returns_502_and_preserves_pending_on_harness_error() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let harness = Box::new(ApprovalMockHarness {
            events: Vec::new(),
            acked: Arc::new(tokio::sync::Mutex::new(Vec::new())),
            responded: Arc::new(tokio::sync::Mutex::new(Vec::new())),
            respond_ok: false,
        });
        let mut state = AppState::new(&cfg, harness, false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        state
            .upsert_pending_approval(PendingApproval::from_request(
                sample_approval_request("req-err"),
                unix_now_f64(),
            ))
            .await;
        let app = build_router(Arc::clone(&state));

        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/approvals/respond")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "request_id": "req-err", "choice": "once" }).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        let pending = state.pending_approvals.read().await;
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].request_id, "req-err");
        drop(pending);

        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn plans_full_review_loop_and_ws_events() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let mut state = AppState::new(&cfg, Box::new(ChunkedMockHarness), false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(Arc::clone(&state));
        let mut ws_rx = state.ws_tx.subscribe();

        // 1. POST /api/plans -> 201 + WS PlanUpdated
        let create_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/plans")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "title": "Refactor audio pipeline",
                            "summary": "Split capture and VAD into clean stages.",
                            "body_markdown": "## Steps\n1. Extract capture",
                            "steps": [{ "title": "Extract capture", "detail": "Move ring buffer" }]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(create_resp.status(), StatusCode::CREATED);
        let create_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(create_resp.into_body(), 65536)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(create_json["ok"], true);
        let plan_id = create_json["plan"]["id"].as_str().unwrap().to_string();
        assert_eq!(create_json["plan"]["version"], 1);
        assert_eq!(create_json["plan"]["status"], "awaiting_review");
        assert!(matches!(
            ws_rx.try_recv().unwrap(),
            WsMessage::PlanUpdated { ref plan } if plan.id == plan_id && plan.version == 1
        ));

        // 2. GET /api/plans
        let list_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/api/plans")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(list_resp.status(), StatusCode::OK);
        let list_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(list_resp.into_body(), 65536)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(list_json["active_plan"]["id"], plan_id);
        assert_eq!(list_json["plans"].as_array().unwrap().len(), 1);

        // 3. POST /api/plans/:id/decision (edit)
        let edit_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/plans/{plan_id}/decision"))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "action": "edit", "note": "Keep backwards compatibility" })
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(edit_resp.status(), StatusCode::OK);
        let edit_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(edit_resp.into_body(), 65536)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(edit_json["plan"]["status"], "edit_requested");
        assert_eq!(
            edit_json["plan"]["feedback_history"][0]["note"],
            "Keep backwards compatibility"
        );
        assert!(matches!(
            ws_rx.try_recv().unwrap(),
            WsMessage::PlanUpdated { ref plan } if plan.id == plan_id
        ));

        // 4. POST /api/plans/:id (revise) -> version 2, awaiting_review
        let revise_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/plans/{plan_id}"))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({ "body_markdown": "## Steps\n1. Extract capture (compat)" })
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(revise_resp.status(), StatusCode::OK);
        let revise_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(revise_resp.into_body(), 65536)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(revise_json["plan"]["version"], 2);
        assert_eq!(revise_json["plan"]["status"], "awaiting_review");
        assert!(matches!(
            ws_rx.try_recv().unwrap(),
            WsMessage::PlanUpdated { ref plan } if plan.id == plan_id && plan.version == 2
        ));

        // 5. POST /api/plans/:id/decision (approve)
        let approve_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/plans/{plan_id}/decision"))
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "action": "approve" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(approve_resp.status(), StatusCode::OK);
        let approve_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(approve_resp.into_body(), 65536)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(approve_json["plan"]["status"], "approved");
        assert!(matches!(
            ws_rx.try_recv().unwrap(),
            WsMessage::PlanUpdated { ref plan } if plan.id == plan_id
        ));

        // 6. POST /api/plans/:id/decision (dismiss) -> active_plan null + WS PlanCleared
        let dismiss_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/plans/{plan_id}/decision"))
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "action": "dismiss" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(dismiss_resp.status(), StatusCode::OK);
        let dismiss_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(dismiss_resp.into_body(), 65536)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(dismiss_json["plan"]["status"], "dismissed");
        assert!(matches!(
            ws_rx.try_recv().unwrap(),
            WsMessage::PlanUpdated { ref plan } if plan.id == plan_id
        ));
        assert!(matches!(
            ws_rx.try_recv().unwrap(),
            WsMessage::PlanCleared { plan_id: ref cleared } if cleared == &plan_id
        ));

        let final_list_resp = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/api/plans")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let final_list_json: Value = serde_json::from_slice(
            &axum::body::to_bytes(final_list_resp.into_body(), 65536)
                .await
                .unwrap(),
        )
        .unwrap();
        assert!(final_list_json["active_plan"].is_null());

        let _ = std::fs::remove_file(&state.audio_settings_path);
    }

    #[tokio::test]
    async fn plans_error_cases_return_400_and_404() {
        let mut cfg = AppConfig::default();
        cfg.web.ui_dir = Some("/nonexistent/deck-assistant-ui-test-dir".into());
        let mut state = AppState::new(&cfg, Box::new(ChunkedMockHarness), false);
        Arc::get_mut(&mut state).unwrap().ui_state_path = None;
        let app = build_router(Arc::clone(&state));

        // 400 invalid action
        let bad_action = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/plans/plan-1/decision")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "action": "ship_it" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_action.status(), StatusCode::BAD_REQUEST);

        // 404 unknown plan GET / revise / decision
        let missing_get = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/api/plans/does-not-exist")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing_get.status(), StatusCode::NOT_FOUND);

        let missing_revise = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/plans/does-not-exist")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "summary": "nope" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing_revise.status(), StatusCode::NOT_FOUND);

        let missing_decide = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/plans/does-not-exist/decision")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "action": "approve" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(missing_decide.status(), StatusCode::NOT_FOUND);

        let _ = std::fs::remove_file(&state.audio_settings_path);
    }
}
