use std::collections::BTreeMap;
use std::path::{Path as FsPath, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::{header, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use deck_audio_in::ChimeKind;
use deck_core::{AssistantState, StateEvent, TimerStatus, TrainingStatus, UiSnapshot, API_VERSION};
use deck_harness::HarnessEvent;
use deck_session::{detect_current_session, execute_switch_plan, plan_switch, SessionMode};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tower_http::cors::CorsLayer;

use crate::commands;
use crate::hardware;
use crate::smarthome;
use crate::state::{unix_now, AppState, WsMessage};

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

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/api/health", get(get_health))
        .route("/api/snapshot", get(get_snapshot))
        .route("/ws", get(ws_handler))
        .route("/api/voice/prompt", post(post_voice_prompt))
        .route("/api/voice/wake", post(post_voice_wake))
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
        .fallback(serve_ui_asset)
        .layer(CorsLayer::permissive())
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
        Some("webp") => "image/webp",
        Some("ico") => "image/x-icon",
        Some("woff2") => "font/woff2",
        Some("wasm") => "application/wasm",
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
                if let Ok(msg) = broadcast_msg {
                    if let Ok(text) = serde_json::to_string(&msg) {
                        if sender.send(Message::Text(text)).await.is_err() {
                            break;
                        }
                    }
                }
            }
            _ = tick_interval.tick() => {
                let (rms_db, level, st, health) = {
                    let hub = state.hub.read().await;
                    (
                        hub.audio_rms_db,
                        hub.audio_level,
                        hub.assistant_state,
                        hub.watchdog_health.clone(),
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

    if let Some(reply) = commands::try_handle_local_command(&state, &text).await {
        {
            let mut hub = state.hub.write().await;
            hub.followup_until_unix = Some(unix_now() + 8);
        }
        state.push_turn("assistant", reply.clone(), "local").await;
        state.play_chime(ChimeKind::Done);
        state.speak_text(reply.clone()).await;
        let snap = state.snapshot().await;
        let _ = state.ws_tx.send(WsMessage::Snapshot {
            snapshot: snap.clone(),
        });
        return (
            StatusCode::OK,
            Json(json!({
                "handled_locally": true,
                "reply": reply,
                "snapshot": snap,
            })),
        );
    }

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
                    let mut reply = String::new();
                    let mut err_msg = None;
                    let ack_delay_ms = task_state.tts_cfg.ack_delay_ms.filter(|&ms| ms > 0);
                    let mut got_first_delta = false;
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
                            _ = &mut ack_sleep, if !ack_played && !got_first_delta && ack_delay_ms.is_some() => {
                                ack_played = true;
                                task_state.play_chime(ChimeKind::Wake);
                                continue;
                            }
                        };
                        match ev {
                            HarnessEvent::Delta(chunk) => {
                                got_first_delta = true;
                                if !reply.is_empty()
                                    && !chunk.starts_with(' ')
                                    && !reply.ends_with('\n')
                                {
                                    reply.push('\n');
                                }
                                reply.push_str(&chunk);
                                let _ = task_state.ws_tx.send(WsMessage::HarnessDelta {
                                    turn_id,
                                    delta: chunk,
                                });
                            }
                            HarnessEvent::ToolCall { name, args } => {
                                let snippet = format!("[tool:{name} {args}]");
                                reply.push_str(&snippet);
                                let _ = task_state.ws_tx.send(WsMessage::HarnessDelta {
                                    turn_id,
                                    delta: snippet,
                                });
                            }
                            HarnessEvent::Done => break,
                            HarnessEvent::Error(msg) => {
                                err_msg = Some(msg);
                                break;
                            }
                        }
                    }
                    if let Some(msg) = err_msg {
                        Err(msg)
                    } else {
                        Ok(reply)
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
            Ok(reply) => {
                {
                    let mut hub = task_state.hub.write().await;
                    hub.assistant_state = AssistantState::Idle;
                    hub.followup_until_unix = Some(unix_now() + 8);
                }
                let saved_id = task_state
                    .push_turn("assistant", reply.clone(), "harness")
                    .await;
                let _ = task_state.ws_tx.send(WsMessage::HarnessDone {
                    turn_id: saved_id,
                    reply: reply.clone(),
                });
                task_state.play_chime(ChimeKind::Done);
                task_state.speak_text(reply.clone()).await;
                let snap = task_state.snapshot().await;
                let _ = task_state.ws_tx.send(WsMessage::Snapshot {
                    snapshot: snap.clone(),
                });
                (
                    StatusCode::OK,
                    Json(json!({
                        "handled_locally": false,
                        "reply": reply,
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
    state.speak_text(text).await;
    (StatusCode::OK, Json(json!({ "ok": true })))
}

async fn post_tts_stop(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    state.stop_speaking().await;
    (StatusCode::OK, Json(json!({ "ok": true })))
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
        let state = AppState::new(&cfg, harness, false);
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
    async fn voice_prompt_local_fast_path_and_harness_delegation() {
        let app = test_app();

        let local_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/prompt")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"set a 2 minute timer"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(local_resp.status(), StatusCode::OK);
        let local_body = json_body(local_resp).await;
        assert_eq!(local_body["handled_locally"], true);
        let timers = local_body["snapshot"]["timers"].as_array().unwrap();
        assert_eq!(timers.len(), 1);
        assert_eq!(timers[0]["duration_secs"], 120);

        let harness_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/voice/prompt")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"text":"hello assistant harness"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(harness_resp.status(), StatusCode::OK);
        let harness_body = json_body(harness_resp).await;
        assert_eq!(harness_body["handled_locally"], false);
        assert_eq!(harness_body["reply"], "hello assistant harness");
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
        let state = AppState::new(&cfg, harness, false);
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
            .expect("followup_until_unix should be set after local command");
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
}
