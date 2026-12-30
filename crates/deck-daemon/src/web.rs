use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use deck_audio_in::ChimeKind;
use deck_core::{AssistantState, StateEvent, TimerStatus, UiSnapshot};
use deck_harness::HarnessEvent;
use deck_session::{detect_current_session, execute_switch_plan, plan_switch, SessionMode};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use tower_http::cors::CorsLayer;

use crate::commands;
use crate::hardware;
use crate::smarthome;
use crate::state::{AppState, WsMessage};

const EMBEDDED_UI_HTML: &str = include_str!("../ui/index.html");

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(serve_index))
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
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn serve_index() -> Html<&'static str> {
    Html(EMBEDDED_UI_HTML)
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
        state.push_turn("assistant", reply.clone(), "local").await;
        state.play_chime(ChimeKind::Done);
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

    let result = match state.harness.send_turn(&text).await {
        Ok(mut rx) => {
            let mut reply = String::new();
            let mut err_msg = None;
            while let Some(ev) = rx.recv().await {
                match ev {
                    HarnessEvent::Delta(chunk) => {
                        if !reply.is_empty() && !chunk.starts_with(' ') && !reply.ends_with('\n') {
                            reply.push('\n');
                        }
                        reply.push_str(&chunk);
                        let _ = state.ws_tx.send(WsMessage::HarnessDelta {
                            turn_id,
                            delta: chunk,
                        });
                    }
                    HarnessEvent::ToolCall { name, args } => {
                        let snippet = format!("[tool:{name} {args}]");
                        reply.push_str(&snippet);
                        let _ = state.ws_tx.send(WsMessage::HarnessDelta {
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
    };

    state.unduck_media().await;

    match result {
        Ok(reply) => {
            {
                let mut hub = state.hub.write().await;
                hub.assistant_state = AssistantState::Idle;
            }
            let saved_id = state.push_turn("assistant", reply.clone(), "harness").await;
            let _ = state.ws_tx.send(WsMessage::HarnessDone {
                turn_id: saved_id,
                reply: reply.clone(),
            });
            state.play_chime(ChimeKind::Done);
            let snap = state.snapshot().await;
            let _ = state.ws_tx.send(WsMessage::Snapshot {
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
                let mut hub = state.hub.write().await;
                hub.assistant_state = AssistantState::Idle;
            }
            let msg = format!("Harness error: {err}");
            state.push_turn("assistant", msg.clone(), "harness").await;
            let snap = state.snapshot().await;
            let _ = state.ws_tx.send(WsMessage::Snapshot {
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
    }
}

async fn post_voice_wake(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let next_state = {
        let mut hub = state.hub.write().await;
        if hub.assistant_state == AssistantState::Listening {
            hub.assistant_state = AssistantState::Idle;
            AssistantState::Idle
        } else {
            let next = hub
                .assistant_state
                .transition(&StateEvent::WakeDetected)
                .unwrap_or(AssistantState::Listening);
            hub.assistant_state = next;
            next
        }
    };

    if next_state == AssistantState::Listening {
        state.play_chime(ChimeKind::Wake);
        state.duck_media().await;
    } else {
        state.unduck_media().await;
    }

    let snap = state.snapshot().await;
    let _ = state.ws_tx.send(WsMessage::Snapshot {
        snapshot: snap.clone(),
    });
    (
        StatusCode::OK,
        Json(json!({
            "assistant_state": next_state,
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

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::Request;
    use deck_core::AppConfig;
    use deck_harness::build_harness;
    use tower::ServiceExt;

    use super::*;

    fn test_app() -> Router {
        let cfg = AppConfig::default();
        let harness = build_harness(&cfg.harness).unwrap();
        let state = AppState::new(&cfg, harness, false);
        build_router(state)
    }

    async fn json_body(resp: axum::response::Response) -> Value {
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn serves_embedded_ui_and_snapshot() {
        let app = test_app();
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 2 * 1024 * 1024)
            .await
            .unwrap();
        let html = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(html.contains("Deck Assistant"));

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
        assert_eq!(snap.assistant_state, AssistantState::Idle);
        assert!(!snap.entities.is_empty());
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
}
