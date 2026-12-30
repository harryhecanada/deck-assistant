# Deck Assistant HTTP & WebSocket API Contract (v1)

This document defines the versioned API contract between `deck-assistantd` (backend) and standalone frontends such as [`deck-assistant-ui`](../../deck-assistant-ui).

- **Current Contract Version:** `1`
- **Default Bind:** `0.0.0.0:8930`
- **CORS:** Permissive (`Access-Control-Allow-Origin: *`) so remote/local UI previews (e.g. `http://localhost:5173/?api=http://steamdeck.local:8930`) work without a proxy.
- **Continuous Voice Extension:** See [continuous-voice-contract.md](./continuous-voice-contract.md) for the Rust-daemon / edge-worker split, `GET /api/voice/floor`, `POST /api/voice/control`, additive `POST /api/voice/event` fields, and `WsMessage::FloorState`.

---

## Static UI Resolution

`deck-assistantd` does not embed frontend HTML/CSS/JS. On non-API requests (`GET /`, `GET /styles.css`, `GET /api.js`, `GET /app.js`, etc.), it resolves the UI directory in order:

1. `[web].ui_dir` in `config.toml` (if set and `index.html` exists there)
2. `$HOME/.local/share/deck-assistant/ui` (if `index.html` exists there)
3. `/usr/share/deck-assistant/ui` (if `index.html` exists there)
4. Lightweight inline HTTP `200` status page pointing to `deck-assistant-ui` and `/api/health`

All static UI responses include `Cache-Control: no-cache` so zero-downtime `rsync` deploys take effect on browser reload without restarting `deck-assistant-voice.service`. Path traversal attempts (`..`, `\`, NUL) are rejected with `400 Bad Request`.

---

## HTTP Endpoints

### Health & State

#### `GET /api/health`
Returns daemon liveness, contract version, and resolved UI bundle status.

```json
{
  "ok": true,
  "api_version": 1,
  "ui_dir": "/home/deck/.local/share/deck-assistant/ui",
  "ui_available": true
}
```

#### `GET /api/snapshot`
Returns the full `UiSnapshot` state object.

```json
{
  "api_version": 1,
  "assistant_state": "idle",
  "audio_rms_db": -60.0,
  "audio_level": 0.0,
  "watchdog_health": "healthy",
  "device": {
    "brightness_pct": 75,
    "volume_pct": 60,
    "speaker_muted": false,
    "mic_muted": false,
    "dnd": false,
    "night_mode": false
  },
  "timers": [],
  "alarms": [],
  "entities": [],
  "conversation": [],
  "session": "assistant",
  "uptime_secs": 42,
  "harness_kind": "stdio_cli",
  "ha_connected": false,
  "ha_url": null,
  "media_ducked": false
}
```

---

### Voice & Assistant

#### `POST /api/voice/prompt`
Submit a text or transcribed voice prompt. Attempts local fast-path command handling first, then delegates to the configured agent harness.

- **Request:** `{ "text": "Set a 5 minute timer" }`
- **Response (`200 OK`):** `{ "handled_locally": true, "reply": "...", "snapshot": { ... } }`
- **Errors:** `400 Bad Request` (empty prompt), `502 Bad Gateway` (harness error)

#### `POST /api/voice/wake`
Control listening state (`Idle` <-> `Listening`), play wake chime, and duck/unduck media. Backwards-compatible with an empty body (`{}`).

- **Request (all fields optional):**
  `{ "action": "toggle" | "listen" | "idle", "keyword": "花花", "source": "sherpa-kws" }`
  - `"listen"` is **idempotent**: enters `listening` if idle, no-ops (`changed: false`) if already listening (recommended for external wake-word sidecars).
  - `"idle"` returns to `idle`.
  - `"toggle"` (default when omitted) toggles between `idle` and `listening`.
- **Response (`200 OK`):** `{ "assistant_state": "listening", "changed": true, "snapshot": { ... } }`

---

### Timers

#### `POST /api/timers`
Create and start a countdown timer.

- **Request:** `{ "label": "Pasta", "duration_secs": 300 }`
- **Response (`201 Created`):** `{ "timer": { ... }, "snapshot": { ... } }`

#### `POST /api/timers/:id/pause`
#### `POST /api/timers/:id/resume`
#### `POST /api/timers/:id/dismiss`
Update timer status (`paused`, `running`, `dismissed`).

- **Response (`200 OK`):** `{ "timer": { ... }, "snapshot": { ... } }`
- **Error:** `404 Not Found`

#### `DELETE /api/timers/:id`
Remove a timer.

- **Response (`200 OK`):** `{ "deleted": "timer-1", "snapshot": { ... } }`

---

### Device Controls

#### `POST /api/device/brightness`
- **Request:** `{ "percent": 75 }` (`0..=100`)
- **Response (`200 OK`):** `{ "snapshot": { ... } }`

#### `POST /api/device/volume`
- **Request:** `{ "percent": 60, "muted": false }` (`muted` optional)
- **Response (`200 OK`):** `{ "snapshot": { ... } }`

#### `POST /api/device/mic-mute`
- **Request:** `{ "muted": true }`
- **Response (`200 OK`):** `{ "snapshot": { ... } }`

#### `POST /api/device/dnd`
- **Request:** `{ "enabled": true, "night_mode": false }` (both optional)
- **Response (`200 OK`):** `{ "snapshot": { ... } }`

---

### Smart Home & Configuration

#### `POST /api/smarthome/action`
Execute a Home Assistant (or demo-mode) entity service call.

- **Request:** `{ "entity_id": "light.living_room", "service": "turn_on", "data": { "brightness_pct": 80 } }`
- **Response (`200 OK`):** `{ "ok": true, "message": "...", "snapshot": { ... } }`
- **Error:** `400 Bad Request`

#### `POST /api/config/home-assistant`
Update Home Assistant URL and Long-Lived Access Token at runtime (empty strings switch to Demo Mode).

- **Request:** `{ "url": "http://homeassistant.local:8123", "token": "..." }`
- **Response (`200 OK`):** `{ "ok": true, "snapshot": { ... } }`

---

### Session Switching

#### `POST /api/session/switch`
Switch SteamOS session (`gamescope` or `plasma`).

- **Request:** `{ "target": "gamescope", "dry_run": false }`
- **Response (`200 OK`):** `{ "ok": true, "target": "gamescope", "dry_run": false, "steps": [...], "message": "..." }`

---

### Wake Word Studio

#### `GET /api/wake/samples`
List recorded wake-word and room-noise samples in `~/wake-samples`.

- **Response (`200 OK`):** `{ "dir": "...", "total": 12, "wake_count": 8, "neg_count": 4, "recent": [...] }`

#### `POST /api/wake/record`
Record a new labeled audio sample via `deck-mic record-sample`.

- **Request:** `{ "label": "wake" | "neg", "distance_m": 1.0, "duration_secs": 3.0, "phrase": "hey deck" }`
- **Response (`200 OK`):** `{ "ok": true, "path": "...", "wake_count": 9, "neg_count": 4, "total": 13 }`
- **Errors:** `400 Bad Request` (validation), `503 Service Unavailable` (`deck-mic` not installed)

---

### Training Mode

#### `GET /api/training/status`
Return current status of the configured `[training]` capture process and optional inbox stats.

- **Response (`200 OK`):** `{ "available": false, "enabled": false, "clips_count": 0, "disk_mb": 0.0, "inbox_dir": null }`

#### `POST /api/training/toggle`
Start or stop the configured `[training]` command (`command` + `args`) and broadcast an updated `snapshot`.

- **Request:** `{ "enabled": true }`
- **Response (`200 OK`):** `{ "training": { ... }, "snapshot": { ... } }`
- **Errors:** `400 Bad Request` (not configured), `500 Internal Server Error` (spawn or inbox creation failure)

---

## WebSocket Contract (`GET /ws`)

On connect, the server immediately sends a `snapshot` event, then streams live updates as JSON objects tagged by `"type"`:

| `type` | Fields | Description |
| :--- | :--- | :--- |
| `snapshot` | `snapshot: UiSnapshot` | Full state refresh (includes `api_version: 1`) |
| `audio_tick` | `audio_rms_db`, `audio_level`, `assistant_state`, `watchdog_health` | Real-time mic meter & watchdog status (~10 Hz while active, ~1 Hz idle) |
| `harness_delta` | `turn_id`, `delta` | Streaming response token/chunk from the agent harness |
| `harness_done` | `turn_id`, `reply` | Finalized harness response |
| `timer_ringing` | `timer: Timer` | Fired when a countdown timer reaches `0` |
