# 花花 (Huahua) — Live Architecture Snapshot

> **Note:** This is a snapshot of the *deployed* Smart Display stack on the living-room
> Steam Deck as of December 30, 2026. It intentionally describes what is actually running,
> which is broader than the repo-boundary description in the top-level `README.md`
> (that README covers the upstream `deck-assistant` core only and predates the
> `huahua-ui`, Qwen TTS/ASR, and Hale/Services additions).
> Secrets are never listed — only env-var names and endpoints.

---

## 1. At a Glance

| Layer | Process / Unit | Port | Responsibility |
| :--- | :--- | :--- | :--- |
| **Kiosk display** | `deck-assistant-session.service` | — | Wayland kiosk session (`DECK_KIOSK=huahua`) |
| **Static UI** | `huahua-ui.service` (`huahua-ui-bridge.py`) | `127.0.0.1:8950` | Serves `~/huahua/static/` (wuxia shuimo UI) + proxies daemon WS |
| **Core daemon** | `deck-assistant-voice.service` (`deck-assistantd`) | `127.0.0.1:8930` | HTTP/WS API, floor state machine, HA sync, timers, TTS cache |
| **Agent brain** | `hermes-gateway.service` | Unix socket | Hermes Agent v1.1.0 + `deck-home-assistant` MCP |
| **Speech worker** | `huahua-sidecar.service` (`speech_worker.py`) | — | Wake word, ASR, TTS playback, barge-in |
| **TTS model** | `qwen-tts-server.service` (`tts-server` from `qwentts.cpp`) | `127.0.0.1:8935` | Qwen3-TTS 0.6B, Vulkan |
| **ASR model** | `qwen-asr-server.service` (`asr-server` from `qwenasr.cpp`) | `127.0.0.1:8936` | Qwen3-ASR 0.6B, Vulkan |
| **Mic DSP** | `deck-mic-pipeline.service` | — | Dual-mic beamforming → virtual `deck-farfield-mic` |
| **Training collector** | `deck-training-collect.service` | — | Playback-gated VAD training capture |

`ollama.service` is **stopped and disabled** — do not re-enable without asking.

---

## 2. Physical / Audio Chain

```
Stereo acp5x dual mic
  └─ deck-mic-pipeline.service (GCC-PHAT beamforming)
       └─ PipeWire: deck-farfield-mic           (far-field virtual mic)
            └─ route into aec_mic_clean (echo-referenced clean mic)
                 └─ speech_worker.py
                      ├─ DECK_WAKE_ENGINE=hybrid
                      │    Stage 1: dualmic v4 ONNX head wake_dualmic.onnx
                      │             (thr 0.04, bias 0.10) on stereo ring buffer
                      │    Stage 2: sherpa-onnx KWS (loose score 3.6 / 0.02)
                      │             confirms candidates → wake event
                      ├─ DECK_ASR_ENGINE=qwen  → POST 127.0.0.1:8936/v1/audio/transcriptions
                      └─ DECK_TTS_ENGINE=qwen  → POST 127.0.0.1:8935/v1/audio/speech
                           └─ pacat → sink aec_speaker_ref (echo reference for AEC)
```

Playback sink `aec_speaker_ref` is also used as the AEC reference so the mic hears the
assistant's own voice and can cancel it — this is what lets barge-in work while speaking.

---

## 3. Turn Flow

1. **Wake** — `speech_worker.py` posts `POST 127.0.0.1:8930/api/voice/wake`
   `{"action":"listen","keyword":"花花","source":"hybrid:..."}`.
2. **Listen** — VAD gates the utterance; Qwen3-ASR transcribes.
3. **Prompt** — worker posts `POST /api/voice/prompt` (or `/api/voice/turn` SSE for streaming).
   `deck-assistantd` runs the **5-state floor machine**
   (`dormant → listening → thinking → speaking → active_window`) and routes the turn to
   `HermesGatewayHarness` over the Hermes gateway Unix socket (`identify` + `session-ticket`,
   then WS JSON-RPC 2.0 `hermes-gateway-v1`, session idle 900 s).
4. **Reason** — Hermes calls its MCPs (`deck-home-assistant` for lights/switches/sensors,
   `deck-self-improve` for self-deploy) and returns an answer.
5. **Speak** — daemon returns text; worker synthesizes via Qwen3-TTS, plays via `pacat`
   while reporting `first_tts_chunk` / `playback_finished` back to the floor machine.
6. **Follow-up** — `active_window_secs = 6.0`; if the user speaks again without the wake word
   the floor machine re-enters `listening`.

There are **no hard-coded natural-language command rules in Rust**; every voice/prompt turn
goes through Hermes + MCP.

---

## 4. Daemon API Surface (`deck-assistantd`, `api_version: 1`)

Core: `/api/health`, `/api/snapshot`, `/ws`
Voice: `/api/voice/{prompt,wake,event,turn,floor,control,vad,hs/status}`
Timers: `/api/timers`, `/api/timers/:id[/pause|/resume|/dismiss]`
Device: `/api/device/{brightness,volume,mic-mute,dnd}`
Smart home: `/api/smarthome/action`, `/api/config/home-assistant`
Training: `/api/training/{status,toggle}`, `/api/wake/{samples,record}`
TTS: `POST /api/tts`, `POST /api/tts/stop`, `GET /api/tts/pcm` (`tts_cache.rs`, 24 kHz PCM)
Avatars: `/api/avatars`, `/api/avatar/{select,emotion}`

---

## 5. New in This Snapshot: HS Services (`hs_services.rs`)

The daemon now integrates three optional background services configured purely by env vars
in `~/.config/deck-assistant/env`:

| Env var | Purpose |
| :--- | :--- |
| `DECK_HS_EMBED_URL` | Text-embedding endpoint (personal/home memory bank) |
| `DECK_HS_RERANK_URL` | Reranker endpoint (memory retrieval) |
| `DECK_HS_DECIDE_URL` | Decision endpoint (`hs-decide-1-flash` default) |
| `DECK_HS_API_KEY` | Bearer token for the three services |

Behaviour: after a turn the daemon runs a background **retain** (store verified facts into
a scoped bank: `personal` / `home` / `project` / `skip`, threshold 0.50) and a **reasoner
triage** that decides delivery (`speak_now` / `wait_for_active_window` / `silent_ntfy` /
`drop_stale`). Both are bounded by a semaphore of 4 concurrent background tasks with
per-stage timeouts (embed 200 ms, rerank 250 ms, decide 5000 ms), and the resulting
`SharedBeliefState` is exposed on `GET /api/voice/floor` and `GET /api/voice/hs/status`.
When the URLs are unset the daemon falls back to a local-only path — nothing breaks.

---

## 6. UI Layer

- `~/huahua/static/` — the original wuxia *shuimo* front-end (`index.html`, `app.js`,
  `style.css`), still the live kiosk UI under `DECK_KIOSK=huahua`.
- `~/.local/share/deck-assistant/huahua-ui-bridge.py` — pure-stdlib HTTP/WS bridge on
  `:8950`; serves the static files and relays `deck-assistantd`'s `/ws` stream as
  `/api/state` + `/ws` pushes to `app.js`.
- The Leptos WASM UI in `deck-assistant-ui` (a separate repo) is not what is deployed
  on the kiosk right now; `deck-assistantd` still serves it from
  `~/.local/share/deck-assistant/ui` if a browser hits `:8930` directly.

---

## 7. Services Quick Check

```
systemctl --user list-units --type=service --state=running | grep -Ei 'deck|huahua|hermes|qwen'
curl -s http://127.0.0.1:8930/api/health
curl -s http://127.0.0.1:8930/api/voice/floor
curl -s http://127.0.0.1:8950/health
```
