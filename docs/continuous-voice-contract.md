# Continuous Voice Interaction Contract API

This document defines the split and wire contract between the Rust core/daemon (`deck-core` + `deck-daemon`) and the edge audio worker (`speech-worker/speech_worker.py` today, or a future Rust audio worker).

It extends [api-contract.md](./api-contract.md) (API v1) additively without breaking existing `UiSnapshot`, `assistant_state`, or `deck-assistant-ui-wasm` clients.

---

## Responsibility Split

| Layer | Owner | Responsibilities |
| :--- | :--- | :--- |
| **Control plane & state** | Rust (`deck-core` + `deck-daemon`) | 5-state floor-control machine (`FloorState`), `topic_epoch` versioning, `SharedBeliefState`, `FloorArbiter`, priority control frame intake (`tokio::sync::mpsc`), `PlaybackCursorTracker` reconciliation, `[NO_REPLY]` ambient gate, Hermes System 2 dispatch, WebSocket broadcasts. |
| **Edge audio I/O** | Edge worker (`speech_worker.py`) | PipeWire capture (`pw-record`), wake word + VAD, ASR calls, TTS synthesis and sliced `pacat` playback, `pause()`/`resume()` on ducking, exact PCM byte counting, forwarding upstream control frames (`barge_in_suspect`, `cancel_generation`, `playback_cursor`, `window_timeout`). |

---

## 5-State Floor Control (`FloorState`)

| `floor_state` | Legacy `assistant_state` mapping | Meaning |
| :--- | :--- | :--- |
| `dormant` | `idle` | Low-power wake-word standby. |
| `listening` | `listening` | Active VAD / user utterance capture. |
| `thinking` | `processing` | Turn submitted; awaiting first TTS chunk. |
| `speaking` | `speaking` | TTS playing; barge-in watcher armed. |
| `active_window` | `idle` | Open-mic follow-up window (no wake word required). |

`FloorControlStateMachine` owns `state`, `topic_epoch`, `active_turn_id`, `active_window_secs` (default `12.0`), `dormant_grace_secs` (default `60.0`), `active_window_deadline`, and `last_dormant_at`.

### Valid Transitions (`FloorEvent`)

- `dormant` + `wake` -> `listening` (allocates `turn_id` if omitted)
- `active_window` + `speech_onset` -> `listening` (clears `active_window_deadline`)
- `listening` + `end_of_turn` -> `thinking`
- `thinking` + `first_tts_chunk` -> `speaking`
- `thinking` + `user_spoke_while_thinking` -> `listening`
- `speaking` + `playback_finished` -> `active_window` (sets `active_window_deadline = now + active_window_secs`)
- `speaking` + `barge_in_confirmed` -> `listening`
- `active_window` + `reasoner_ready` -> `thinking`
- `active_window` + `window_timeout` | `dismiss` -> `dormant` (sets `last_dormant_at = now`)
- `listening | thinking | speaking | active_window` + `cancel_to_dormant` -> `dormant`
- `listening | thinking | speaking` + `cancel_to_active_window` -> `active_window`
- `listening | thinking | speaking` + `empty_turn { from_follow_up }` -> `active_window` (if `from_follow_up`) else `dormant`
- `*` + `reset_dormant` -> `dormant`

---

## HTTP Endpoints (Additive)

### `GET /api/voice/floor`

Returns the current continuous-voice floor state and versioned belief state snapshot.

```json
{
  "floor_state": "active_window",
  "assistant_state": "idle",
  "topic_epoch": 4,
  "active_turn_id": null,
  "active_window_secs": 12.0,
  "active_window_deadline": 1767120012.0,
  "last_dormant_at": null,
  "belief_state": {
    "session_key": "voice_deck_main",
    "topic_epoch": 4,
    "active_turn_id": "turn_019",
    "active_goal": "Compare Steam Deck battery undervolt profiles",
    "verified_facts": [],
    "pending_jobs": [],
    "ready_results": []
  }
}
```

### `POST /api/voice/control`

Ingests high-priority upstream control frames tagged by `"kind"` (`snake_case`). Frames are pushed onto the daemon's priority `tokio::sync::mpsc` control channel, evaluated against `FloorControlStateMachine` / `SharedBeliefState` / `FloorArbiter`, and broadcast as `floor_state` on `GET /ws` when state changes.

#### `barge_in_suspect`
Fired on brief VAD/RMS onset during `speaking`. Edge worker immediately pauses/ducks TTS; daemon records the suspect without cancelling the turn.
```json
{ "kind": "barge_in_suspect", "timestamp": 1767120001.2, "rms": 0.042, "turn_id": "turn_019" }
```

#### `cancel_generation`
Fired once sustained speech or a wake word confirms interruption (~300-400 ms). Transitions `speaking` -> `listening`, updates conversation history using the latest `playback_cursor` prefix + `[interrupted]` if available.
```json
{ "kind": "cancel_generation", "timestamp": 1767120001.5, "reason": "barge_in", "turn_id": "turn_019" }
```

#### `playback_cursor`
Reports the exact character offset and spoken prefix actually played through the speakers before interruption.
```json
{
  "kind": "playback_cursor",
  "timestamp": 1767120001.5,
  "turn_id": "turn_019",
  "played_chars": 12,
  "total_chars": 28,
  "text_prefix": "The living room"
}
```

#### `reasoner_update`
Emitted when a background System 2 (Hermes) job completes. Guarded by `topic_epoch` stale-result protection.
```json
{
  "kind": "reasoner_update",
  "job_id": "ds_882",
  "topic_epoch": 4,
  "summary": "Safe undervolt is -30mV across CPU/GPU/SOC.",
  "facts": ["Steam Deck OLED supports per-domain offsets"],
  "timestamp": 1767120008.4
}
```

#### `window_timeout`
Emitted when the `active_window` open-mic follow-up timer expires.
```json
{ "kind": "window_timeout", "timestamp": 1767120012.0, "turn_id": null }
```

#### Response (`200 OK`)
```json
{
  "ok": true,
  "kind": "reasoner_update",
  "decision": "speak_now",
  "floor_state": "active_window",
  "assistant_state": "idle",
  "topic_epoch": 4,
  "active_turn_id": null
}
```
`decision` is present on `reasoner_update` (`"speak_now" | "queued" | "discarded" | "stored"`) and `null` on other frames.

### `POST /api/voice/event` (Additive Fields)

Existing `POST /api/voice/event` events (`wake`, `speech_start`, `speech_end`, `finish`, `barge_in`, `error`) continue to work unchanged and now accept optional metadata:

- `interrupted_text`: string (spoken prefix formatted as `"{prefix} [interrupted]"` on confirmed barge-in)
- `no_reply`: boolean (true when `[NO_REPLY]` suppressed TTS during `active_window`)
- `floor_state`: string (optional diagnostic hint from edge worker)

---

## WebSocket Messages (`GET /ws`)

Additive message emitted on floor state transitions (all existing messages remain unchanged):

| `type` | Fields | Description |
| :--- | :--- | :--- |
| `floor_state` | `floor_state`, `assistant_state`, `topic_epoch`, `active_turn_id`, `active_window_deadline` | Live 5-state floor-control update |

---

## Ambient `[NO_REPLY]` Gate & Spoken-Cursor Rules

1. **`[NO_REPLY]`**: During `active_window`, if the assistant reply contains only `[NO_REPLY]` (case-insensitive) plus whitespace or Unicode punctuation, suppress TTS, skip appending the turn to conversation history, and keep `active_window` open until its deadline expires.
2. **Spoken-cursor truncation**: On confirmed barge-in (`cancel_generation`), truncate the assistant's last reply to the spoken `text_prefix` reported by `playback_cursor` and append `[interrupted]`.
3. **Epoch guardrail**: `SharedBeliefState.complete_job` drops any `reasoner_update` whose `topic_epoch != belief_state.topic_epoch` and filters `pending_jobs` by both `job_id` and `topic_epoch`.
