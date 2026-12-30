# speech-worker

Slim Python speech worker for `deck-assistant`.

Owns only:
- Wake word detection (`hybrid` dualmic + two-tier `sherpa-onnx` KWS, plus `sherpa` and `dualmic` fallbacks)
- Real-time PipeWire audio capture, VAD, short-blip rejection, and barge-in
- Light ASR preprocessing (DC removal, 80 Hz 1-pole HPF, silence-safe RMS normalization, peak clamping, 200 ms padding)
- SenseVoice local ASR
- Clause-streaming TTS playback (`matcha-icefall-zh-baker` + `vocos-22khz-univ.onnx` local, or Rust-cached `edge-tts` via `GET http://127.0.0.1:8930/api/tts/pcm`)

Talks exclusively to Rust `deck-assistantd` (`127.0.0.1:8930`):
- `POST /api/voice/event` (non-blocking background FIFO queue)
- `POST /api/voice/turn` (HTTP SSE with `speak_via_daemon: false`, cancelled on barge-in)
- `GET /api/tts/pcm` (when `DECK_TTS_ENGINE=edge`)
- `ws://127.0.0.1:8930/ws` (external `tap/api` listening trigger watcher)

## Key Environment Variables

| Variable | Default | Notes |
| --- | --- | --- |
| `DECK_API_BASE` | `http://127.0.0.1:8930` | Rust daemon base URL |
| `DECK_PIPEWIRE_SOURCE` | `deck-farfield-mic` | Far-field virtual mic source |
| `DECK_WAKE_ENGINE` | `hybrid` | `hybrid`, `dualmic`, or `sherpa` |
| `DECK_WAKE_THRESHOLD` | `0.06` | `deck-wake-dualmic` threshold |
| `DECK_WAKE_BIAS_PROB` | `0.25` | Loose KWS tier threshold |
| `DECK_WAKE_AUTO_TRIGGER_PROB` | `0.0` | Bypass KWS above this prob when `> 0` |
| `DECK_WAKE_KWS_LOOSE_SCORE` | `3.2` | Loose KWS score |
| `DECK_WAKE_KWS_LOOSE_THRESHOLD` | `0.03` | Loose KWS threshold |
| `DECK_WAKE_PATIENCE` | `1` | `deck-wake-dualmic` patience |
| `DECK_WAKE_COOLDOWN_MS` | `400` | `deck-wake-dualmic` cooldown |
| `DECK_WAKE_MIN_RMS` | `0.002` | `deck-wake-dualmic` RMS floor |
| `DECK_TTS_ENGINE` | `local` | `local` (Matcha) or `edge` (Rust PCM cache + Matcha fallback) |
| `DECK_TTS_EDGE_VOICE` | `zh-CN-XiaoxiaoNeural` | Voice for `GET /api/tts/pcm` |
| `DECK_ASR_PREPROCESS` | `1` | Enable/disable light ASR preprocessing |

## Tests

```bash
/usr/share/deck-assistant/kws-venv/bin/python -m unittest discover -s speech-worker/tests -v
```
