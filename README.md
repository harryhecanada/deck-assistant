# deck-assistant

Dedicated Home Assistant Mode for Steam Deck (CachyOS Deckify / SteamOS). Switches cleanly alongside Game Mode (`gamescope-session`) and Desktop Mode (`plasma`) via `plasmalogin` and `/usr/lib/steamos/steam-set-session`, listens on any generic Linux ALSA/PipeWire microphone, runs always-on mono 16 kHz wake-word detection with stream-health watchdogs, and routes voice turns to pluggable agentic harnesses.

For Steam Deck dual-mic far-field beamforming and neural wake-word training, see the companion repository [`deck-mic-pipeline`](../deck-mic-pipeline), which exposes a cleaned 16 kHz mono virtual PipeWire/ALSA microphone (`deck-farfield-mic`) that `deck-assistant` consumes like any standard Linux mic.

## Architecture Highlights

- **Generic Linux Audio Input (`deck-audio-in`)**: Reads 16 kHz mono frames from any ALSA or PipeWire source (`device = "default"` or `"deck-farfield-mic"`) via feature-gated `cpal`, or raw 16 kHz `s16le` PCM over stdin (`PcmStdinReader`).
- **Always-On Mono KWS + Watchdog (`deck-wake`)**: `MonoFeatures` (log-mel), `EnergyVad`, `WakeDetector` trait (`StubEnergyWakeDetector` + feature-gated `OnnxWakeDetector`), and `KwsWatchdog` to detect silent or stalled audio streams (inspired by `yes999zc/home-mate`).
- **Edge Fast-Turn + Async Background Delegation (`deck-harness`, `deck-daemon`)**: Pluggable `AgentHarness` backends (`StdioCliHarness`, `OpenAiCompatHarness`, `HomeAssistantHarness`) with configurable fast-turn timeout and async background delegation, plus optional media-only ducking hooks (`duck_media_cmd` / `unduck_media_cmd`) so voice responses play cleanly over background media.
- **SteamOS / Deckify Session Integration (`deck-session`, `packaging/steamos/`)**: Wayland session desktop file, launcher, systemd user units, and `SwitchPlan` execution.

## Workspace Layout

- `crates/deck-core` — Assistant state machine, TOML configuration, events, and NDJSON Unix-socket IPC protocol.
- `crates/deck-audio-in` — Generic Linux ALSA/PipeWire mono audio input (`AlsaDeviceSpec`, `PcmStdinReader`, feature-gated `cpal` capture behind `live-audio`).
- `crates/deck-wake` — Generic mono 16 kHz `WakeDetector` trait, `MonoFeatures` log-mel extractor, `EnergyVad`, `KwsWatchdog`, `StubEnergyWakeDetector`, and optional `OnnxWakeDetector` behind `onnx`.
- `crates/deck-harness` — Async `AgentHarness` trait with `StdioCliHarness`, `OpenAiCompatHarness`, and `HomeAssistantHarness`.
- `crates/deck-session` — CachyOS Deckify / SteamOS session detection and `SwitchPlan` execution.
- `crates/deck-daemon` (`deck-assistantd`) — Background daemon serving Unix-socket IPC, media ducking hooks, and routing turns to the configured harness.
- `crates/deck-cli` (`deck-assistant`) — CLI for mode switching, daemon status, generic audio input check, and harness testing.
- `packaging/steamos/` — Wayland session desktop file, session launcher, systemd user units, and installer.

## Pairing with `deck-mic-pipeline`

Run [`deck-mic-pipeline`](../deck-mic-pipeline) to publish the beamformed virtual source (`deck-farfield-mic`), then point `deck-assistant` at it in `config/default.toml`:

```toml
[audio]
device = "deck-farfield-mic"
sample_rate = 16000
channels = 1
```

Or pipe raw 16 kHz mono `s16le` PCM directly when testing without PipeWire loopback.

## Build & Test

```bash
cargo check --workspace
cargo test --workspace
```

Enable live ALSA/PipeWire capture (requires `alsa-lib` / `libasound2-dev`):

```bash
cargo build --workspace --features deck-audio-in/live-audio
```

Enable ONNX Runtime wake-word inference:

```bash
cargo build --workspace --features deck-wake/onnx
```

## CLI Examples

```bash
deck-assistant switch assistant --dry-run
deck-assistant status
deck-assistant audio-check --duration-secs 2
deck-assistant test-harness --prompt "Turn on the living room lights"
```
