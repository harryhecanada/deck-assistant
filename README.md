# deck-assistant

Pure-Rust backend daemon, voice/harness router, and CachyOS Deckify / SteamOS session switcher for a dedicated Steam Deck Home Assistant Mode (matching how Game Mode is launched and exited via `plasmalogin` and `/usr/lib/steamos/steam-set-session`).

## Project Ecosystem (Strict Repo Boundaries)

This project is intentionally split into three independent repositories so multiple developers and AI agents can work in parallel without merge conflicts.

| Repository | Responsibility | Deploys To (Steam Deck) |
| --- | --- | --- |
| [`harryhecanada/deck-assistant`](https://github.com/harryhecanada/deck-assistant) (this repo) | Rust daemon (`deck-assistantd`), HTTP/WebSocket API v1, generic Linux audio input, wake word + watchdog, pluggable agentic harnesses, Home Assistant sync, timers, hardware controls, `plasmalogin` session units | `/usr/bin/deck-assistantd`, `/usr/bin/deck-assistant`, `/usr/lib/systemd/user/deck-assistant-*`, `/usr/share/wayland-sessions/deck-assistant-session.desktop` |
| [`harryhecanada/deck-assistant-ui`](https://github.com/harryhecanada/deck-assistant-ui) | Standalone 7-inch `1280x800` Nest Hub Max touch/gamepad frontend (`HTML`/`CSS`/`JS`) | `~/.local/share/deck-assistant/ui/` (zero-downtime static deploy) |
| [`harryhecanada/deck-mic-pipeline`](https://github.com/harryhecanada/deck-mic-pipeline) | Steam Deck stereo `acp5x` dual-mic capture, GCC-PHAT far-field beamforming, virtual PipeWire/ALSA mic (`deck-farfield-mic`), and PyTorch/ONNX training pipeline | `/usr/bin/deck-mic`, `deck-mic-pipeline.service` |

**Boundary rule for agents.** Do not embed frontend HTML/CSS/JS inside this Rust binary, and do not add Steam Deck dual-mic DSP inside this repo. Communicate with frontends strictly through [docs/api-contract.md](docs/api-contract.md) (`api_version: 1`) and consume audio strictly through a generic Linux ALSA/PipeWire interface (`device = "deck-farfield-mic"` or `"default"`).

## Workspace Layout

- `crates/deck-core` owns `AssistantState`, `AppConfig`, `Timer`, `Alarm`, `DeviceState`, `SmartEntity`, `UiSnapshot` (`api_version: 1`), and Unix-socket IPC types.
- `crates/deck-audio-in` owns generic Linux mono 16 kHz capture (`pw-record --raw` / `arecord`, optional `cpal` behind `live-audio`) and pure-Rust synthesized chimes (`pw-cat --playback --raw` / `aplay`).
- `crates/deck-wake` owns `MonoFeatures`, `EnergyVad`, `KwsWatchdog`, `WakeDetector`, `StubEnergyWakeDetector`, and optional `OnnxWakeDetector` behind `onnx`.
- `crates/deck-harness` owns the async `AgentHarness` trait with `StdioCliHarness` (Hermes, `agy`, or any CLI agent), `OpenAiCompatHarness`, and `HomeAssistantHarness`.
- `crates/deck-session` owns CachyOS Deckify / SteamOS display-manager detection (`plasmalogin` / `sddm`) and `SwitchPlan` execution (`gamescope`, `plasma`, `assistant`).
- `crates/deck-daemon` (`deck-assistantd`) serves the HTTP + WebSocket API on `:8930`, static UI files from `web.ui_dir` (auto-resolving `~/.local/share/deck-assistant/ui` then `/usr/share/deck-assistant/ui`), live Home Assistant REST sync, timers, hardware controls (`org.freedesktop.login1` `SetBrightness`, `wpctl`), `AutoScaleMeter`, and `/api/wake/{samples,record}`.
- `crates/deck-cli` (`deck-assistant`) provides `switch`, `status`, `audio-check`, and `test-harness`.
- `packaging/steamos/` contains the Wayland session desktop file, `start-deck-assistant-session`, systemd user units, and `install.sh`.
- `docs/api-contract.md` documents the versioned HTTP and WebSocket v1 contract.

## Agentic Workflow & Multi-Developer Guide

Multiple people and agents deploy to the same Steam Deck (`ssh steamdeck`, user `deck`, default shell `fish`). Follow these rules before editing or deploying.

1. **Sync before editing.** Always run `git fetch origin && git pull --rebase origin main` before starting work. Prefer feature branches and PRs when another contributor is active.
2. **Never commit secrets.** Live Home Assistant URLs and Long-Lived Access Tokens live only on the Steam Deck at `~/.config/deck-assistant/config.toml` (`chmod 600`). Never copy tokens into `config/default.toml` or logs.
3. **Wrap remote Steam Deck shell scripts in `bash -s`.** The Steam Deck default shell is `fish`, so heredocs and POSIX loops over SSH must run via `ssh steamdeck 'bash -s' <<'REMOTE'`.
4. **Verify before deploying or pushing.**
   ```bash
   cargo check --workspace
   cargo test --workspace
   cargo build --release
   ```
5. **Deploy backend to Steam Deck** (from an `x86_64` Linux host with glibc <= 2.43):
   ```bash
   scp target/release/deck-assistantd target/release/deck-assistant steamdeck:/tmp/
   ssh steamdeck 'sudo install -Dm755 /tmp/deck-assistantd /usr/bin/deck-assistantd && sudo install -Dm755 /tmp/deck-assistant /usr/bin/deck-assistant && systemctl --user restart deck-assistant-voice.service'
   ```
6. **Verify live health after deploy:**
   ```bash
   curl -sf http://steamdeck.local:8930/api/health
   curl -sf http://steamdeck.local:8930/api/snapshot | jq '{api_version, ha_connected, entities: (.entities|length), audio_rms_db, audio_level, watchdog_health}'
   ```

## Why Agentic Harnesses (Hermes, OpenClaw) Over a Raw API Token

`deck-assistant` supports calling an OpenAI-compatible API directly (`kind = "open_ai_compat"`), which is fine for quick smoke tests. For daily home use, running a stateful agentic harness such as **Hermes**, **OpenClaw**, or a similar `stdio_cli` agent is strongly preferred over handing the daemon a raw API token:

- **Long-term memory of daily life and home state:** A raw chat-completions call is stateless, forgetting your preferences, household routines, device nicknames, and past requests every turn. Harnesses like Hermes and OpenClaw maintain persistent memory files and session history so the assistant actually learns your home over time.
- **Tool use and multi-step orchestration:** A raw API token can only emit text. A harness can call tools, run local skills, check live Home Assistant state through `deck-assistantd`'s local HTTP API (`http://127.0.0.1:8930/api/...`), and manage follow-up actions across turns.
- **Credential isolation:** Keeping the LLM API key inside the harness's own config (for example `~/.hermes/.env`) keeps provider credentials decoupled from the display daemon, and keeps Home Assistant's Long-Lived Access Token inside `deck-assistantd` rather than exposing it in LLM prompts.
- **Swappable models and personas:** You can change models, system persona (`SOUL.md`), skills, and memory policy inside the harness without rebuilding or redeploying `deck-assistantd`.

## Sidecar Wake-Word Services (Custom Languages & Engines)

`deck-assistant` intentionally allows external wake-word sidecar processes instead of requiring every KWS engine or language (e.g. Chinese `sherpa-onnx`, `openWakeWord`, Porcupine) to be compiled into the daemon.

1. Set `mode = "external"` under `[wake]` in `~/.config/deck-assistant/config.toml` and restart `deck-assistant-voice.service`. The daemon keeps the live auto-scaled mic meter and watchdog running, while disabling the built-in wake detector so there are no duplicate triggers.
2. Read the shared 16 kHz mono PipeWire virtual mic (`deck-farfield-mic`). PipeWire fans out a single source natively to multiple readers, so no audio proxy is needed.
3. When the sidecar detects a wake phrase, call `POST http://127.0.0.1:8930/api/voice/wake` with `{"action": "listen", "keyword": "花花", "source": "sherpa-kws"}`. Using `"action": "listen"` is idempotent (it will not accidentally toggle listening back off on duplicate hits).
4. After your sidecar runs ASR on the utterance, submit the transcribed text directly to `POST http://127.0.0.1:8930/api/voice/prompt` with `{"text": "..."}` so `deck-assistantd` handles local fast-path commands, Home Assistant actions, timers, and LLM routing.

Keep sidecars strictly focused on audio wake/ASR — do not add a competing HTTP server, Wayland session, or `plasmalogin` entry.

## CLI Examples

```bash
deck-assistant switch assistant --dry-run
deck-assistant status
deck-assistant audio-check --duration-secs 2
deck-assistant test-harness --prompt "Turn on the living room lights"
```
