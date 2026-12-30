# Deck Assistant Mode Plan

Dedicated Home Assistant Mode for the Steam Deck running CachyOS Deckify. It launches and exits identically to Game Mode via `plasmalogin` and `steam-set-session`, runs always-on dual-mic far-field wake word detection in Rust, and routes voice turns to any pluggable agentic harness.

## Observed Steam Deck Ground Truth

- **OS and Display Manager.** CachyOS Linux (`6.19.10-1-cachyos-deckify`), `plasmalogin.service` with `[Autologin] Relogin=true` in `/etc/plasmalogin.conf.d/zz-steamos-autologin.conf`.
- **Session Switching.** `/usr/lib/steamos/steam-set-session <session.desktop>` sets the autologin session via `pkexec`. Switching from Plasma calls `qdbus6 org.kde.Shutdown /Shutdown org.kde.Shutdown.logout`. Switching from Gamescope calls `steam -shutdown` and `systemctl --user stop gamescope-session.target`.
- **Autologin Guard.** `cachyos-gamescope-autologin.service` runs on `graphical-session.target` when `%t/gamescope-environment` is absent. Home Assistant Mode must coordinate with this unit so exiting returns cleanly to the requested session.
- **Audio Hardware.** `acp5x` (`Valve-Jupiter-1`, `nau8821`) exposed in PipeWire as `alsa_input.pci-0000_04_00.5-platform-acp5x_mach.0.HiFi__Mic__source` with `s32le 2ch 48000Hz` (`front-left,front-right`).
- **Compute.** AMD Custom APU 0405 (4 cores, 8 threads, 14 GiB RAM) on-device. Dedicated RTX 5070 Ti on `homepc` available for neural wake-word training.

## Architecture

### Rust Workspace (`crates/`)

1. **`deck-core`** owns the domain state machine (`AssistantState`), typed TOML configuration, event bus (`AssistantEvent`), and Unix-socket IPC protocol (`IpcRequest`, `IpcResponse`).
2. **`deck-audio`** owns stereo 2-channel capture (`cpal`), 48 kHz to 16 kHz resampling, dual-mic far-field DSP (DC filter, GCC-PHAT direction-of-arrival estimation, delay-and-sum beamforming), pre-roll ring buffer, and dual-mic WAV recording for dataset collection.
3. **`deck-wake`** owns the `WakeDetector` trait, energy/spectral VAD gating, feature extraction (dual-channel log-mel + inter-channel phase and level differences), and ONNX Runtime (`ort`) inference.
4. **`deck-harness`** owns the pluggable `AgentHarness` trait with streaming `HarnessEvent` output and three initial adapters (`StdioCliHarness`, `OpenAiCompatHarness`, `HomeAssistantHarness`).
5. **`deck-session`** owns display-manager detection (`plasmalogin` / `sddm`), active-session detection (`gamescope` / `plasma` / `deck-assistant`), and idempotent mode transitions via `pkexec /usr/lib/steamos/steam-set-session`.
6. **`deck-daemon`** (`deck-assistantd`) wires audio, wake detection, harness routing, and IPC/WebSocket status serving for the fullscreen Home Assistant Mode UI.
7. **`deck-cli`** (`deck-assistant`) provides `switch`, `status`, `record-sample`, `test-harness`, and `mic-check` subcommands.

### Session Packaging (`packaging/steamos/`)

- `wayland-sessions/deck-assistant-session.desktop`
- `bin/start-deck-assistant-session` (mirrors `/usr/bin/start-gamescope-session`)
- `systemd/user/deck-assistant-session.target`, `deck-assistant-session.service`, `deck-assistant-voice.service`
- `applications/deck-assistant-mode.desktop` (Desktop and Non-Steam shortcut)
- `install.sh` (idempotent installer for CachyOS Deckify / SteamOS)

### Dual-Mic Far-Field Model Training (`training/`)

- Python PyTorch pipeline targeting `homepc` (RTX 5070 Ti) with ONNX export (`opset 17`) consumed directly by `crates/deck-wake`.
- `simulate_rir.py` models the Steam Deck 2-mic array geometry across room sizes, RT60 reverberation, distances (1m to 5m), and azimuths using `pyroomacoustics`.
- `dataset.py` merges synthetic 2-channel far-field wake samples with real Steam Deck recordings captured via `deck-assistant record-sample`.
- `model.py` and `train.py` train a lightweight dual-channel depthwise-separable ConvNet taking stereo log-mel + IPD/ILD features and export `wake_dualmic.onnx`.

## Phased Delivery

- **Phase 1 (This Kickoff).** Initialize GitHub repo (`harryhecanada/deck-assistant`), scaffold the Rust workspace with real domain types, dual-mic DSP math, session switcher logic, harness adapters, packaging files, and training pipeline skeleton. Verify with `cargo check` and `cargo test`.
- **Phase 2.** Deploy `deck-assistant` to the Steam Deck, verify stereo dual-mic capture (`deck-assistant mic-check`), and collect baseline room recordings (`deck-assistant record-sample`) across 1m to 4m distances.
- **Phase 3.** Run the dual-mic training pipeline on `homepc` (RTX 5070 Ti), benchmark false-accept and false-reject rates, and wire the exported ONNX model into `deck-wake`.
- **Phase 4.** Build the fullscreen Wayland UI (touch + gamepad + voice state visualizer + exit-to-Game-Mode / exit-to-Desktop controls), install the `deck-assistant-session.desktop` units, and verify live session switching on the Steam Deck.
