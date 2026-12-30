# Harness Adapters

`deck-harness` separates single-turn streaming harnesses from session-aware gateway harnesses through two traits and a registry.

## `AgentHarness` vs `SessionHarness`

- **`AgentHarness`** is the baseline trait implemented by every adapter. Callers invoke `send_turn(&self, prompt)` and receive an `mpsc::Receiver<HarnessEvent>` (`Delta`, `ToolCall`, `Done`, `Error`).
  - `capabilities(&self) -> HarnessCapabilities` advertises optional features (`streaming`, `sessions`, `steer`, `interrupt`, `concurrent_sessions`, `reasoning_effort`).
  - `as_session_harness(&self) -> Option<&dyn SessionHarness>` returns `Some(self)` when the adapter supports persistent sessions.
- **`SessionHarness: AgentHarness`** extends `AgentHarness` with explicit session lifecycle and turn control:
  - `create_session(opts: SessionCreateOpts) -> Result<SessionInfo, HarnessError>`
  - `submit_turn(req: TurnRequest) -> Result<mpsc::Receiver<HarnessEvent>, HarnessError>`
  - `interrupt(session_id: &str) -> Result<(), HarnessError>`
  - `list_sessions() -> Result<Vec<SessionInfo>, HarnessError>`
  - `close_session(session_id: &str) -> Result<(), HarnessError>`

Simple adapters (`stdio_cli`, `openai_compat`, `home_assistant`) only implement `AgentHarness`. Session-capable adapters such as `hermes_gateway` implement both traits and reuse a cached session ID inside `send_turn` until `session_idle_secs` expires (default `900s`).

## `HarnessRegistry`

`HarnessRegistry` maps string adapter keys to `HarnessFactory` closures (`Arc<dyn Fn(&HarnessConfig) -> Result<Box<dyn AgentHarness>, HarnessError> + Send + Sync>`).

`build_harness(cfg)` delegates to `adapters::build_default_registry()`, which registers:

| Kind | Adapter | Notes |
| --- | --- | --- |
| `stdio_cli` | `StdioCliHarness` | Spawns a command, pipes prompt to stdin, streams stdout lines |
| `openai_compat` | `OpenAiCompatHarness` | Streams SSE chunks from `/v1/chat/completions` |
| `home_assistant` | `HomeAssistantHarness` | Posts to `/api/conversation/process` |
| `hermes_gateway` | `HermesGatewayHarness` | Unix socket `identify` + `session-ticket`, then WebSocket JSON-RPC 2.0 (`hermes-gateway-v1`) |

## `adapter_options`

`HarnessConfig` includes an open-ended `adapter_options: BTreeMap<String, toml::Value>` field (`#[serde(default)]`) so adapters can accept backend-specific TOML settings without adding core config fields for every adapter:

```toml
[harness]
kind = "hermes_gateway"
hermes_home = "~/.hermes"
session_idle_secs = 900

[harness.adapter_options]
surface = "voice-live"
```

## Adding a New Harness Adapter

1. **Create the adapter module** under `crates/deck-harness/src/adapters/<name>.rs`, implement `AgentHarness` (and optionally `SessionHarness`), and add focused unit tests for request/event helpers.
2. **Register the factory** in `crates/deck-harness/src/adapters/mod.rs` inside `build_default_registry()` (and re-export the struct if public).
3. **Wire config kind** (if configurable via TOML): add the variant to `HarnessKind` in `crates/deck-core/src/config.rs` and map it in `harness_kind_key()` inside `crates/deck-harness/src/lib.rs`.
