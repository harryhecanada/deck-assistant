# Custom Avatars

Deck Assistant supports pluggable avatars served directly by `deck-assistantd` on any Linux host / smart display.

## Built-in Avatars

Two avatars are always available:

- `orb` (`kind: "orb"`) — **Ambient Orb**
- `face` (`kind: "face"`) — **Vector Face**

## Installing Custom Avatars

Place each custom avatar in its own subdirectory containing a `manifest.json`:

```text
~/.local/share/deck-assistant/avatars/<id>/manifest.json
```

You can override the directory in config:

```toml
[web]
avatars_dir = "/path/to/avatars"
```

The directory name must match the manifest `id` and cannot contain path separators (`/`, `\`) or `..`.

### `manifest.json`

```json
{
  "id": "my-avatar",
  "name": "My Avatar",
  "kind": "iframe",
  "entry": "index.html",
  "fps_cap": 30,
  "description": "Custom HTML/JS avatar rendered in an iframe."
}
```

Fields:

| Field | Required | Default | Description |
| --- | --- | --- | --- |
| `id` | yes | — | Unique identifier matching the folder name |
| `name` | yes | — | Display name |
| `kind` | yes | — | `"orb"`, `"face"`, `"image_layers"`, `"iframe"`, `"live2d"`, or `"vrm"` |
| `entry` | no | `null` | Relative entry file inside the avatar folder (e.g. `index.html`, `model.vrm`) |
| `fps_cap` | no | `30` | Suggested render FPS cap |
| `description` | no | `""` | Short description |
| `layers` | no | `null` | Relative image paths for `idle`, `listening`, `speaking`, `working`, and optional `emotions` map |

Example `image_layers` manifest:

```json
{
  "id": "pixel-cat",
  "name": "Pixel Cat",
  "kind": "image_layers",
  "layers": {
    "idle": "idle.png",
    "listening": "listening.png",
    "speaking": "speaking.gif",
    "working": "working.png",
    "emotions": {
      "happy": "happy.png",
      "curious": "curious.png",
      "surprised": "surprised.png",
      "sad": "sad.png"
    }
  }
}
```

## HTTP API

- `GET /api/avatars` — returns `{ "active_id": "...", "avatars": [...] }`
- `POST /api/avatar/select` — body `{ "id": "..." }`; validates the ID, updates `active_avatar`, persists it to `~/.local/share/deck-assistant/ui_state.json`, broadcasts a `snapshot` over `/ws`, and returns `{ "active_id": "...", "snapshot": ... }` (`404` if unknown)
- `POST /api/avatar/emotion` — body `{ "emotion": "..." }`; normalizes to lowercase, validates against `ALLOWED_EMOTIONS` (`400` if invalid), updates `avatar_emotion`, broadcasts a `snapshot` over `/ws`, and returns `{ "emotion": "...", "snapshot": ... }`
- `GET /avatars/:id/*path` — serves static files from `<avatars_dir>/<id>/` with canonical path-traversal protection

## Emotion Tags

Assistant replies and `POST /api/tts` text may start with a leading emotion tag (case-insensitive):

`[neutral]`, `[happy]`, `[curious]`, `[working]`, `[sad]`, `[surprised]`, `[thinking]`, `[excited]`

When present, the daemon updates `avatar_emotion` (exposed in `UiSnapshot` and `audio_tick` WebSocket messages) and strips the leading tag from the text sent to TTS.

## `iframe` `postMessage` Contract

For `kind: "iframe"` avatars loaded from `/avatars/<id>/<entry>`, the host UI renders the iframe with an opaque origin (`sandbox="allow-scripts"`) and sends state updates via `window.postMessage`:

```js
iframe.contentWindow.postMessage(
  {
    source: "deck-assistant",
    type: "avatar_state",
    state: "idle",        // "idle" | "listening" | "working" | "speaking" | "error"
    emotion: "neutral",   // allowed emotion tag
    audio_level: 0.0,     // normalized 0.0..1.0
    audio_rms_db: -60.0,  // dBFS
    fps_cap: 30
  },
  "*"
);
```

Note: daemon `assistant_state: "processing"` is normalized to `"working"` in the `avatar_state` payload.

Because `sandbox="allow-scripts"` gives the iframe an opaque origin, the host uses `"*"` as the target origin and includes `source: "deck-assistant"` so the avatar page can filter messages safely:

```js
window.addEventListener("message", (event) => {
  const data = event.data;
  if (!data || data.source !== "deck-assistant" || data.type !== "avatar_state") return;
  // update animation from data.state, data.emotion, data.audio_level, data.audio_rms_db, data.fps_cap
});
```
