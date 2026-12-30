import http.server
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest

SCRIPT_PATH = pathlib.Path(__file__).resolve().parent.parent / "deck-ha-mcp"


def load_module():
    loader = importlib.machinery.SourceFileLoader("deck_ha_mcp", str(SCRIPT_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


MOCK_STATES = [
    {
        "entity_id": "light.living_room",
        "state": "on",
        "attributes": {
            "friendly_name": "Living Room Lights",
            "brightness_pct": 80,
            "supported_color_modes": ["brightness"],
            "noisy_extra": "ignored",
        },
        "last_changed": "2026-12-30T00:00:00Z",
        "last_updated": "2026-12-30T00:00:00Z",
    },
    {
        "entity_id": "light.bedroom",
        "state": "off",
        "attributes": {"friendly_name": "Bedroom Light"},
        "last_changed": "2026-12-30T00:00:00Z",
        "last_updated": "2026-12-30T00:00:00Z",
    },
    {
        "entity_id": "switch.fan",
        "state": "on",
        "attributes": {"friendly_name": "Office Fan"},
    },
    {
        "entity_id": "weather.forecast_home",
        "state": "rainy",
        "attributes": {
            "friendly_name": "Forecast Home",
            "temperature": 2.7,
            "temperature_unit": "°C",
            "humidity": 96,
            "wind_speed": 21.2,
            "wind_speed_unit": "km/h",
            "pressure": 1012.3,
            "pressure_unit": "hPa",
        },
    },
]


class MockHAHandler(http.server.BaseHTTPRequestHandler):
    expected_token = "test-ha-secret-token"
    last_service_call: dict | None = None
    get_states_calls: int = 0
    states_override: list[dict] | None = None
    fail_get_states: bool = False

    def log_message(self, format, *args):  # noqa: A002
        return

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == f"Bearer {self.expected_token}"

    def _send_json(self, code: int, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802
        if not self._authorized():
            self._send_json(401, {"message": "unauthorized"})
            return
        if self.path == "/api/states":
            MockHAHandler.get_states_calls += 1
            if MockHAHandler.fail_get_states:
                self._send_json(503, {"message": "service unavailable"})
                return
            payload = (
                MockHAHandler.states_override
                if MockHAHandler.states_override is not None
                else MOCK_STATES
            )
            self._send_json(200, payload)
            return
        if self.path.startswith("/api/states/"):
            eid = self.path.split("/api/states/", 1)[1]
            for item in MOCK_STATES:
                if item["entity_id"] == eid:
                    self._send_json(200, item)
                    return
            self._send_json(404, {"message": "not found"})
            return
        self._send_json(404, {"message": "unknown path"})

    def do_POST(self):  # noqa: N802
        if not self._authorized():
            self._send_json(401, {"message": "unauthorized"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        if self.path.startswith("/api/services/"):
            MockHAHandler.last_service_call = {"path": self.path, "body": body}
            self._send_json(200, [MOCK_STATES[0]])
            return
        self._send_json(404, {"message": "unknown path"})


class TestDeckHaMcp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHAHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.cfg_path = pathlib.Path(cls.tmpdir.name) / "config.toml"
        cls.cfg_path.write_text(
            f'[home_assistant]\nurl = "http://127.0.0.1:{cls.port}"\n'
            f'token = "{MockHAHandler.expected_token}"\n',
            encoding="utf-8",
        )
        cls.client = cls.mod.HomeAssistantClient(config_path=cls.cfg_path)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmpdir.cleanup()

    def setUp(self):
        MockHAHandler.last_service_call = None
        MockHAHandler.get_states_calls = 0
        MockHAHandler.states_override = None
        MockHAHandler.fail_get_states = False

    def test_initialize_and_tools_list(self):
        init_resp = self.mod.handle_rpc_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            },
            self.client,
        )
        self.assertEqual(init_resp["id"], 1)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "deck-home-assistant")
        self.assertEqual(init_resp["result"]["protocolVersion"], "2024-11-05")

        notif = self.mod.handle_rpc_message(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            self.client,
        )
        self.assertIsNone(notif)

        ping_resp = self.mod.handle_rpc_message(
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            self.client,
        )
        self.assertEqual(ping_resp, {"jsonrpc": "2.0", "id": 2, "result": {}})

        list_resp = self.mod.handle_rpc_message(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            self.client,
        )
        names = [t["name"] for t in list_resp["result"]["tools"]]
        self.assertEqual(
            names,
            ["ha_search_entities", "ha_get_state", "ha_call_service", "ha_get_weather"],
        )

    def test_search_entities_compact_and_filters(self):
        is_err, res = self.mod.handle_tool_call(
            self.client,
            "ha_search_entities",
            {"domain": "light", "state": "on"},
        )
        self.assertFalse(is_err)
        self.assertEqual(res["count"], 1)
        ent = res["entities"][0]
        self.assertEqual(ent["entity_id"], "light.living_room")
        self.assertEqual(ent["friendly_name"], "Living Room Lights")
        self.assertEqual(ent["attributes"], {"brightness_pct": 80})

        is_err, res = self.mod.handle_tool_call(
            self.client,
            "ha_search_entities",
            {"query": "office"},
        )
        self.assertFalse(is_err)
        self.assertEqual([e["entity_id"] for e in res["entities"]], ["switch.fan"])

    def test_get_state(self):
        is_err, res = self.mod.handle_tool_call(
            self.client,
            "ha_get_state",
            {"entity_id": "light.bedroom"},
        )
        self.assertFalse(is_err)
        self.assertEqual(res["state"], "off")
        self.assertEqual(res["friendly_name"], "Bedroom Light")

    def test_call_service_normalizes_light_all(self):
        is_err, res = self.mod.handle_tool_call(
            self.client,
            "ha_call_service",
            {"domain": "light", "service": "turn_off", "entity_id": "light.all"},
        )
        self.assertFalse(is_err)
        self.assertTrue(res["ok"])
        self.assertEqual(res["entity_id"], "all")
        self.assertEqual(
            MockHAHandler.last_service_call,
            {"path": "/api/services/light/turn_off", "body": {"entity_id": "all"}},
        )

        # List normalization and extra data fields
        is_err, _ = self.mod.handle_tool_call(
            self.client,
            "ha_call_service",
            {
                "domain": "light",
                "service": "turn_on",
                "entity_id": ["light.living_room", "light.bedroom"],
                "data": {"brightness_pct": 50},
            },
        )
        self.assertFalse(is_err)
        self.assertEqual(
            MockHAHandler.last_service_call,
            {
                "path": "/api/services/light/turn_on",
                "body": {
                    "brightness_pct": 50,
                    "entity_id": ["light.living_room", "light.bedroom"],
                },
            },
        )

        # Omitted entity_id (non-turn_* homeassistant service must not fetch states)
        MockHAHandler.get_states_calls = 0
        is_err, res = self.mod.handle_tool_call(
            self.client,
            "ha_call_service",
            {"domain": "homeassistant", "service": "reload_core_config"},
        )
        self.assertFalse(is_err)
        self.assertEqual(MockHAHandler.get_states_calls, 0)
        self.assertNotIn("summary", res)
        self.assertEqual(
            MockHAHandler.last_service_call,
            {"path": "/api/services/homeassistant/reload_core_config", "body": {}},
        )

    def test_call_service_light_all_returns_post_action_summary(self):
        MockHAHandler.states_override = [
            {"entity_id": "light.living_room", "state": "off", "attributes": {}},
            {"entity_id": "light.bedroom", "state": "off", "attributes": {}},
            {"entity_id": "light.hallway", "state": "on", "attributes": {}},
            {"entity_id": "light.porch", "state": "unavailable", "attributes": {}},
            {"entity_id": "switch.fan", "state": "on", "attributes": {}},
        ]
        is_err, res = self.mod.handle_tool_call(
            self.client,
            "ha_call_service",
            {"domain": "light", "service": "turn_off", "entity_id": "light.all"},
        )
        self.assertFalse(is_err)
        self.assertTrue(res["ok"])
        self.assertEqual(
            MockHAHandler.last_service_call,
            {"path": "/api/services/light/turn_off", "body": {"entity_id": "all"}},
        )
        self.assertEqual(MockHAHandler.get_states_calls, 1)
        self.assertEqual(
            res["summary"],
            {
                "lights_on": 1,
                "lights_off": 2,
                "lights_unavailable": 1,
                "lights_total": 4,
            },
        )
        self.assertNotIn("summary_warning", res)

    def test_call_service_homeassistant_turn_services_include_summary(self):
        for svc in ("turn_on", "turn_off", "toggle"):
            MockHAHandler.get_states_calls = 0
            is_err, res = self.mod.handle_tool_call(
                self.client,
                "ha_call_service",
                {"domain": "homeassistant", "service": svc, "entity_id": "light.living_room"},
            )
            self.assertFalse(is_err)
            self.assertTrue(res["ok"])
            self.assertEqual(MockHAHandler.get_states_calls, 1)
            self.assertEqual(
                res["summary"],
                {
                    "lights_on": 1,
                    "lights_off": 1,
                    "lights_unavailable": 0,
                    "lights_total": 2,
                },
            )

    def test_call_service_summary_failure_does_not_fail_call(self):
        MockHAHandler.fail_get_states = True
        is_err, res = self.mod.handle_tool_call(
            self.client,
            "ha_call_service",
            {"domain": "light", "service": "turn_off", "entity_id": "light.living_room"},
        )
        self.assertFalse(is_err)
        self.assertTrue(res["ok"])
        self.assertEqual(MockHAHandler.get_states_calls, 1)
        self.assertNotIn("summary", res)
        self.assertIn("summary_warning", res)
        self.assertIn("503", res["summary_warning"])

    def test_call_service_non_light_skips_post_action_states(self):
        is_err, res = self.mod.handle_tool_call(
            self.client,
            "ha_call_service",
            {
                "domain": "media_player",
                "service": "media_pause",
                "entity_id": "media_player.living_room",
            },
        )
        self.assertFalse(is_err)
        self.assertTrue(res["ok"])
        self.assertEqual(MockHAHandler.get_states_calls, 0)
        self.assertNotIn("summary", res)
        self.assertNotIn("summary_warning", res)

    def test_get_weather(self):
        is_err, res = self.mod.handle_tool_call(self.client, "ha_get_weather", {})
        self.assertFalse(is_err)
        self.assertEqual(res["entity_id"], "weather.forecast_home")
        self.assertEqual(res["condition"], "rainy")
        self.assertEqual(res["temperature"], 2.7)
        self.assertEqual(res["temperature_unit"], "°C")
        self.assertEqual(res["humidity"], 96)
        self.assertEqual(res["wind_speed"], 21.2)
        self.assertEqual(res["wind_speed_unit"], "km/h")

    def test_stdio_subprocess_roundtrip(self):
        env = os.environ.copy()
        env["DECK_ASSISTANT_CONFIG"] = str(self.cfg_path)
        input_lines = "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "ha_get_weather", "arguments": {}},
                    }
                ),
            ]
        ) + "\n"
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH)],
            input=input_lines,
            text=True,
            capture_output=True,
            env=env,
            timeout=10,
            check=True,
        )
        self.assertEqual(proc.stderr, "")
        self.assertNotIn(MockHAHandler.expected_token, proc.stdout)
        lines = [json.loads(line) for line in proc.stdout.strip().splitlines()]
        self.assertEqual([l["id"] for l in lines], [1, 2, 3])
        weather = json.loads(lines[2]["result"]["content"][0]["text"])
        self.assertEqual(weather["condition"], "rainy")


if __name__ == "__main__":
    unittest.main()
