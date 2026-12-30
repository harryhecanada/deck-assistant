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

SCRIPT_PATH = pathlib.Path(__file__).resolve().parent.parent / "deck-self-improve-mcp"

EXPECTED_TOOLS = [
    "repo_status",
    "repo_pull",
    "ui_build_deploy",
    "ui_self_test",
    "ui_rollback",
    "core_test_build_deploy",
    "service_status",
    "service_restart",
]


def load_module():
    loader = importlib.machinery.SourceFileLoader("deck_self_improve_mcp", str(SCRIPT_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def init_git_repo(repo_dir: pathlib.Path, filename: str = "README.md", content: str = "hello\n") -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    (repo_dir / filename).write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", filename], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=repo_dir, check=True, capture_output=True)


class StubHTTPHandler(http.server.BaseHTTPRequestHandler):
    routes: dict[str, tuple[int, str, bytes]] = {}
    requested_paths: list[str] = []

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_GET(self):  # noqa: N802
        self.__class__.requested_paths.append(self.path)
        entry = self.__class__.routes.get(self.path)
        if entry is None:
            self.send_response(404)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "9")
            self.end_headers()
            self.wfile.write(b"not found")
            return
        code, content_type, body = entry
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def make_completed(argv: list[str], rc: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=argv, returncode=rc, stdout=stdout, stderr=stderr)


class TestDeckSelfImproveMcp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StubHTTPHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        StubHTTPHandler.routes = {}
        StubHTTPHandler.requested_paths = []
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.core_dir = self.root / "deck-assistant"
        self.ui_dir_repo = self.root / "deck-assistant-ui-wasm"
        self.mic_dir = self.root / "deck-mic-pipeline"
        self.huahua_dir = self.root / "huahua"
        self.live_ui_dir = self.root / "live-ui"
        self.bin_dir = self.root / "bin"
        self.env = {
            "DECK_REPO_CORE": str(self.core_dir),
            "DECK_REPO_UI": str(self.ui_dir_repo),
            "DECK_REPO_MIC": str(self.mic_dir),
            "DECK_REPO_HUAHUA": str(self.huahua_dir),
            "DECK_UI_DIR": str(self.live_ui_dir),
            "DECK_BIN_DIR": str(self.bin_dir),
            "DECK_API_BASE": f"http://127.0.0.1:{self.port}",
            "HUAHUA_UI_URL": "http://127.0.0.1:1",
        }

    def tearDown(self):
        self._tmp.cleanup()

    def _runner(self, cmd_runner=None, env=None, health_retries=1):
        return self.mod.SelfImproveRunner(
            env=self.env if env is None else env,
            cmd_runner=cmd_runner,
            http_timeout=2.0,
            health_retries=health_retries,
            health_retry_delay=0.0,
        )

    def test_initialize_ping_and_tools_list(self):
        runner = self._runner()
        init_resp = self.mod.handle_rpc_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05"},
            },
            runner,
        )
        self.assertEqual(init_resp["id"], 1)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "deck-self-improve")
        self.assertEqual(init_resp["result"]["protocolVersion"], "2024-11-05")

        self.assertIsNone(
            self.mod.handle_rpc_message(
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                runner,
            )
        )

        ping_resp = self.mod.handle_rpc_message(
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            runner,
        )
        self.assertEqual(ping_resp, {"jsonrpc": "2.0", "id": 2, "result": {}})

        list_resp = self.mod.handle_rpc_message(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            runner,
        )
        tools = list_resp["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], EXPECTED_TOOLS)
        for tool in tools:
            schema = tool["inputSchema"]
            self.assertEqual(schema["type"], "object")
            self.assertIsInstance(schema["properties"], dict)
            self.assertIs(schema["additionalProperties"], False)

    def test_rejects_unknown_tool_invalid_repo_and_disallowed_service(self):
        calls = []

        def recording_runner(argv, cwd, timeout):
            calls.append((argv, cwd))
            return make_completed(argv, 0)

        runner = self._runner(cmd_runner=recording_runner)

        is_err, res = self.mod.handle_tool_call(runner, "shell_exec", {"cmd": "id"})
        self.assertTrue(is_err)
        self.assertIn("unknown tool", res["error"])

        is_err, res = self.mod.handle_tool_call(runner, "repo_status", {"repo": "../etc"})
        self.assertTrue(is_err)
        self.assertIn("unknown repo", res["error"])

        is_err, res = self.mod.handle_tool_call(runner, "repo_pull", {"repo": "huahua"})
        self.assertTrue(is_err)
        self.assertIn("not pullable", res["error"])

        is_err, res = self.mod.handle_tool_call(runner, "repo_pull", {"repo": "bogus"})
        self.assertTrue(is_err)
        self.assertIn("not pullable", res["error"])

        for bad_service in (
            "sshd.service",
            "deck-assistant-voice.service; rm -rf /",
            "../evil.service",
            "",
        ):
            is_err, res = self.mod.handle_tool_call(
                runner, "service_restart", {"service": bad_service}
            )
            self.assertTrue(is_err, f"expected rejection for {bad_service!r}")

        self.assertEqual(calls, [], "rejected calls must never invoke subprocess")

    def test_repo_status_temp_git_repos_and_non_git_dir(self):
        init_git_repo(self.core_dir)
        (self.core_dir / "dirty.txt").write_text("x\n", encoding="utf-8")
        self.huahua_dir.mkdir(parents=True)

        runner = self._runner()
        is_err, all_res = self.mod.handle_tool_call(runner, "repo_status", {})
        self.assertFalse(is_err)
        self.assertIn("core", all_res["repos"])
        self.assertIn("huahua", all_res["repos"])
        self.assertEqual(all_res["missing"], ["ui", "mic"])
        self.assertTrue(all_res["repos"]["core"]["is_git_repo"])
        self.assertIn("dirty.txt", all_res["repos"]["core"]["status"])
        self.assertIn("initial commit", all_res["repos"]["core"]["log"])
        self.assertFalse(all_res["repos"]["huahua"]["is_git_repo"])

        is_err, one_res = self.mod.handle_tool_call(runner, "repo_status", {"repo": "core"})
        self.assertFalse(is_err)
        self.assertEqual(one_res["repo"], "core")
        self.assertTrue(one_res["ok"])

        is_err, missing_res = self.mod.handle_tool_call(runner, "repo_status", {"repo": "mic"})
        self.assertTrue(is_err)
        self.assertIn("does not exist", missing_res["error"])

        is_err, empty_res = self.mod.handle_tool_call(runner, "repo_status", {"repo": ""})
        self.assertTrue(is_err)
        self.assertIn("must not be empty", empty_res["error"])

        # Aggregate ok reflects per-repo failure
        def failing_git(argv, cwd, timeout):
            return make_completed(argv, 128, stderr="fatal: corrupt repo")

        is_err, bad_all = self.mod.handle_tool_call(
            self._runner(cmd_runner=failing_git), "repo_status", {}
        )
        self.assertTrue(is_err)
        self.assertFalse(bad_all["ok"])

    def test_repo_pull_real_ff_and_non_git_rejection(self):
        # Non-git directory among pullable keys is rejected
        self.mic_dir.mkdir(parents=True)
        runner = self._runner()
        is_err, res = self.mod.handle_tool_call(runner, "repo_pull", {"repo": "mic"})
        self.assertTrue(is_err)
        self.assertIn("not a git repository", res["error"])

        # Real ff-only pull from a local bare remote
        remote_dir = self.root / "remote.git"
        subprocess.run(
            ["git", "init", "--bare", "-b", "main", str(remote_dir)],
            check=True,
            capture_output=True,
        )
        init_git_repo(self.core_dir)
        subprocess.run(
            ["git", "remote", "add", "origin", str(remote_dir)],
            cwd=self.core_dir,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "push", "-u", "origin", "main"],
            cwd=self.core_dir,
            check=True,
            capture_output=True,
        )

        # Advance remote via a second clone
        other = self.root / "other"
        subprocess.run(["git", "clone", str(remote_dir), str(other)], check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=other, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=other, check=True, capture_output=True)
        (other / "new.txt").write_text("updated\n", encoding="utf-8")
        subprocess.run(["git", "add", "new.txt"], cwd=other, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "second commit"], cwd=other, check=True, capture_output=True)
        subprocess.run(["git", "push", "origin", "main"], cwd=other, check=True, capture_output=True)

        is_err, pull_res = self.mod.handle_tool_call(runner, "repo_pull", {"repo": "core"})
        self.assertFalse(is_err)
        self.assertTrue(pull_res["ok"])
        self.assertEqual((self.core_dir / "new.txt").read_text(encoding="utf-8"), "updated\n")

    def test_ui_build_deploy_preserves_assets_and_rollback(self):
        # Set up repo dist and live UI
        self.ui_dir_repo.mkdir(parents=True)
        dist = self.ui_dir_repo / "dist"
        dist.mkdir()
        (dist / "index.html").write_text("<html>new</html>", encoding="utf-8")
        (dist / "app-new.js").write_text("console.log('new');", encoding="utf-8")
        (dist / "assets").mkdir()
        (dist / "assets" / "avatar.png").write_text("dist-overwrite", encoding="utf-8")
        (dist / "assets" / "icon.png").write_text("new-icon", encoding="utf-8")

        self.live_ui_dir.mkdir(parents=True)
        (self.live_ui_dir / "index.html").write_text("<html>old</html>", encoding="utf-8")
        (self.live_ui_dir / "app-old.js").write_text("console.log('old');", encoding="utf-8")
        (self.live_ui_dir / "assets").mkdir()
        (self.live_ui_dir / "assets" / "avatar.png").write_text("keep-me", encoding="utf-8")

        calls = []

        def mock_trunk(argv, cwd, timeout):
            calls.append((argv, cwd))
            return make_completed(argv, 0, stdout="trunk ok")

        runner = self._runner(cmd_runner=mock_trunk)
        is_err, res = self.mod.handle_tool_call(
            runner, "ui_build_deploy", {"preserve_assets": True}
        )
        self.assertFalse(is_err)
        self.assertTrue(res["backup_created"])
        self.assertEqual(calls, [(["trunk", "build", "--release"], self.ui_dir_repo)])

        backup_dir = pathlib.Path(res["backup_path"])
        self.assertEqual((backup_dir / "index.html").read_text(encoding="utf-8"), "<html>old</html>")
        self.assertEqual((backup_dir / "app-old.js").read_text(encoding="utf-8"), "console.log('old');")
        self.assertEqual((self.live_ui_dir / "index.html").read_text(encoding="utf-8"), "<html>new</html>")
        self.assertFalse((self.live_ui_dir / "app-old.js").exists())
        self.assertEqual((self.live_ui_dir / "assets" / "avatar.png").read_text(encoding="utf-8"), "keep-me")
        self.assertEqual((self.live_ui_dir / "assets" / "icon.png").read_text(encoding="utf-8"), "new-icon")

        # Rollback restores previous UI
        is_err, rb_res = self.mod.handle_tool_call(runner, "ui_rollback", {})
        self.assertFalse(is_err)
        self.assertTrue(rb_res["ok"])
        self.assertEqual((self.live_ui_dir / "index.html").read_text(encoding="utf-8"), "<html>old</html>")
        self.assertTrue((self.live_ui_dir / "app-old.js").exists())
        self.assertFalse((self.live_ui_dir / "app-new.js").exists())

        # Rollback errors cleanly when no backup exists
        empty_env = dict(self.env, DECK_UI_DIR=str(self.root / "no-backup-ui"))
        is_err, rb_err = self.mod.handle_tool_call(self._runner(env=empty_env), "ui_rollback", {})
        self.assertTrue(is_err)
        self.assertIn("no UI backup found", rb_err["error"])

        # preserve_assets=False replaces assets/ with dist/assets/
        is_err, res_np = self.mod.handle_tool_call(
            runner, "ui_build_deploy", {"preserve_assets": False}
        )
        self.assertFalse(is_err)
        self.assertTrue(res_np["ok"])
        self.assertEqual(
            (self.live_ui_dir / "assets" / "avatar.png").read_text(encoding="utf-8"),
            "dist-overwrite",
        )

    def test_ui_build_deploy_stops_on_failed_trunk(self):
        self.ui_dir_repo.mkdir(parents=True)
        self.live_ui_dir.mkdir(parents=True)
        (self.live_ui_dir / "index.html").write_text("<html>intact</html>", encoding="utf-8")

        def failing_trunk(argv, cwd, timeout):
            return make_completed(argv, 1, stderr="compile error")

        runner = self._runner(cmd_runner=failing_trunk)
        is_err, res = self.mod.handle_tool_call(runner, "ui_build_deploy", {})
        self.assertTrue(is_err)
        self.assertEqual(res["stage"], "build")
        self.assertEqual((self.live_ui_dir / "index.html").read_text(encoding="utf-8"), "<html>intact</html>")

    def test_ui_build_deploy_rejects_symlinked_dist_root(self):
        self.ui_dir_repo.mkdir(parents=True)
        outside = self.root / "outside-dist"
        outside.mkdir()
        (outside / "index.html").write_text("<html>evil</html>", encoding="utf-8")
        (self.ui_dir_repo / "dist").symlink_to(outside)

        runner = self._runner(cmd_runner=lambda argv, cwd, timeout: make_completed(argv, 0))
        is_err, res = self.mod.handle_tool_call(runner, "ui_build_deploy", {})
        self.assertTrue(is_err)
        self.assertIn("symlink", res["error"])
        self.assertFalse(self.live_ui_dir.exists())

    def test_ui_build_deploy_preserves_prior_backup_on_staging_error(self):
        self.ui_dir_repo.mkdir(parents=True)
        (self.ui_dir_repo / "dist").mkdir()
        (self.ui_dir_repo / "dist" / "index.html").write_text("<html>new</html>", encoding="utf-8")

        self.live_ui_dir.mkdir(parents=True)
        (self.live_ui_dir / "index.html").write_text("<html>live</html>", encoding="utf-8")

        backup_dir = self.root / "live-ui.bak.self_improve"
        backup_dir.mkdir(parents=True)
        (backup_dir / "index.html").write_text("<html>prior-backup</html>", encoding="utf-8")

        runner = self._runner(cmd_runner=lambda argv, cwd, timeout: make_completed(argv, 0))
        orig_copytree = self.mod.shutil.copytree

        def fail_stage(src, dst, *args, **kwargs):
            if ".stage." in str(dst):
                raise OSError("simulated disk full during staging")
            return orig_copytree(src, dst, *args, **kwargs)

        self.mod.shutil.copytree = fail_stage
        try:
            is_err, res = self.mod.handle_tool_call(runner, "ui_build_deploy", {})
        finally:
            self.mod.shutil.copytree = orig_copytree

        self.assertTrue(is_err)
        self.assertIn("simulated disk full", res["error"])
        self.assertEqual((backup_dir / "index.html").read_text(encoding="utf-8"), "<html>prior-backup</html>")
        self.assertEqual((self.live_ui_dir / "index.html").read_text(encoding="utf-8"), "<html>live</html>")

    def test_ui_dir_rejects_dotdot_final_segment(self):
        bad_env = dict(self.env, DECK_UI_DIR=str(self.root / "foo" / ".."))
        is_err, res = self.mod.handle_tool_call(self._runner(env=bad_env), "ui_rollback", {})
        self.assertTrue(is_err)
        self.assertIn("invalid UI directory", res["error"])

    def test_ui_self_test_asset_extraction_and_path_traversal_filtering(self):
        self.live_ui_dir.mkdir(parents=True)
        (self.live_ui_dir / "index.html").write_text(
            """<!doctype html>
<html>
<head>
  <link rel="stylesheet" href="/styles-1b56f482bc1e81c.css">
  <link rel="stylesheet" href="./style.css">
  <link rel="stylesheet" href="../secret.css">
  <link rel="stylesheet" href="/../etc/passwd">
  <link rel="stylesheet" href="https://cdn.example.com/ext.css">
  <link rel="stylesheet" href="//evil.com/x.js">
  <link rel="preload" href="assets/app_bg.wasm?v=1" as="fetch">
  <script src="assets/%2e%2e/traversal.js"></script>
  <script src="app.js?bad=../escape"></script>
  <script type="module">
    import init from './mod.js';
    init('../escape.wasm');
  </script>
</head>
</html>
""",
            encoding="utf-8",
        )
        StubHTTPHandler.routes = {
            "/api/health": (200, "application/json", b'{"ok":true}'),
            "/styles-1b56f482bc1e81c.css": (200, "text/css", b"body{}"),
            "/style.css": (200, "text/css", b"body{}"),
            "/assets/app_bg.wasm": (200, "application/wasm", b"\x00asm"),
            "/mod.js": (200, "application/javascript", b""),
        }

        runner = self._runner()
        is_err, res = self.mod.handle_tool_call(runner, "ui_self_test", {})
        self.assertTrue(is_err, "rejected_assets must fail ui_self_test")
        self.assertFalse(res["ok"])
        self.assertTrue(res["health"]["ok"])
        self.assertFalse(res["huahua_ui"]["active"])
        self.assertTrue(res["huahua_ui"]["non_fatal"])

        checked = [a["asset"] for a in res["assets_checked"]]
        self.assertEqual(checked, ["styles-1b56f482bc1e81c.css", "style.css", "assets/app_bg.wasm", "mod.js"])
        self.assertTrue(all(a["ok"] for a in res["assets_checked"]))

        rejected_raw = {r["raw"] for r in res["rejected_assets"]}
        self.assertEqual(
            rejected_raw,
            {
                "../secret.css",
                "/../etc/passwd",
                "https://cdn.example.com/ext.css",
                "//evil.com/x.js",
                "assets/%2e%2e/traversal.js",
                "app.js?bad=../escape",
                "../escape.wasm",
            },
        )
        self.assertEqual(
            StubHTTPHandler.requested_paths,
            ["/api/health", "/styles-1b56f482bc1e81c.css", "/style.css", "/assets/app_bg.wasm", "/mod.js"],
        )

    def test_ui_self_test_root_relative_pass_empty_missing_and_symlink(self):
        StubHTTPHandler.routes = {
            "/api/health": (200, "application/json", b'{"ok":true}'),
            "/styles-abc.css": (200, "text/css", b"body{}"),
            "/deck-assistant-ui-wasm-abc.js": (200, "application/javascript", b""),
            "/deck-assistant-ui-wasm-abc_bg.wasm": (200, "application/wasm", b"\x00asm"),
        }
        runner = self._runner()

        # Missing index.html
        is_err, res = self.mod.handle_tool_call(runner, "ui_self_test", {})
        self.assertTrue(is_err)
        self.assertFalse(res["ok"])
        self.assertIn("index.html not found", res["index_error"])

        # Symlinked index.html
        self.live_ui_dir.mkdir(parents=True)
        outside_html = self.root / "outside.html"
        outside_html.write_text('<link rel="stylesheet" href="/styles-abc.css">', encoding="utf-8")
        index_path = self.live_ui_dir / "index.html"
        index_path.symlink_to(outside_html)
        is_err, res = self.mod.handle_tool_call(runner, "ui_self_test", {})
        self.assertTrue(is_err)
        self.assertFalse(res["ok"])
        self.assertIn("symlink", res["index_error"])
        index_path.unlink()

        # Empty asset list must NOT silently pass
        index_path.write_text("<html><body>no assets</body></html>", encoding="utf-8")
        is_err, res = self.mod.handle_tool_call(runner, "ui_self_test", {})
        self.assertTrue(is_err)
        self.assertFalse(res["ok"])
        self.assertIn("no valid local", res["assets_error"])

        # Clean Trunk root-relative HTML passes
        index_path.write_text(
            """<html><head>
            <link rel="stylesheet" href="/styles-abc.css">
            <link rel="preload" href="/deck-assistant-ui-wasm-abc_bg.wasm" as="fetch">
            <script type="module">import init from '/deck-assistant-ui-wasm-abc.js';</script>
            </head></html>""",
            encoding="utf-8",
        )
        is_err, res = self.mod.handle_tool_call(runner, "ui_self_test", {})
        self.assertFalse(is_err)
        self.assertTrue(res["ok"])
        self.assertEqual(res["rejected_assets"], [])
        self.assertEqual(
            [a["asset"] for a in res["assets_checked"]],
            ["styles-abc.css", "deck-assistant-ui-wasm-abc_bg.wasm", "deck-assistant-ui-wasm-abc.js"],
        )

    def test_core_test_build_deploy_stops_on_test_failure(self):
        self.core_dir.mkdir(parents=True)
        self.bin_dir.mkdir(parents=True)
        existing_bin = self.bin_dir / "deck-assistantd"
        existing_bin.write_text("old-bin", encoding="utf-8")

        calls = []

        def failing_test(argv, cwd, timeout):
            calls.append(argv)
            return make_completed(argv, 101, stderr="test failed")

        runner = self._runner(cmd_runner=failing_test)
        is_err, res = self.mod.handle_tool_call(runner, "core_test_build_deploy", {})
        self.assertTrue(is_err)
        self.assertEqual(res["stage"], "test")
        self.assertEqual(calls, [["cargo", "test", "--workspace"]])
        self.assertEqual(existing_bin.read_text(encoding="utf-8"), "old-bin")
        self.assertFalse((self.bin_dir / "deck-assistantd.bak.self_improve").exists())

    def test_core_test_build_deploy_success_path(self):
        rel_dir = self.core_dir / "target" / "release"
        rel_dir.mkdir(parents=True)
        new_bin = rel_dir / "deck-assistantd"
        new_bin.write_text("new-bin", encoding="utf-8")
        new_bin.chmod(0o755)

        self.bin_dir.mkdir(parents=True)
        live_bin = self.bin_dir / "deck-assistantd"
        live_bin.write_text("old-bin", encoding="utf-8")
        live_bin.chmod(0o755)

        StubHTTPHandler.routes = {"/api/health": (200, "application/json", b'{"ok":true}')}
        calls = []

        def ok_runner(argv, cwd, timeout):
            calls.append(argv)
            return make_completed(argv, 0, stdout="ok")

        runner = self._runner(cmd_runner=ok_runner)
        is_err, res = self.mod.handle_tool_call(runner, "core_test_build_deploy", {})
        self.assertFalse(is_err)
        self.assertTrue(res["ok"])
        self.assertTrue(res["backup_created"])
        self.assertEqual(live_bin.read_text(encoding="utf-8"), "new-bin")
        self.assertEqual(
            (self.bin_dir / "deck-assistantd.bak.self_improve").read_text(encoding="utf-8"),
            "old-bin",
        )
        self.assertEqual(
            calls,
            [
                ["cargo", "test", "--workspace"],
                ["cargo", "build", "--release", "--bin", "deck-assistantd", "--bin", "deck-assistant"],
                ["systemctl", "--user", "restart", "deck-assistant-voice.service"],
            ],
        )

    def test_core_test_build_deploy_health_failure(self):
        rel_dir = self.core_dir / "target" / "release"
        rel_dir.mkdir(parents=True)
        new_bin = rel_dir / "deck-assistantd"
        new_bin.write_text("new-bin", encoding="utf-8")
        new_bin.chmod(0o755)

        StubHTTPHandler.routes = {"/api/health": (503, "application/json", b'{"ok":false}')}
        runner = self._runner(
            cmd_runner=lambda argv, cwd, timeout: make_completed(argv, 0),
            health_retries=2,
        )
        is_err, res = self.mod.handle_tool_call(runner, "core_test_build_deploy", {})
        self.assertTrue(is_err)
        self.assertFalse(res["ok"])
        self.assertEqual(res["stage"], "health")
        self.assertEqual(res["health"]["status"], 503)
        self.assertEqual(self.mod.DEFAULT_HEALTH_RETRIES, 24)
        self.assertEqual(self.mod.DEFAULT_HEALTH_RETRY_DELAY, 0.5)

    def test_service_status_and_allowlisted_restart(self):
        calls = []

        def mock_systemctl(argv, cwd, timeout):
            calls.append(argv)
            if argv[2] == "is-active":
                unit = argv[3]
                if unit == "deck-assistant-voice.service":
                    return make_completed(argv, 0, stdout="active\n")
                return make_completed(argv, 3, stdout="inactive\n")
            return make_completed(argv, 0)

        runner = self._runner(cmd_runner=mock_systemctl)
        is_err, status_res = self.mod.handle_tool_call(runner, "service_status", {})
        self.assertFalse(is_err)
        self.assertTrue(status_res["services"]["deck-assistant-voice.service"]["active"])
        self.assertFalse(status_res["services"]["huahua-ui.service"]["active"])
        self.assertEqual(len(status_res["services"]), 6)

        is_err, restart_res = self.mod.handle_tool_call(
            runner, "service_restart", {"service": "huahua-ui.service"}
        )
        self.assertFalse(is_err)
        self.assertTrue(restart_res["ok"])
        self.assertIn(["systemctl", "--user", "restart", "huahua-ui.service"], calls)

    def test_stdio_subprocess_roundtrip(self):
        env = os.environ.copy()
        env.update(self.env)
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
                        "params": {"name": "service_restart", "arguments": {"service": "sshd.service"}},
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
        lines = [json.loads(line) for line in proc.stdout.strip().splitlines()]
        self.assertEqual([l["id"] for l in lines], [1, 2, 3])
        self.assertEqual(len(lines[1]["result"]["tools"]), 8)
        self.assertTrue(lines[2]["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
