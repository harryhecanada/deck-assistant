"""Unit tests for speech_worker pure helpers (ASR preprocessing, SSE, hybrid routing)."""
from __future__ import annotations

import base64
import io
import json
import math
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import speech_worker as sw  # noqa: E402


class TestPreprocessForAsr(unittest.TestCase):
    def test_empty_returns_empty_float32(self) -> None:
        out = sw.preprocess_for_asr(np.zeros(0, dtype=np.float32))
        self.assertEqual(out.size, 0)
        self.assertEqual(out.dtype, np.float32)

    def test_dc_removal_and_padding(self) -> None:
        sr = 16000
        raw = np.full(sr, 0.25, dtype=np.float32)
        out = sw.preprocess_for_asr(raw, sr=sr, pad_ms=200.0)
        self.assertEqual(out.size, sr + 2 * 3200)
        self.assertTrue(np.all(out[:3200] == 0.0))
        self.assertTrue(np.all(out[-3200:] == 0.0))
        self.assertLess(abs(float(np.mean(out[3200:-3200]))), 1e-4)

    def test_hpf_attenuates_30hz_vs_500hz(self) -> None:
        sr = 16000
        t = np.arange(sr, dtype=np.float32) / sr
        low = 0.05 * np.sin(2.0 * math.pi * 30.0 * t)
        mid = 0.05 * np.sin(2.0 * math.pi * 500.0 * t)
        out_low = sw._highpass_1pole(low, sr, 80.0)
        out_mid = sw._highpass_1pole(mid, sr, 80.0)
        # Compare steady-state middle segment to avoid startup transient.
        low_rms = float(np.sqrt(np.mean(out_low[sr // 4 :] ** 2)))
        mid_rms = float(np.sqrt(np.mean(out_mid[sr // 4 :] ** 2)))
        in_rms = float(np.sqrt(np.mean(low[sr // 4 :] ** 2)))
        self.assertLess(low_rms / in_rms, 0.45)
        self.assertGreater(mid_rms / in_rms, 0.90)

    def test_silence_not_amplified(self) -> None:
        sr = 16000
        rng = np.random.default_rng(0)
        noise = (rng.standard_normal(sr) * 0.0005).astype(np.float32)
        out = sw.preprocess_for_asr(noise, sr=sr, floor_rms=0.004, pad_ms=0.0)
        rms_out = float(np.sqrt(np.mean(out * out)))
        self.assertLess(rms_out, 0.001)

    def test_quiet_speech_boosted_cleanly(self) -> None:
        sr = 16000
        t = np.arange(sr, dtype=np.float32) / sr
        # RMS ~0.005 sine wave at 500 Hz
        quiet = (0.005 * math.sqrt(2.0) * np.sin(2.0 * math.pi * 500.0 * t)).astype(np.float32)
        out = sw.preprocess_for_asr(quiet, sr=sr, target_rms=0.05, floor_rms=0.004, max_gain=10.0, pad_ms=200.0)
        core = out[3200:-3200]
        rms_out = float(np.sqrt(np.mean(core * core)))
        self.assertAlmostEqual(rms_out, 0.05, delta=0.008)
        self.assertLessEqual(float(np.max(np.abs(out))), 0.85 + 1e-6)

    def test_peak_clamped_to_085(self) -> None:
        sr = 16000
        x = np.zeros(sr, dtype=np.float32)
        # Moderate RMS (0.014) with a huge transient spike (1.0)
        t = np.arange(sr, dtype=np.float32) / sr
        x += (0.01 * np.sin(2.0 * math.pi * 500.0 * t)).astype(np.float32)
        x[sr // 2] = 1.0
        out = sw.preprocess_for_asr(x, sr=sr, target_rms=0.05, max_gain=10.0, peak_limit=0.85, pad_ms=0.0)
        self.assertLessEqual(float(np.max(np.abs(out))), 0.85 + 1e-6)


class TestSseParser(unittest.TestCase):
    def test_parses_all_voice_turn_events(self) -> None:
        lines = [
            b": keep-alive\n",
            b"\n",
            b"event: emotion\n",
            b'data: {"emotion":"happy"}\n',
            b"\n",
            b"event: delta\n",
            b'data: {"delta":"\xe4\xbd\xa0\xe5\xa5\xbd"}\n',
            b"\n",
            b"event: clause\n",
            b'data: {"clause":"\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x81","index":0}\n',
            b"\n",
            b"event: done\n",
            b'data: {"turn_id":42,"handled_locally":false,"emotion":"happy","reply":"\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x81"}\n',
            b"\n",
            b"event: error\n",
            b'data: {"error":"boom"}\n',
            b"\n",
        ]
        events = list(sw.iter_sse_events(lines))
        self.assertEqual(
            [e for e, _ in events],
            ["emotion", "delta", "clause", "done", "error"],
        )
        self.assertEqual(events[0][1]["emotion"], "happy")
        self.assertEqual(events[1][1]["delta"], "你好")
        self.assertEqual(events[2][1]["clause"], "你好！")
        self.assertEqual(events[3][1]["turn_id"], 42)
        self.assertEqual(events[4][1]["error"], "boom")

    def test_skips_malformed_json(self) -> None:
        lines = [
            "event: delta\n",
            "data: {not json}\n",
            "\n",
            "event: done\n",
            'data: {"reply":"ok"}\n',
            "\n",
        ]
        events = list(sw.iter_sse_events(lines))
        self.assertEqual(events, [("done", {"reply": "ok"})])


class TestHybridRouting(unittest.TestCase):
    def test_tiers(self) -> None:
        self.assertEqual(
            sw.select_hybrid_tier(0.95, bias_prob=0.25, auto_trigger_prob=0.90, has_loose=True),
            "auto",
        )
        self.assertEqual(
            sw.select_hybrid_tier(0.30, bias_prob=0.25, auto_trigger_prob=0.0, has_loose=True),
            "loose",
        )
        self.assertEqual(
            sw.select_hybrid_tier(0.10, bias_prob=0.25, auto_trigger_prob=0.0, has_loose=True),
            "strict",
        )
        self.assertEqual(
            sw.select_hybrid_tier(0.80, bias_prob=0.25, auto_trigger_prob=0.0, has_loose=False),
            "strict",
        )

    def test_parse_dualmic_prob(self) -> None:
        self.assertAlmostEqual(sw.parse_dualmic_prob("WAKE ts=1.2 prob=0.432 rms=0.01"), 0.432)
        self.assertEqual(sw.parse_dualmic_prob("WAKE no prob"), 0.0)

    def test_ws_guid_rfc6455_vector(self) -> None:
        import base64
        import hashlib

        key = "dGhlIHNhbXBsZSBub25jZQ=="
        accept = base64.b64encode(hashlib.sha1((key + sw.WS_GUID).encode("ascii")).digest()).decode("ascii")
        self.assertEqual(accept, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")


class TestBargeInAndWsTransitions(unittest.TestCase):
    def test_barge_in_defaults(self) -> None:
        self.assertEqual(sw.BARGE_IN_RMS, 0.033)
        self.assertEqual(sw.BARGE_IN_CHUNKS, 12)

    def test_barge_in_params_curve_recalibrated(self) -> None:
        self.assertAlmostEqual(float(sw.barge_in_params_from_sensitivity(0)["barge_in_rms"]), 0.060, places=6)
        self.assertAlmostEqual(float(sw.barge_in_params_from_sensitivity(50)["barge_in_rms"]), 0.033, places=6)
        self.assertAlmostEqual(float(sw.barge_in_params_from_sensitivity(100)["barge_in_rms"]), 0.006, places=6)

    def test_initial_listening_snapshot_does_not_trigger(self) -> None:
        self.assertFalse(sw.should_trigger_external_listen(None, "listening"))
        self.assertFalse(sw.should_trigger_external_listen(None, "idle"))
        self.assertFalse(sw.should_trigger_external_listen("listening", "listening"))
        self.assertFalse(sw.should_trigger_external_listen("speaking", "listening"))
        self.assertTrue(sw.should_trigger_external_listen("idle", "listening"))


class TestLocalTtsSelection(unittest.TestCase):
    def _make_tree(self, root: Path, *, melo: bool = False, matcha: bool = False) -> tuple[Path, Path, Path, Path]:
        melo_dir = root / "melo"
        matcha_dir = root / "matcha"
        matcha_vocoder = root / "vocos-22khz-univ.onnx"
        aishell_dir = root / "aishell3"
        melo_dir.mkdir()
        matcha_dir.mkdir()
        aishell_dir.mkdir()
        if melo:
            (melo_dir / "model.onnx").write_bytes(b"melo")
        if matcha:
            (matcha_dir / "model-steps-3.onnx").write_bytes(b"matcha")
            matcha_vocoder.write_bytes(b"vocoder")
        return melo_dir, matcha_dir, matcha_vocoder, aishell_dir

    def test_auto_prefers_melo_over_matcha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            melo, matcha, vocoder, aishell = self._make_tree(Path(tmp), melo=True, matcha=True)
            self.assertEqual(sw._select_local_tts_backend("auto", melo, matcha, vocoder, aishell), "melo")

    def test_auto_falls_back_to_matcha_when_melo_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            melo, matcha, vocoder, aishell = self._make_tree(Path(tmp), melo=False, matcha=True)
            self.assertEqual(sw._select_local_tts_backend("auto", melo, matcha, vocoder, aishell), "matcha")

    def test_auto_falls_back_to_aishell3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            melo, matcha, vocoder, aishell = self._make_tree(Path(tmp), melo=False, matcha=False)
            self.assertEqual(sw._select_local_tts_backend("auto", melo, matcha, vocoder, aishell), "aishell3")

    def test_explicit_matcha_when_melo_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            melo, matcha, vocoder, aishell = self._make_tree(Path(tmp), melo=True, matcha=True)
            self.assertEqual(sw._select_local_tts_backend("matcha", melo, matcha, vocoder, aishell), "matcha")

    def test_explicit_aishell3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            melo, matcha, vocoder, aishell = self._make_tree(Path(tmp), melo=True, matcha=True)
            self.assertEqual(sw._select_local_tts_backend("aishell3", melo, matcha, vocoder, aishell), "aishell3")

    def test_explicit_melo_missing_falls_back_to_matcha(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            melo, matcha, vocoder, aishell = self._make_tree(Path(tmp), melo=False, matcha=True)
            self.assertEqual(sw._select_local_tts_backend("melo", melo, matcha, vocoder, aishell), "matcha")

    def test_unknown_value_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            melo, matcha, vocoder, aishell = self._make_tree(Path(tmp), melo=True, matcha=True)
            self.assertEqual(sw._select_local_tts_backend("unknown", melo, matcha, vocoder, aishell), "melo")

    def test_local_tts_source(self) -> None:
        self.assertEqual(sw._local_tts_source(44100), "melo")
        self.assertEqual(sw._local_tts_source(22050), "matcha")
        self.assertEqual(sw._local_tts_source(8000), "local")

    def test_local_tts_params_44k_and_single_speaker(self) -> None:
        self.assertEqual(sw._local_tts_params(types.SimpleNamespace(sample_rate=44100, num_speakers=1)), (0, 1.0))
        self.assertEqual(sw._local_tts_params(types.SimpleNamespace(sample_rate=44100, num_speakers=4)), (0, 1.0))
        self.assertEqual(sw._local_tts_params(types.SimpleNamespace(sample_rate=8000, num_speakers=1)), (0, 1.0))
        self.assertEqual(sw._local_tts_params(types.SimpleNamespace(sample_rate=8000, num_speakers=174)), (sw.TTS_SID, 1.08))


class TestQwenTtsHelpers(unittest.TestCase):
    @staticmethod
    def _to_s16_bytes(samples: np.ndarray) -> bytes:
        return (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    @staticmethod
    def _from_s16_bytes(pcm: bytes) -> np.ndarray:
        return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0

    def test_declick_strips_leading_pop_and_fades_in(self) -> None:
        sr = 24000
        pop = np.full(int(sr * 0.050), 0.35, dtype=np.float32)
        valley = np.full(int(sr * 0.015), 0.002, dtype=np.float32)
        speech = np.full(int(sr * 0.100), 0.25, dtype=np.float32)
        raw = self._to_s16_bytes(np.concatenate([pop, valley, speech]))

        out_bytes = sw.declick_leading_pcm(raw, sr=sr, max_skip_ms=70.0, fade_ms=15.0)
        out = self._from_s16_bytes(out_bytes)

        expected_samples = len(valley) + len(speech)
        self.assertEqual(out.size, expected_samples)
        self.assertEqual(int.from_bytes(out_bytes[:2], "little", signed=True), 0)
        # Speech segment (after the 15 ms valley fade-in) should be preserved intact.
        self.assertAlmostEqual(float(np.mean(out[len(valley) :])), 0.25, delta=1e-3)

    def test_declick_preserves_clean_speech_with_fade_only(self) -> None:
        sr = 24000
        t = np.arange(int(sr * 0.120), dtype=np.float32) / sr
        # Continuous 440 Hz tone from t=0: peak in every 5 ms window is well above 0.025.
        speech = (0.30 * np.sin(2.0 * math.pi * 440.0 * t + 0.3)).astype(np.float32)
        raw = self._to_s16_bytes(speech)

        out_bytes = sw.declick_leading_pcm(raw, sr=sr, max_skip_ms=70.0, fade_ms=15.0)
        out = self._from_s16_bytes(out_bytes)

        self.assertEqual(out.size, speech.size)
        self.assertEqual(int.from_bytes(out_bytes[:2], "little", signed=True), 0)
        fade_len = int(sr * 0.015)
        self.assertLess(float(np.max(np.abs(out[: fade_len // 2]))), 0.20)
        self.assertTrue(np.allclose(out[fade_len:], speech[fade_len:], atol=1e-3))

    def test_declick_handles_empty_and_short_input(self) -> None:
        self.assertEqual(sw.declick_leading_pcm(b""), b"")

        sr = 24000
        # 20 ms input (< max_skip_ms=70 ms) with 5 ms pop + 15 ms quiet valley
        pop = np.full(int(sr * 0.005), 0.35, dtype=np.float32)
        valley = np.full(int(sr * 0.015), 0.002, dtype=np.float32)
        out_trimmed = sw.declick_leading_pcm(
            self._to_s16_bytes(np.concatenate([pop, valley])),
            sr=sr,
            max_skip_ms=70.0,
            fade_ms=15.0,
        )
        self.assertEqual(len(out_trimmed), len(valley) * 2)
        self.assertEqual(int.from_bytes(out_trimmed[:2], "little", signed=True), 0)

        # Very short 4 ms speech (< 1 window of 5 ms)
        tiny = np.full(int(sr * 0.004), 0.30, dtype=np.float32)
        out_tiny = sw.declick_leading_pcm(self._to_s16_bytes(tiny), sr=sr, max_skip_ms=70.0, fade_ms=15.0)
        self.assertEqual(len(out_tiny), len(tiny) * 2)
        self.assertEqual(int.from_bytes(out_tiny[:2], "little", signed=True), 0)

    def test_apply_pcm_gain_s16(self) -> None:
        self.assertEqual(sw.apply_pcm_gain_s16(b"", gain=1.10), b"")

        samples = np.array([0.0, 0.20, -0.20, 0.90, -0.90], dtype=np.float32)
        raw = self._to_s16_bytes(samples)
        self.assertEqual(sw.apply_pcm_gain_s16(raw, gain=1.0), raw)

        scaled = self._from_s16_bytes(sw.apply_pcm_gain_s16(raw, gain=1.50, peak_limit=0.95))
        self.assertAlmostEqual(float(scaled[0]), 0.0, delta=1e-4)
        self.assertAlmostEqual(float(scaled[1]), 0.30, delta=1e-3)
        self.assertAlmostEqual(float(scaled[2]), -0.30, delta=1e-3)
        self.assertAlmostEqual(float(scaled[3]), 0.95, delta=1e-3)
        self.assertAlmostEqual(float(scaled[4]), -0.95, delta=1e-3)

    def test_qwen_max_new_tokens(self) -> None:
        self.assertEqual(sw.qwen_max_new_tokens(""), 80)
        self.assertEqual(sw.qwen_max_new_tokens("在"), 80)
        self.assertEqual(sw.qwen_max_new_tokens("  你好世界呀  "), 80)
        self.assertEqual(sw.qwen_max_new_tokens("今天天气真不错呀一共十个字"), 130)
        self.assertEqual(sw.qwen_max_new_tokens("字" * 60), 384)

    def test_voice_list_contains(self) -> None:
        self.assertTrue(sw.voice_list_contains({"voices": ["alice", "xiaoxiao"]}, "xiaoxiao"))
        self.assertTrue(sw.voice_list_contains({"data": [{"id": "v1"}, {"name": "xiaoxiao"}]}, "xiaoxiao"))
        self.assertTrue(sw.voice_list_contains([{"id": "xiaoxiao"}], "xiaoxiao"))
        self.assertTrue(sw.voice_list_contains(["xiaoxiao"], "xiaoxiao"))
        self.assertFalse(sw.voice_list_contains({"voices": ["alice"]}, "xiaoxiao"))
        self.assertFalse(sw.voice_list_contains({"data": [{"name": "alice"}]}, "xiaoxiao"))
        self.assertFalse(sw.voice_list_contains({}, "xiaoxiao"))

    class _ChunkedResp:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = iter(chunks)

        def read(self, _n: int = -1) -> bytes:
            return next(self._chunks, b"")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _FakeStdin:
        def __init__(self, sink: bytearray) -> None:
            self._sink = sink
            self.closed = False

        def write(self, data: bytes) -> int:
            self._sink.extend(data)
            return len(data)

        def flush(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    class _FakeProc:
        def __init__(self, sink: bytearray) -> None:
            self.stdin = TestQwenTtsHelpers._FakeStdin(sink)
            self.terminated = False

        def poll(self):
            return 0 if self.terminated else None

        def wait(self, timeout=None):
            return 0

        def terminate(self) -> None:
            self.terminated = True

    def test_validate_qwen_voice_name(self) -> None:
        self.assertEqual(sw._validate_qwen_voice_name("xiaoxiao"), "xiaoxiao")
        self.assertEqual(sw._validate_qwen_voice_name("huahua_v2.1"), "huahua_v2.1")
        for bad in ("../x", "a/b", "", "..", "."):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    sw._validate_qwen_voice_name(bad)

    def test_build_qwen_register_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "xiaoxiao.txt").write_text("  你好，我是晓晓。 \n", encoding="utf-8")
            spk_raw = b"\x01\x02\x03\x04spk"
            rvq_raw = b"\x05\x06\x07\x08rvq"
            (d / "xiaoxiao.spk").write_bytes(spk_raw)
            (d / "xiaoxiao.rvq").write_bytes(rvq_raw)

            payload = sw.build_qwen_register_payload("xiaoxiao", d)
            self.assertEqual(payload["name"], "xiaoxiao")
            self.assertEqual(payload["ref_text"], "你好，我是晓晓。")
            self.assertEqual(base64.b64decode(payload["spk_b64"]), spk_raw)
            self.assertEqual(base64.b64decode(payload["rvq_b64"]), rvq_raw)

            with self.assertRaises(ValueError):
                sw.build_qwen_register_payload("../evil", d)

            outside = d / "outside.txt"
            escaped_dir = d / "voices"
            escaped_dir.mkdir()
            outside.write_text("secret", encoding="utf-8")
            (escaped_dir / "sym.txt").symlink_to(outside)
            (escaped_dir / "sym.spk").write_bytes(b"s")
            (escaped_dir / "sym.rvq").write_bytes(b"r")
            with self.assertRaises(ValueError):
                sw.build_qwen_register_payload("sym", escaped_dir)

    def test_stream_qwen_pcm_declicks_carries_odd_bytes_and_invalidates_404(self) -> None:
        sr = 24000
        pop = np.full(int(sr * 0.050), 0.35, dtype=np.float32)
        valley = np.full(int(sr * 0.015), 0.002, dtype=np.float32)
        speech = np.full(int(sr * 0.120), 0.25, dtype=np.float32)
        full_pcm = self._to_s16_bytes(np.concatenate([pop, valley, speech]))

        # Split PCM with an odd boundary to exercise odd-byte carry across 4096-byte reads.
        part1 = full_pcm[:4095]  # odd length
        part2 = full_pcm[4095:8191]
        part3 = full_pcm[8191:]

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "xiaoxiao.txt").write_text("ref", encoding="utf-8")
            (d / "xiaoxiao.spk").write_bytes(b"spk")
            (d / "xiaoxiao.rvq").write_bytes(b"rvq")

            calls: list[str] = []

            def fake_urlopen(req, timeout=None):
                url = req.full_url if hasattr(req, "full_url") else req
                calls.append(url)
                if url.endswith("/v1/audio/voices") and not hasattr(req, "data"):
                    return self._ChunkedResp([json.dumps({"voices": []}).encode("utf-8")])
                if url.endswith("/v1/audio/voices"):
                    return self._ChunkedResp([b'{"ok":true}'])
                return self._ChunkedResp([part1, part2, part3])

            with (
                mock.patch.object(sw, "TTS_QWEN_URL", "http://127.0.0.1:18935"),
                mock.patch.object(sw, "TTS_QWEN_VOICE", "xiaoxiao"),
                mock.patch.object(sw, "TTS_QWEN_DIR", d),
                mock.patch.object(sw, "TTS_QWEN_GAIN", 1.10),
                mock.patch.object(sw.urllib.request, "urlopen", side_effect=fake_urlopen),
            ):
                sw._invalidate_qwen_voice("http://127.0.0.1:18935", "xiaoxiao")
                chunks = list(sw.stream_qwen_pcm("测试一下", threading.Event()))
                self.assertGreaterEqual(len(chunks), 2)
                combined = b"".join(c for c, _, _ in chunks)
                self.assertTrue(all(s == 24000 and src == "qwen" for _, s, src in chunks))
                self.assertEqual(len(combined), (len(valley) + len(speech)) * 2)
                self.assertEqual(int.from_bytes(combined[:2], "little", signed=True), 0)

                # Voice should now be cached (no extra GET/POST /v1/audio/voices),
                # and a 404 on /v1/audio/speech must clear the cache.
                def fake_404(req, timeout=None):
                    url = req.full_url if hasattr(req, "full_url") else req
                    raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))

                with mock.patch.object(sw.urllib.request, "urlopen", side_effect=fake_404):
                    with self.assertRaises(urllib.error.HTTPError) as err_ctx:
                        list(sw.stream_qwen_pcm("测试一下", threading.Event()))
                    err_ctx.exception.close()
                self.assertNotIn(("http://127.0.0.1:18935", "xiaoxiao"), sw._QWEN_REGISTERED_VOICES)

    def test_stream_qwen_pcm_short_eof_empty_and_odd_byte_warning(self) -> None:
        sr = 24000
        short_samples = np.full(int(sr * 0.040), 0.20, dtype=np.float32)  # < 80 ms
        short_pcm = self._to_s16_bytes(short_samples)
        expected_short = sw.apply_pcm_gain_s16(
            sw.declick_leading_pcm(short_pcm, sr=sr),
            gain=1.10,
        )

        with (
            mock.patch.object(sw, "TTS_QWEN_URL", "http://127.0.0.1:18936"),
            mock.patch.object(sw, "TTS_QWEN_VOICE", "xiaoxiao"),
            mock.patch.object(sw, "TTS_QWEN_GAIN", 1.10),
        ):
            # 1. < 80 ms stream flushes cleanly on EOF through declick + gain.
            with sw._QWEN_VOICE_LOCK:
                sw._QWEN_REGISTERED_VOICES.add(("http://127.0.0.1:18936", "xiaoxiao"))
            with mock.patch.object(
                sw.urllib.request,
                "urlopen",
                return_value=self._ChunkedResp([short_pcm]),
            ):
                chunks = list(sw.stream_qwen_pcm("短句", threading.Event()))
            self.assertEqual(chunks, [(expected_short, sr, "qwen")])

            # 2. Empty 0-byte stream raises and invalidates cached voice.
            with sw._QWEN_VOICE_LOCK:
                sw._QWEN_REGISTERED_VOICES.add(("http://127.0.0.1:18936", "xiaoxiao"))
            with mock.patch.object(
                sw.urllib.request,
                "urlopen",
                return_value=self._ChunkedResp([]),
            ):
                with self.assertRaises(RuntimeError):
                    list(sw.stream_qwen_pcm("空流", threading.Event()))
            self.assertNotIn(("http://127.0.0.1:18936", "xiaoxiao"), sw._QWEN_REGISTERED_VOICES)

            # 3. Trailing odd byte at EOF logs a warning and still emits even samples.
            with sw._QWEN_VOICE_LOCK:
                sw._QWEN_REGISTERED_VOICES.add(("http://127.0.0.1:18936", "xiaoxiao"))
            with mock.patch.object(
                sw.urllib.request,
                "urlopen",
                return_value=self._ChunkedResp([short_pcm + b"\x7f"]),
            ):
                with self.assertLogs(sw.log, level="WARNING") as logs:
                    odd_chunks = list(sw.stream_qwen_pcm("奇数字节", threading.Event()))
            self.assertEqual(odd_chunks, [(expected_short, sr, "qwen")])
            self.assertTrue(any("odd byte" in msg for msg in logs.output))

    def test_load_ack_pcm_qwen_caches_and_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            fake_tts = types.SimpleNamespace(
                sample_rate=44100,
                num_speakers=1,
                generate=lambda _txt, sid=0, speed=1.0: types.SimpleNamespace(samples=[0.1, -0.1]),
            )
            qwen_pcm = b"\x00\x10" * 800
            with (
                mock.patch.object(sw, "TTS_ENGINE", "qwen"),
                mock.patch.object(sw, "TTS_QWEN_VOICE", "xiaoxiao"),
                mock.patch.object(sw, "STATE_DIR", state_dir),
                mock.patch.object(sw, "fetch_qwen_pcm", return_value=(qwen_pcm, 24000, "qwen")) as m_fetch,
            ):
                pcm, sr = sw.load_ack_pcm(fake_tts)
                self.assertEqual((pcm, sr), (qwen_pcm, 24000))
                self.assertEqual(m_fetch.call_count, 1)
                cache_file = state_dir / "ack_zai_qwen_xiaoxiao_24k.pcm"
                self.assertTrue(cache_file.exists())
                # Second call hits disk cache without fetching.
                pcm2, sr2 = sw.load_ack_pcm(fake_tts)
                self.assertEqual((pcm2, sr2), (qwen_pcm, 24000))
                self.assertEqual(m_fetch.call_count, 1)

            # Invalid voice name logs warning and falls back to local TTS without fetching.
            with (
                mock.patch.object(sw, "TTS_ENGINE", "qwen"),
                mock.patch.object(sw, "TTS_QWEN_VOICE", "../evil"),
                mock.patch.object(sw, "STATE_DIR", state_dir),
                mock.patch.object(sw, "fetch_qwen_pcm") as m_fetch_bad,
            ):
                with self.assertLogs(sw.log, level="WARNING") as logs:
                    pcm_bad, sr_bad = sw.load_ack_pcm(fake_tts)
                self.assertEqual(sr_bad, 44100)
                self.assertTrue(len(pcm_bad) > 0)
                self.assertEqual(m_fetch_bad.call_count, 0)
                self.assertTrue(any("invalid qwen voice" in msg for msg in logs.output))

            # Fallback to local TTS when cache missing and fetch_qwen_pcm fails.
            with tempfile.TemporaryDirectory() as tmp2:
                with (
                    mock.patch.object(sw, "TTS_ENGINE", "qwen"),
                    mock.patch.object(sw, "TTS_QWEN_VOICE", "xiaoxiao"),
                    mock.patch.object(sw, "STATE_DIR", Path(tmp2)),
                    mock.patch.object(sw, "fetch_qwen_pcm", side_effect=RuntimeError("down")),
                ):
                    pcm_fb, sr_fb = sw.load_ack_pcm(fake_tts)
                    self.assertEqual(sr_fb, 44100)
                    self.assertTrue(len(pcm_fb) > 0)

    def test_streaming_speaker_qwen_stream_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            speak_dir = Path(tmp) / "speak"
            speak_dir.mkdir()
            fake_tts = types.SimpleNamespace(
                sample_rate=44100,
                num_speakers=1,
                generate=lambda _txt, sid=0, speed=1.0: types.SimpleNamespace(samples=[0.2, -0.2, 0.2, -0.2]),
            )
            fake_events = types.SimpleNamespace(post=lambda *_a, **_kw: None)
            written = bytearray()
            rates: list[int] = []

            def fake_popen(cmd, **_kw):
                for arg in cmd:
                    if arg.startswith("--rate="):
                        rates.append(int(arg.split("=", 1)[1]))
                return self._FakeProc(written)

            def fake_stream(clean, _stop_ev):
                if clean == "第一句":
                    yield b"\x01\x00\x02\x00", 24000, "qwen"
                    yield b"\x03\x00\x04\x00", 24000, "qwen"
                    return
                raise RuntimeError("qwen unavailable")

            with (
                mock.patch.object(sw, "SPEAK_DIR", speak_dir),
                mock.patch.object(sw, "TTS_ENGINE", "qwen"),
                mock.patch.object(sw.subprocess, "Popen", side_effect=fake_popen),
                mock.patch.object(sw, "stream_qwen_pcm", side_effect=fake_stream),
            ):
                speaker = sw.StreamingSpeaker(fake_tts, (b"", 44100), fake_events)
                cq = sw.queue.Queue()
                cq.put("第一句")
                cq.put("第二句")
                cq.put(None)
                th = speaker.start_stream(cq)
                th.join(timeout=5.0)
                self.assertFalse(th.is_alive())
                self.assertEqual(rates, [24000, 44100])
                self.assertIn(b"\x01\x00\x02\x00\x03\x00\x04\x00", bytes(written))

    def test_streaming_speaker_midstream_error_no_fallback_and_cancel_ev_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            speak_dir = Path(tmp) / "speak"
            speak_dir.mkdir()
            fake_tts = types.SimpleNamespace(
                sample_rate=44100,
                num_speakers=1,
                generate=lambda _txt, sid=0, speed=1.0: types.SimpleNamespace(samples=[0.2, -0.2]),
            )
            fake_events = types.SimpleNamespace(post=lambda *_a, **_kw: None)

            # 1. Mid-stream error after chunk 0 must NOT call _synth_clause.
            written_mid = bytearray()

            def fake_stream_mid_err(_clean, _cancel_ev):
                yield b"\x01\x00\x02\x00", 24000, "qwen"
                raise RuntimeError("mid-stream drop")

            with (
                mock.patch.object(sw, "SPEAK_DIR", speak_dir),
                mock.patch.object(sw, "TTS_ENGINE", "qwen"),
                mock.patch.object(sw.subprocess, "Popen", side_effect=lambda _cmd, **_kw: self._FakeProc(written_mid)),
                mock.patch.object(sw, "stream_qwen_pcm", side_effect=fake_stream_mid_err),
            ):
                speaker = sw.StreamingSpeaker(fake_tts, (b"", 44100), fake_events)
                with mock.patch.object(speaker, "_synth_clause", wraps=speaker._synth_clause) as m_synth:
                    cq = sw.queue.Queue()
                    cq.put("半句")
                    cq.put(None)
                    th = speaker.start_stream(cq)
                    th.join(timeout=5.0)
                    self.assertFalse(th.is_alive())
                    self.assertEqual(m_synth.call_count, 0)
                    self.assertEqual(bytes(written_mid), b"\x01\x00\x02\x00")

            # 2. stop() followed immediately by a second start_stream() leaves Turn 1's
            # cancel_ev set while Turn 2's cancel_ev is unset, and stale Turn 1 unblocking
            # never touches Turn 2's pacat or _synth_clause.
            written_turn2 = bytearray()
            procs: list[TestQwenTtsHelpers._FakeProc] = []
            turn1_entered = threading.Event()
            unblock_turn1 = threading.Event()
            turn1_cancel_evs: list[threading.Event] = []
            turn2_cancel_evs: list[threading.Event] = []

            def fake_popen_iso(_cmd, **_kw):
                p = self._FakeProc(written_turn2)
                procs.append(p)
                return p

            def fake_stream_iso(clean, cancel_ev):
                if clean == "第一轮":
                    turn1_cancel_evs.append(cancel_ev)
                    turn1_entered.set()
                    unblock_turn1.wait(timeout=5.0)
                    yield b"\x11\x11\x22\x22", 24000, "qwen"
                    return
                turn2_cancel_evs.append(cancel_ev)
                yield b"\x33\x00\x44\x00", 24000, "qwen"

            with (
                mock.patch.object(sw, "SPEAK_DIR", speak_dir),
                mock.patch.object(sw, "TTS_ENGINE", "qwen"),
                mock.patch.object(sw.subprocess, "Popen", side_effect=fake_popen_iso),
                mock.patch.object(sw, "stream_qwen_pcm", side_effect=fake_stream_iso),
            ):
                speaker = sw.StreamingSpeaker(fake_tts, (b"", 44100), fake_events)
                with mock.patch.object(speaker, "_synth_clause", wraps=speaker._synth_clause) as m_synth:
                    cq1 = sw.queue.Queue()
                    cq1.put("第一轮")
                    cq1.put(None)
                    th1 = speaker.start_stream(cq1)
                    self.assertTrue(turn1_entered.wait(timeout=2.0))

                    speaker.stop()
                    cq2 = sw.queue.Queue()
                    cq2.put("第二轮")
                    cq2.put(None)
                    th2 = speaker.start_stream(cq2)
                    th2.join(timeout=5.0)

                    self.assertFalse(th2.is_alive())
                    self.assertEqual(len(turn1_cancel_evs), 1)
                    self.assertEqual(len(turn2_cancel_evs), 1)
                    self.assertTrue(turn1_cancel_evs[0].is_set())
                    self.assertFalse(turn2_cancel_evs[0].is_set())

                    unblock_turn1.set()
                    th1.join(timeout=5.0)
                    self.assertFalse(th1.is_alive())
                    self.assertEqual(m_synth.call_count, 0)
                    self.assertEqual(bytes(written_turn2), b"\x33\x00\x44\x00")


class TestFarfieldDualPath(unittest.TestCase):
    def test_butterworth_highpass_2nd(self) -> None:
        empty = np.zeros(0, dtype=np.float32)
        out_empty = sw.butterworth_highpass_2nd(empty)
        self.assertEqual(out_empty.size, 0)
        self.assertEqual(out_empty.dtype, np.float32)

        sr = 16000
        t = np.arange(sr, dtype=np.float32) / sr
        low = 0.05 * np.sin(2.0 * math.pi * 30.0 * t)
        mid = 0.05 * np.sin(2.0 * math.pi * 500.0 * t)
        out_bypass = sw.butterworth_highpass_2nd(low, sr=sr, cutoff_hz=0.0)
        self.assertTrue(np.array_equal(out_bypass, low))

        out_low = sw.butterworth_highpass_2nd(low, sr=sr, cutoff_hz=85.0)
        out_mid = sw.butterworth_highpass_2nd(mid, sr=sr, cutoff_hz=85.0)
        self.assertEqual(out_low.dtype, np.float32)
        self.assertEqual(out_mid.dtype, np.float32)

        low_rms = float(np.sqrt(np.mean(out_low[sr // 4 :] ** 2)))
        mid_rms = float(np.sqrt(np.mean(out_mid[sr // 4 :] ** 2)))
        in_rms = float(np.sqrt(np.mean(low[sr // 4 :] ** 2)))
        self.assertLess(low_rms / in_rms, 0.20)
        self.assertGreater(mid_rms / in_rms, 0.97)

    def test_soft_limit(self) -> None:
        limit = 0.8913
        knee = limit * 0.75
        linear_pts = np.array([0.0, 0.2, -0.4, knee, -knee], dtype=np.float32)
        out_lin = sw.soft_limit(linear_pts, limit=limit, knee_ratio=0.75)
        self.assertEqual(out_lin.dtype, np.float32)
        self.assertTrue(np.allclose(out_lin, linear_pts, atol=1e-6))

        loud = np.array([0.8, 1.0, 2.5, -3.0, 10.0], dtype=np.float32)
        out_loud = sw.soft_limit(loud, limit=limit, knee_ratio=0.75)
        self.assertEqual(out_loud.dtype, np.float32)
        self.assertTrue(np.all(np.abs(out_loud) <= limit + 1e-6))
        self.assertGreater(float(out_loud[1]), knee)
        self.assertGreater(float(out_loud[2]), float(out_loud[1]))
        self.assertLess(float(out_loud[3]), -knee)

    def test_normalize_utterance_rms(self) -> None:
        sr = 16000
        rng = np.random.default_rng(1)
        silence = (rng.standard_normal(sr) * 0.0005).astype(np.float32)
        out_sil = sw.normalize_utterance_rms(silence)
        self.assertEqual(out_sil.dtype, np.float32)
        self.assertLess(float(np.sqrt(np.mean(out_sil * out_sil))), 0.001)

        t = np.arange(sr, dtype=np.float32) / sr
        quiet = (0.02 * math.sqrt(2.0) * np.sin(2.0 * math.pi * 400.0 * t) + 0.1).astype(np.float32)
        out_quiet = sw.normalize_utterance_rms(quiet)
        self.assertEqual(out_quiet.dtype, np.float32)
        target_rms = 10.0 ** (-18.0 / 20.0)
        self.assertAlmostEqual(float(np.sqrt(np.mean(out_quiet * out_quiet))), target_rms, delta=0.01)

        loud = (0.5 * np.sin(2.0 * math.pi * 400.0 * t)).astype(np.float32)
        loud[sr // 2] = 2.0
        out_loud = sw.normalize_utterance_rms(loud)
        peak_limit = 10.0 ** (-1.0 / 20.0)
        self.assertLessEqual(float(np.max(np.abs(out_loud))), peak_limit + 1e-6)

    def test_path_b_ring_buffer(self) -> None:
        rb = sw.PathBRingBuffer(capacity_samples=10)
        c1 = np.arange(0, 6, dtype=np.float32)
        self.assertEqual(rb.push(c1), (0, 6))
        self.assertEqual(rb.total_samples, 6)
        self.assertTrue(np.array_equal(rb.slice_range(1, 5), np.array([1, 2, 3, 4], dtype=np.float32)))

        # Wraparound across capacity
        c2 = np.arange(6, 13, dtype=np.float32)
        self.assertEqual(rb.push(c2), (6, 13))
        self.assertEqual(rb.total_samples, 13)
        # Clipped when start_sample older than earliest available (13 - 10 = 3)
        sliced = rb.slice_range(0, 13)
        self.assertTrue(np.array_equal(sliced, np.arange(3, 13, dtype=np.float32)))
        self.assertEqual(rb.slice_range(0, 2).size, 0)

        # Chunk larger than capacity resets cleanly
        c3 = np.arange(13, 28, dtype=np.float32)
        self.assertEqual(rb.push(c3), (13, 28))
        self.assertTrue(np.array_equal(rb.slice_range(10, 26), np.arange(18, 26, dtype=np.float32)))

    def test_vad_hysteresis_state_machine(self) -> None:
        vad = sw.VadHysteresisStateMachine(
            sample_rate=16000,
            frame_samples=320,
            start_threshold=0.60,
            keep_threshold=0.28,
            min_speech_ms=220.0,
            hangover_ms=650.0,
            max_utterance_s=28.0,
            pre_roll_ms=280.0,
        )
        # Idle stays idle below start_threshold (even in keep band)
        self.assertEqual(vad.step(0.10, 0, 320), ("idle", None))
        self.assertEqual(vad.step(0.45, 320, 640), ("idle", None))

        # Short blip (< 220 ms voiced) followed by >= 650 ms silence -> "blip"
        self.assertEqual(vad.step(0.75, 6400, 6720), ("start", None))
        pos = 6720
        events = []
        for _ in range(35):  # 35 * 20 ms = 700 ms silence
            ev, span = vad.step(0.05, pos, pos + 320)
            events.append((ev, span))
            pos += 320
            if ev == "blip":
                break
        self.assertEqual(events[-1], ("blip", None))
        self.assertEqual(vad.state, "idle")

        # Normal utterance: onset >= 0.60, keep-alive in 0.28..0.60, then hangover -> "end" with pre-roll
        onset_start = 16000
        self.assertEqual(vad.step(0.80, onset_start, onset_start + 320), ("start", None))
        pos = onset_start + 320
        for _ in range(12):  # 240 ms soft syllables in hysteresis band
            self.assertEqual(vad.step(0.35, pos, pos + 320), ("continue", None))
            pos += 320
        end_span = None
        for _ in range(40):
            ev, span = vad.step(0.10, pos, pos + 320)
            pos += 320
            if ev == "end":
                end_span = span
                break
        self.assertIsNotNone(end_span)
        assert end_span is not None
        expected_pre_roll = int(round(280.0 * 0.001 * 16000))
        self.assertEqual(end_span[0], onset_start - expected_pre_roll)
        self.assertEqual(end_span[1], pos)
        self.assertEqual(vad.state, "idle")

        # Max utterance cap triggers "end"
        vad_short = sw.VadHysteresisStateMachine(
            sample_rate=16000,
            frame_samples=320,
            max_utterance_s=0.10,
            pre_roll_ms=0.0,
        )
        self.assertEqual(vad_short.step(0.90, 0, 320), ("start", None))
        ev_final = None
        span_final = None
        for i in range(1, 10):
            ev_final, span_final = vad_short.step(0.90, i * 320, (i + 1) * 320)
            if ev_final == "end":
                break
        self.assertEqual(ev_final, "end")
        self.assertEqual(span_final, (0, 1600))

    def test_compute_path_a_score(self) -> None:
        silence = np.full(320, 0.0005, dtype=np.float32)
        p_sil, floor_sil = sw.compute_path_a_score(silence, noise_floor=0.001)
        self.assertLess(p_sil, 0.20)
        self.assertLess(floor_sil, 0.001)

        soft = np.full(320, 0.0028, dtype=np.float32)
        p_soft, _ = sw.compute_path_a_score(soft, noise_floor=0.001)
        self.assertGreaterEqual(p_soft, 0.28)
        self.assertLess(p_soft, 0.60)

        speech = np.full(320, 0.006, dtype=np.float32)
        p_sp, floor_sp = sw.compute_path_a_score(speech, noise_floor=0.001)
        self.assertGreaterEqual(p_sp, 0.60)
        self.assertEqual(floor_sp, 0.001)

        quiet_speech = np.full(320, 0.005, dtype=np.float32)
        p_qsp, _ = sw.compute_path_a_score(quiet_speech, noise_floor=0.00125)
        self.assertGreaterEqual(p_qsp, 0.60)

        ambient = np.full(320, 0.001, dtype=np.float32)
        p_amb, _ = sw.compute_path_a_score(ambient, noise_floor=0.00125)
        self.assertLess(p_amb, 0.25)

    def test_compute_path_a_steady_noise_does_not_pin_vad(self) -> None:
        for noise_rms in (0.0020, 0.0034):
            with self.subTest(noise_rms=noise_rms):
                vad = sw.VadHysteresisStateMachine(
                    sample_rate=16000,
                    frame_samples=320,
                    start_threshold=0.60,
                    keep_threshold=0.28,
                    min_speech_ms=220.0,
                    hangover_ms=650.0,
                    max_utterance_s=28.0,
                    pre_roll_ms=280.0,
                )
                noise_floor = sw.SPEECH_RMS_THRESHOLD * 0.25
                speech_frame = np.full(320, 0.01, dtype=np.float32)
                noise_frame = np.full(320, noise_rms, dtype=np.float32)

                pos = 0
                started = False
                for _ in range(20):  # 0.4 s real speech
                    prob, noise_floor = sw.compute_path_a_score(speech_frame, noise_floor)
                    ev, _ = vad.step(prob, pos, pos + 320)
                    pos += 320
                    if ev == "start":
                        started = True
                self.assertTrue(started)

                end_frame = None
                end_span = None
                for i in range(150):  # 3.0 s steady noise below threshold_rms
                    prob, noise_floor = sw.compute_path_a_score(noise_frame, noise_floor)
                    ev, span = vad.step(prob, pos, pos + 320)
                    pos += 320
                    if ev == "end":
                        end_frame = i
                        end_span = span
                        break

                self.assertIsNotNone(end_frame)
                self.assertIsNotNone(end_span)
                assert end_frame is not None
                # Must finish well under 3.0 s (150 frames) and never pin to 28.0 s
                self.assertLess((end_frame + 1) * 0.02, 2.0)
                self.assertEqual(vad.state, "idle")

    def test_encode_wav_and_multipart_transcription(self) -> None:
        samples = np.array([0.0, 0.5, -0.5, 1.0], dtype=np.float32)
        wav = sw.encode_wav_s16_bytes(samples, sr=16000)
        self.assertEqual(wav[:4], b"RIFF")
        self.assertEqual(wav[8:12], b"WAVE")
        self.assertEqual(len(wav), 44 + len(samples) * 2)

        body, ctype = sw.build_multipart_transcription(
            wav,
            language="zh",
            prompt="花花，开灯",
            response_format="json",
            boundary="testbnd",
        )
        self.assertEqual(ctype, "multipart/form-data; boundary=testbnd")
        self.assertIn(b'name="file"; filename="audio.wav"', body)
        self.assertIn(b'name="response_format"\r\n\r\njson\r\n', body)
        self.assertIn(b'name="language"\r\n\r\nzh\r\n', body)
        self.assertIn("name=\"prompt\"\r\n\r\n花花，开灯\r\n".encode("utf-8"), body)
        self.assertIn(wav, body)

    def test_transcribe_utterance_qwen_and_fallback(self) -> None:
        audio = np.full(3200, 0.1, dtype=np.float32)

        class _FakeStream:
            def __init__(self) -> None:
                self.result = types.SimpleNamespace(text="本地识别")

            def accept_waveform(self, _sr: int, _wav: np.ndarray) -> None:
                pass

        fake_asr = types.SimpleNamespace(
            create_stream=lambda: _FakeStream(),
            decode_stream=lambda _s: None,
        )

        class _FakeResp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        with (
            mock.patch.object(sw, "ASR_ENGINE", "qwen"),
            mock.patch.object(sw.urllib.request, "urlopen", return_value=_FakeResp(b'{"text": " ok "}')),
        ):
            self.assertEqual(sw.transcribe_utterance(fake_asr, audio), ("ok", "qwen"))

        with (
            mock.patch.object(sw, "ASR_ENGINE", "qwen"),
            mock.patch.object(sw.urllib.request, "urlopen", side_effect=RuntimeError("qwen down")),
        ):
            with self.assertLogs(sw.log, level="WARNING"):
                self.assertEqual(sw.transcribe_utterance(fake_asr, audio), ("本地识别", "sensevoice"))

        for bad_json in (b"[]", b'{"result": "missing text"}', b'{"text": 123}'):
            with (
                self.subTest(bad_json=bad_json),
                mock.patch.object(sw, "ASR_ENGINE", "qwen"),
                mock.patch.object(sw.urllib.request, "urlopen", return_value=_FakeResp(bad_json)),
            ):
                with self.assertLogs(sw.log, level="WARNING"):
                    self.assertEqual(sw.transcribe_utterance(fake_asr, audio), ("本地识别", "sensevoice"))

        with mock.patch.object(sw, "ASR_ENGINE", "sensevoice"):
            with self.assertLogs(sw.log, level="WARNING"):
                self.assertEqual(sw.transcribe_utterance(None, audio), ("", "none"))

    def test_pacat_cmd_playback_sink(self) -> None:
        with mock.patch.object(sw, "PLAYBACK_SINK", "aec_speaker_ref"):
            cmd = sw._pacat_cmd(24000)
            self.assertIn("--device=aec_speaker_ref", cmd)
            self.assertIn("--rate=24000", cmd)

        with mock.patch.object(sw, "PLAYBACK_SINK", ""):
            cmd = sw._pacat_cmd(16000)
            self.assertFalse(any(arg.startswith("--device=") for arg in cmd))


class TestVadSensitivityConfig(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_cfg = sw.get_live_vad_config()

    def tearDown(self) -> None:
        sw.apply_vad_config(self._saved_cfg)

    def test_vad_params_from_sensitivity_matches_rust_curve_and_clamps(self) -> None:
        p0 = sw.vad_params_from_sensitivity(0)
        self.assertEqual(p0["sensitivity_pct"], 0)
        self.assertAlmostEqual(float(p0["start_threshold"]), 0.85, places=6)
        self.assertAlmostEqual(float(p0["keep_threshold"]), 0.45, places=6)
        self.assertAlmostEqual(float(p0["speech_rms_threshold"]), 0.008, places=6)
        self.assertAlmostEqual(float(p0["vad_energy_db"]), -26.0, places=6)
        self.assertAlmostEqual(float(p0["wake_threshold"]), 0.20, places=6)
        self.assertEqual(p0["min_speech_ms"], 300)
        self.assertEqual(p0["hangover_ms"], 450)

        p50 = sw.vad_params_from_sensitivity(50)
        self.assertEqual(p50["sensitivity_pct"], 50)
        self.assertAlmostEqual(float(p50["start_threshold"]), 0.60, places=6)
        self.assertAlmostEqual(float(p50["keep_threshold"]), 0.30, places=6)
        self.assertAlmostEqual(float(p50["speech_rms_threshold"]), 0.0045, places=6)
        self.assertAlmostEqual(float(p50["vad_energy_db"]), -37.0, places=6)
        self.assertAlmostEqual(float(p50["wake_threshold"]), 0.11, places=6)
        self.assertEqual(p50["min_speech_ms"], 220)
        self.assertEqual(p50["hangover_ms"], 675)

        p100 = sw.vad_params_from_sensitivity(100)
        self.assertEqual(p100["sensitivity_pct"], 100)
        self.assertAlmostEqual(float(p100["start_threshold"]), 0.35, places=6)
        self.assertAlmostEqual(float(p100["keep_threshold"]), 0.15, places=6)
        self.assertAlmostEqual(float(p100["speech_rms_threshold"]), 0.001, places=6)
        self.assertAlmostEqual(float(p100["vad_energy_db"]), -48.0, places=6)
        self.assertAlmostEqual(float(p100["wake_threshold"]), 0.02, places=6)
        self.assertEqual(p100["min_speech_ms"], 140)
        self.assertEqual(p100["hangover_ms"], 900)

        self.assertEqual(sw.vad_params_from_sensitivity(150), p100)
        self.assertEqual(sw.vad_params_from_sensitivity(-10), p0)

    def test_apply_vad_config_updates_live_and_ignores_malformed(self) -> None:
        msg = {
            "type": "vad_config",
            "sensitivity_pct": 85,
            "params": sw.vad_params_from_sensitivity(85),
        }
        updated = sw.apply_vad_config(msg)
        self.assertEqual(updated["sensitivity_pct"], 85)
        self.assertEqual(sw.get_live_vad_config(), updated)

        # Partial payload without params falls back to curve
        partial = sw.apply_vad_config({"type": "vad_config", "sensitivity_pct": 25})
        self.assertEqual(partial, sw.vad_params_from_sensitivity(25))
        self.assertEqual(sw.get_live_vad_config(), partial)

        # Malformed payloads leave live config untouched
        for bad in (
            None,
            "bad",
            [],
            {},
            {"type": "vad_config"},
            {"sensitivity_pct": "bad"},
            {"sensitivity_pct": True},
            {"sensitivity_pct": float("nan")},
        ):
            with self.subTest(bad=bad):
                res = sw.apply_vad_config(bad)  # type: ignore[arg-type]
                self.assertEqual(res, partial)
                self.assertEqual(sw.get_live_vad_config(), partial)

    def test_capture_command_reads_live_vad_config_per_turn(self) -> None:
        import itertools

        class _FakeMic:
            def __init__(self, frames: list[np.ndarray]) -> None:
                self._frames = iter(frames)

            def read(self) -> np.ndarray | None:
                return next(self._frames, None)

        fake_events = types.SimpleNamespace(post=lambda *_a, **_kw: None)
        # Quiet speech (0.0025 RMS) + 1.1s silence: rejected at 0% sensitivity, captured at 100%.
        frames = [np.full(320, 0.0025, dtype=np.float32) for _ in range(15)] + [
            np.full(320, 0.0002, dtype=np.float32) for _ in range(55)
        ]

        sw.apply_vad_config({"sensitivity_pct": 0})
        clock_low = itertools.count(0.0, 0.02)
        with (
            mock.patch.object(sw, "ONSET_TIMEOUT_SECS", 0.5),
            mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock_low)),
        ):
            audio_low, vad_end_low = sw.capture_command(_FakeMic(frames), fake_events)
        self.assertIsNotNone(vad_end_low)
        self.assertIsNotNone(audio_low)
        assert audio_low is not None
        self.assertEqual(audio_low.size, 0)

        sw.apply_vad_config({"sensitivity_pct": 100})
        clock_high = itertools.count(0.0, 0.02)
        with mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock_high)):
            audio_high, vad_end_high = sw.capture_command(_FakeMic(frames), fake_events)
        self.assertIsNotNone(vad_end_high)
        self.assertIsNotNone(audio_high)
        assert audio_high is not None
        self.assertGreater(audio_high.size, 0)


class TestAudioSettingsSuite(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_audio = sw.get_live_audio_settings()
        self._saved_vad = sw.get_live_vad_config()

    def tearDown(self) -> None:
        sw.apply_audio_settings(self._saved_audio)
        sw.apply_vad_config(self._saved_vad)

    def test_apply_audio_settings_updates_all_fields_and_ignores_malformed(self) -> None:
        msg = {
            "type": "audio_settings",
            "settings": {
                "vad_sensitivity_pct": 85,
                "wake_sensitivity_pct": 100,
                "hangover_ms_override": 1400,
                "barge_in_enabled": False,
                "barge_in_sensitivity_pct": 0,
                "follow_up_window_secs": 10,
                "asr_hotwords": ["  花花 ", "", "开灯", "花花", "台灯"],
                "tts_gain": 1.35,
                "night_volume_cap_enabled": True,
                "night_tts_gain": 0.45,
                "night_start_hour": 23,
                "night_end_hour": 6,
            },
        }
        updated = sw.apply_audio_settings(msg)
        self.assertEqual(updated["settings"]["vad_sensitivity_pct"], 85)
        self.assertEqual(sw.get_live_vad_config()["sensitivity_pct"], 85)
        self.assertEqual(sw.get_live_vad_config()["hangover_ms"], 1400)
        self.assertEqual(updated["params"]["vad"]["hangover_ms"], 1400)
        self.assertAlmostEqual(float(updated["params"]["wake"]["wake_threshold"]), 0.02, places=6)
        self.assertAlmostEqual(float(updated["params"]["wake"]["bias_prob"]), 0.06, places=6)
        self.assertAlmostEqual(float(updated["params"]["wake"]["min_rms"]), 0.0008, places=6)
        self.assertAlmostEqual(float(updated["params"]["wake"]["loose_threshold"]), 0.015, places=6)
        self.assertAlmostEqual(float(updated["params"]["wake"]["loose_score"]), 4.0, places=6)
        self.assertFalse(updated["params"]["barge_in"]["enabled"])
        self.assertAlmostEqual(float(updated["params"]["barge_in"]["barge_in_rms"]), 0.060, places=6)
        self.assertEqual(updated["params"]["barge_in"]["barge_in_chunks"], 20)
        self.assertEqual(updated["params"]["follow_up_window_secs"], 10)
        self.assertEqual(updated["settings"]["asr_hotwords"], ["花花", "开灯", "台灯"])
        self.assertEqual(updated["params"]["asr_prompt"], "花花，开灯，台灯")
        self.assertAlmostEqual(float(updated["params"]["tts_gain"]), 1.35, places=6)
        self.assertTrue(updated["params"]["night_volume_cap_enabled"])
        self.assertAlmostEqual(float(updated["params"]["night_tts_gain"]), 0.45, places=6)
        self.assertEqual(updated["params"]["night_start_hour"], 23)
        self.assertEqual(updated["params"]["night_end_hour"], 6)

        # Explicit None clears hangover_ms_override back to curve value
        cleared = sw.apply_audio_settings({"type": "audio_settings", "settings": {"hangover_ms_override": None}})
        self.assertIsNone(cleared["settings"]["hangover_ms_override"])
        self.assertEqual(cleared["params"]["vad"]["hangover_ms"], sw.vad_params_from_sensitivity(85)["hangover_ms"])

        # Malformed payloads leave state unchanged
        before = sw.get_live_audio_settings()
        for bad in (
            None,
            "bad",
            [],
            {},
            {"type": "audio_settings"},
            {"type": "audio_settings", "settings": "bad"},
            {"type": "audio_settings", "params": 123},
            {"type": "audio_settings", "settings": {"tts_gain": float("nan")}},
            {"type": "audio_settings", "settings": {"barge_in_enabled": "yes"}},
            {"type": "audio_settings", "settings": {"asr_hotwords": [1, 2]}},
        ):
            with self.subTest(bad=bad):
                res = sw.apply_audio_settings(bad)  # type: ignore[arg-type]
                self.assertEqual(res, before)
                self.assertEqual(sw.get_live_audio_settings(), before)

    def test_effective_qwen_tts_gain_wrapping_non_wrapping_and_disabled(self) -> None:
        sw.apply_audio_settings(
            {
                "settings": {
                    "tts_gain": 1.25,
                    "night_volume_cap_enabled": False,
                    "night_tts_gain": 0.55,
                    "night_start_hour": 22,
                    "night_end_hour": 7,
                }
            }
        )
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=23), 1.25, places=6)
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=3), 1.25, places=6)

        # Wrapping window 22..7
        sw.apply_audio_settings({"settings": {"night_volume_cap_enabled": True}})
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=21), 1.25, places=6)
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=22), 0.55, places=6)
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=0), 0.55, places=6)
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=6), 0.55, places=6)
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=7), 1.25, places=6)

        # Never boosts quieter tts_gain
        sw.apply_audio_settings({"settings": {"tts_gain": 0.35}})
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=23), 0.35, places=6)

        # Non-wrapping window 1..6
        sw.apply_audio_settings(
            {"settings": {"tts_gain": 1.10, "night_start_hour": 1, "night_end_hour": 6}}
        )
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=0), 1.10, places=6)
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=1), 0.55, places=6)
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=5), 0.55, places=6)
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=6), 1.10, places=6)

        # Equal start/end disables window
        sw.apply_audio_settings({"settings": {"night_start_hour": 22, "night_end_hour": 22}})
        self.assertAlmostEqual(sw.effective_qwen_tts_gain(hour=22), 1.10, places=6)

    def test_dualmic_update_thresholds_restarts_only_on_meaningful_change(self) -> None:
        watcher = sw.DualMicWakeWatcher(threshold=0.06, min_rms=0.002)

        class _FakeChild:
            def __init__(self) -> None:
                self.terminated = False

            def poll(self):
                return 0 if self.terminated else None

            def terminate(self) -> None:
                self.terminated = True

        proc = _FakeChild()
        watcher._proc = proc  # type: ignore[assignment]

        # Negligible change -> no restart
        self.assertFalse(watcher.update_thresholds(0.06005, 0.002005))
        self.assertFalse(proc.terminated)
        self.assertFalse(watcher._restart_requested.is_set())

        # Invalid inputs -> no restart
        self.assertFalse(watcher.update_thresholds(0.0, 0.002))
        self.assertFalse(watcher.update_thresholds(float("nan"), 0.002))
        self.assertFalse(watcher.update_thresholds(0.08, -0.001))
        self.assertFalse(proc.terminated)

        # Meaningful change -> updates args and terminates child for respawn
        self.assertTrue(watcher.update_thresholds(0.03, 0.0012))
        self.assertTrue(proc.terminated)
        self.assertTrue(watcher._restart_requested.is_set())
        cmd = watcher._build_cmd()
        self.assertEqual(cmd[cmd.index("--threshold") + 1], "0.0300")
        self.assertEqual(cmd[cmd.index("--min-rms") + 1], "0.00120")

    def test_ws_watcher_routes_vad_config_and_audio_settings_without_touching_prev_state(self) -> None:
        external_calls: list[int] = []
        audio_cb_calls: list[dict[str, object]] = []
        watcher = sw.ExternalStateWsWatcher(
            "ws://127.0.0.1:1/ws",
            lambda: external_calls.append(1),
            on_audio_settings=lambda cfg: audio_cb_calls.append(cfg),
        )

        prev = watcher._handle_message({"type": "snapshot", "snapshot": {"assistant_state": "idle"}}, None)
        self.assertEqual(prev, "idle")
        self.assertEqual(external_calls, [])

        prev = watcher._handle_message({"type": "vad_config", "sensitivity_pct": 75}, prev)
        self.assertEqual(prev, "idle")
        self.assertEqual(sw.get_live_vad_config()["sensitivity_pct"], 75)
        self.assertEqual(external_calls, [])

        prev = watcher._handle_message(
            {
                "type": "audio_settings",
                "settings": {"wake_sensitivity_pct": 90, "follow_up_window_secs": 7},
            },
            prev,
        )
        self.assertEqual(prev, "idle")
        self.assertEqual(sw.get_live_audio_settings()["settings"]["wake_sensitivity_pct"], 90)
        self.assertEqual(sw.get_live_audio_settings()["params"]["follow_up_window_secs"], 7)
        self.assertEqual(len(audio_cb_calls), 1)
        self.assertEqual(external_calls, [])

        # Confirm prev_state remained "idle" so a live idle -> listening tick still triggers
        prev = watcher._handle_message({"type": "audio_tick", "assistant_state": "listening"}, prev)
        self.assertEqual(prev, "listening")
        self.assertEqual(external_calls, [1])

    def test_live_asr_prompt_and_barge_in_disable(self) -> None:
        sw.apply_audio_settings({"settings": {"asr_hotwords": ["花花", "空调"]}})
        seen_bodies: list[bytes] = []

        class _FakeResp:
            def read(self) -> bytes:
                return b'{"text": "ok"}'

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        def fake_urlopen(req, timeout=None):
            seen_bodies.append(req.data)
            return _FakeResp()

        with mock.patch.object(sw.urllib.request, "urlopen", side_effect=fake_urlopen):
            sw.transcribe_qwen_http(np.full(320, 0.1, dtype=np.float32))
            sw.transcribe_qwen_http(np.full(320, 0.1, dtype=np.float32), prompt="自定义")

        self.assertIn("花花，空调".encode("utf-8"), seen_bodies[0])
        self.assertIn("自定义".encode("utf-8"), seen_bodies[1])
        self.assertNotIn("花花，空调".encode("utf-8"), seen_bodies[1])

        # Disabled barge-in ignores loud speech and lets play thread finish
        sw.apply_audio_settings({"settings": {"barge_in_enabled": False, "barge_in_sensitivity_pct": 100}})
        stopped = []

        class _FakeSpeaker:
            def stop(self) -> None:
                stopped.append(1)

            def resume(self) -> None:
                pass

        class _FakePlayThread:
            def __init__(self) -> None:
                self._left = 10

            def is_alive(self) -> bool:
                self._left -= 1
                return self._left >= 0

        class _LoudMic:
            def read(self) -> np.ndarray:
                return np.full(320, 0.8, dtype=np.float32)

        import itertools
        clock = itertools.count(0.0, 0.1)
        with mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock)):
            res = sw.wait_with_barge_in(_LoudMic(), None, None, _FakeSpeaker(), _FakePlayThread())
        self.assertIsNone(res)
        self.assertEqual(stopped, [])

    def test_apply_audio_settings_rejects_malformed_inner_params_and_preserves_defaults(self) -> None:
        # Seed custom wake/barge-in/vad values via params (simulating env-seeded startup defaults).
        seeded = sw.apply_audio_settings(
            {
                "params": {
                    "vad": {"start_threshold": 0.72, "keep_threshold": 0.31},
                    "wake": {
                        "wake_threshold": 0.091,
                        "bias_prob": 0.33,
                        "min_rms": 0.0042,
                        "loose_threshold": 0.025,
                        "loose_score": 3.5,
                    },
                    "barge_in": {"barge_in_rms": 0.135, "barge_in_chunks": 17},
                }
            }
        )
        self.assertAlmostEqual(float(seeded["params"]["wake"]["wake_threshold"]), 0.091, places=6)
        self.assertAlmostEqual(float(seeded["params"]["barge_in"]["barge_in_rms"]), 0.135, places=6)

        # Partial settings patch preserves unrelated env-seeded params.
        patched, applied = sw._apply_audio_settings_checked(
            {"settings": {"follow_up_window_secs": 7}}
        )
        self.assertTrue(applied)
        self.assertEqual(patched["params"]["follow_up_window_secs"], 7)
        self.assertAlmostEqual(float(patched["params"]["vad"]["start_threshold"]), 0.72, places=6)
        self.assertAlmostEqual(float(patched["params"]["wake"]["wake_threshold"]), 0.091, places=6)
        self.assertAlmostEqual(float(patched["params"]["wake"]["min_rms"]), 0.0042, places=6)
        self.assertAlmostEqual(float(patched["params"]["barge_in"]["barge_in_rms"]), 0.135, places=6)
        self.assertEqual(patched["params"]["barge_in"]["barge_in_chunks"], 17)

        # Malformed inner params must return applied=False and leave state untouched.
        before = sw.get_live_audio_settings()
        for bad in (
            {"params": {"wake": {"wake_threshold": "bad"}}},
            {"params": {"vad": {"start_threshold": "bad"}}},
            {"params": {"vad": {"start_threshold": 0.2, "keep_threshold": 0.5}}},
            {"params": {"barge_in": {"barge_in_rms": 0.0}}},
            {"params": {"asr_prompt": 123}},
        ):
            with self.subTest(bad=bad):
                res, was_applied = sw._apply_audio_settings_checked(bad)
                self.assertFalse(was_applied)
                self.assertEqual(res, before)
                self.assertEqual(sw.get_live_audio_settings(), before)

        # Standalone params.asr_prompt is recognized and applied.
        prompt_cfg, prompt_applied = sw._apply_audio_settings_checked(
            {"params": {"asr_prompt": "  客厅，书房  "}}
        )
        self.assertTrue(prompt_applied)
        self.assertEqual(prompt_cfg["params"]["asr_prompt"], "客厅，书房")

    def test_build_kws_loose_preserves_three_decimal_threshold_precision(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            kws_dir = Path(tmp) / "kws"
            kws_dir.mkdir()
            for name in (
                "tokens.txt",
                "encoder-epoch-99-avg-1.int8.onnx",
                "decoder-epoch-99-avg-1.int8.onnx",
                "joiner-epoch-99-avg-1.int8.onnx",
            ):
                (kws_dir / name).write_text("", encoding="utf-8")
            kw_file = Path(tmp) / "keywords.txt"
            kw_file.write_text("h uā h uā :2.60 #0.10\n", encoding="utf-8")

            captured: dict[str, object] = {}

            def fake_spotter(**kwargs):
                captured["text"] = Path(kwargs["keywords_file"]).read_text(encoding="utf-8")
                captured["threshold"] = kwargs["keywords_threshold"]
                return object()

            fake_sherpa = types.SimpleNamespace(KeywordSpotter=fake_spotter)
            with (
                mock.patch.object(sw, "sherpa_onnx", fake_sherpa),
                mock.patch.object(sw, "KWS_DIR", kws_dir),
                mock.patch.object(sw, "KEYWORDS_FILE", kw_file),
                mock.patch.object(sw.tempfile, "gettempdir", return_value=tmp),
            ):
                sw.build_kws_loose(loose_score=3.8, loose_threshold=0.015)

        self.assertIn("#0.015", str(captured["text"]))
        self.assertNotIn("#0.01\n", str(captured["text"]))
        self.assertAlmostEqual(float(captured["threshold"]), 0.015, places=6)

    def test_dualmic_loop_respawns_when_thresholds_change_during_popen(self) -> None:
        watcher = sw.DualMicWakeWatcher(threshold=0.06, min_rms=0.002)
        cmds: list[list[str]] = []
        procs: list[object] = []

        class _FakeProc:
            def __init__(self) -> None:
                self.terminated = False
                self.stdout = iter([])
                self.stderr = None

            def poll(self):
                return 0 if self.terminated else None

            def terminate(self) -> None:
                self.terminated = True

            def wait(self, timeout=None) -> int:
                self.terminated = True
                return 0

            def kill(self) -> None:
                self.terminated = True

        def fake_popen(cmd, **_kwargs):
            cmds.append(list(cmd))
            proc = _FakeProc()
            procs.append(proc)
            if len(cmds) == 1:
                # Simulate a WS threshold update arriving mid-Popen before _proc is stored.
                watcher.update_thresholds(0.03, 0.0012)
            else:
                watcher._stop_ev.set()
            return proc

        with mock.patch.object(sw.subprocess, "Popen", side_effect=fake_popen):
            watcher._loop()

        self.assertEqual(len(cmds), 2)
        self.assertTrue(procs[0].terminated)
        self.assertEqual(cmds[0][cmds[0].index("--threshold") + 1], "0.0600")
        self.assertEqual(cmds[0][cmds[0].index("--min-rms") + 1], "0.00200")
        self.assertEqual(cmds[1][cmds[1].index("--threshold") + 1], "0.0300")
        self.assertEqual(cmds[1][cmds[1].index("--min-rms") + 1], "0.00120")

    def test_follow_up_empty_and_blip_timeout_post_finish(self) -> None:
        import itertools

        class _FakeMic:
            def __init__(self, frames: list[np.ndarray]) -> None:
                self._frames = iter(frames)

            def read(self) -> np.ndarray | None:
                return next(self._frames, None)

        events_log: list[tuple[str, dict[str, object]]] = []
        fake_events = types.SimpleNamespace(post=lambda ev, **kw: events_log.append((ev, kw)))

        # 1) Blip followed by onset timeout posts finish(source="vad_blip_timeout").
        sw.apply_vad_config({"sensitivity_pct": 100})
        blip_frames = [np.full(320, 0.05, dtype=np.float32) for _ in range(2)] + [
            np.full(320, 0.0, dtype=np.float32) for _ in range(80)
        ]
        clock_blip = itertools.count(0.0, 0.02)
        with (
            mock.patch.object(sw, "ONSET_TIMEOUT_SECS", 0.5),
            mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock_blip)),
        ):
            audio, vad_end = sw.capture_command(_FakeMic(blip_frames), fake_events)
        self.assertIsNotNone(vad_end)
        self.assertEqual(audio.size, 0)
        self.assertEqual(
            events_log,
            [("speech_start", {"source": "vad"}), ("finish", {"source": "vad_blip_timeout"})],
        )

        # 2) Truly silent timeout posts no spurious finish.
        events_log.clear()
        silent_frames = [np.full(320, 0.0, dtype=np.float32) for _ in range(40)]
        clock_silent = itertools.count(0.0, 0.02)
        with (
            mock.patch.object(sw, "ONSET_TIMEOUT_SECS", 0.3),
            mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock_silent)),
        ):
            audio_silent, vad_end_silent = sw.capture_command(_FakeMic(silent_frames), fake_events)
        self.assertIsNotNone(vad_end_silent)
        self.assertEqual(audio_silent.size, 0)
        self.assertEqual(events_log, [])

        # 3) Follow-up empty/punctuation ASR branch posts finish(source="follow_up_empty").
        events_log.clear()
        fake_speaker = types.SimpleNamespace(
            ack_ev=sw.threading.Event(),
            play_ack_async=lambda: None,
        )
        with (
            mock.patch.object(
                sw,
                "capture_command",
                return_value=(np.full(1600, 0.05, dtype=np.float32), 1.0),
            ),
            mock.patch.object(sw, "transcribe_utterance", return_value=("。", "sensevoice")),
        ):
            res = sw.run_turn(
                _FakeMic([]),
                None,
                None,
                None,
                fake_speaker,
                fake_events,
                "follow_up",
                is_follow_up=True,
            )
        self.assertEqual(res, "silence")
        self.assertEqual(
            events_log,
            [("speech_end", {"source": "vad"}), ("finish", {"source": "follow_up_empty"})],
        )


class TestContinuousVoiceEdgeGlue(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_audio = sw.get_live_audio_settings()

    def tearDown(self) -> None:
        sw.apply_audio_settings(self._orig_audio)

    def test_config_knobs_and_no_reply_helpers(self) -> None:
        self.assertEqual(sw.BARGE_IN_SUSPECT_CHUNKS, 3)
        self.assertAlmostEqual(sw.BARGE_IN_CONFIRM_WINDOW_SECS, 0.40, places=6)
        self.assertEqual(sw.NO_REPLY_TOKEN, "[NO_REPLY]")

        for positive in (
            "[NO_REPLY]",
            "  [no_reply]. ",
            "[No_Reply] ... [no_reply]!",
            "。[NO_REPLY]。",
            "[[NO_REPLY]]",
        ):
            with self.subTest(positive=positive):
                self.assertTrue(sw.is_no_reply(positive))

        for negative in (
            None,
            "",
            "   ",
            "...",
            "no reply",
            "[NO_REPLY",
            "[NO_REPLY] Sure thing.",
            "[NO_REPLY] 42",
            "[NO_REPLY] 你好",
        ):
            with self.subTest(negative=negative):
                self.assertFalse(sw.is_no_reply(negative))

        self.assertEqual(sw.strip_no_reply_token("  [NO_REPLY]  Hello!  "), "Hello!")
        self.assertEqual(
            sw.strip_no_reply_token("[no_reply][NO_REPLY] 你好世界 [No_Reply] "),
            "你好世界",
        )
        self.assertEqual(sw.strip_no_reply_token("[NO_REPLY]"), "")
        self.assertEqual(sw.strip_no_reply_token("keep [NO_REPLY] inside"), "keep [NO_REPLY] inside")
        self.assertEqual(sw.strip_no_reply_token("  plain text  "), "plain text")

    def test_strip_spoken_tags_strips_emotion_including_thinking_and_xml(self) -> None:
        self.assertEqual(sw.strip_spoken_tags("[thinking] final answer"), "final answer")
        self.assertEqual(sw.strip_spoken_tags("【THINKING】 思考中"), "思考中")
        self.assertEqual(sw.strip_spoken_tags("[sad] Sorry about that."), "Sorry about that.")
        self.assertEqual(sw.strip_spoken_tags("Hello [excited] world!"), "Hello world!")
        self.assertEqual(sw.strip_spoken_tags("【happy】你好"), "你好")
        self.assertEqual(sw.strip_spoken_tags("<think>secret</think>outer"), "outer")
        self.assertEqual(sw.strip_spoken_tags("a <thinking>hidden</thinking> b"), "a b")
        self.assertEqual(sw.strip_spoken_tags("[foo] keep me"), "[foo] keep me")
        self.assertAlmostEqual(float(sw.vad_params_from_sensitivity(60)["speech_rms_threshold"]), 0.0038, places=6)
        self.assertAlmostEqual(sw.SPEECH_RMS_THRESHOLD, 0.0038, places=6)

    def test_daemon_event_poster_post_and_post_control(self) -> None:
        seen: list[tuple[str, dict[str, object]]] = []

        class _FakeResp:
            def read(self) -> bytes:
                return b'{"ok": true}'

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        def fake_urlopen(req, timeout=None):
            seen.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            return _FakeResp()

        with mock.patch.object(sw.urllib.request, "urlopen", side_effect=fake_urlopen):
            poster = sw.DaemonEventPoster("http://127.0.0.1:18999/")
            poster.post("barge_in", interrupted_text="你好 [interrupted]", no_reply=None)
            poster.post_control("barge_in_suspect", timestamp=123.5, rms=0.12345, turn_id="t1")
            poster.post_control("window_timeout", timestamp=124.0, turn_id=None)
            poster.close(timeout=2.0)

        self.assertEqual(
            seen,
            [
                (
                    "http://127.0.0.1:18999/api/voice/event",
                    {"event": "barge_in", "interrupted_text": "你好 [interrupted]"},
                ),
                (
                    "http://127.0.0.1:18999/api/voice/control",
                    {"kind": "barge_in_suspect", "timestamp": 123.5, "rms": 0.12345, "turn_id": "t1"},
                ),
                (
                    "http://127.0.0.1:18999/api/voice/control",
                    {"kind": "window_timeout", "timestamp": 124.0, "turn_id": None},
                ),
            ],
        )

    def test_streaming_speaker_cursor_and_sliced_pause_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            speak_dir = Path(tmp) / "speak"
            speak_dir.mkdir()
            fake_tts = types.SimpleNamespace(sample_rate=24000, num_speakers=1)
            fake_events = types.SimpleNamespace(post=lambda *_a, **_kw: None)

            first_slice_written = threading.Event()
            all_slices: list[bytes] = []
            popen_calls = 0

            class _SlowStdin:
                def __init__(self) -> None:
                    self.closed = False

                def write(self, data: bytes) -> int:
                    all_slices.append(bytes(data))
                    return len(data)

                def flush(self) -> None:
                    pass

                def close(self) -> None:
                    self.closed = True

            class _SlowProc:
                def __init__(self) -> None:
                    self.stdin = _SlowStdin()
                    self.terminated = False

                def poll(self):
                    return 0 if (self.terminated or self.stdin.closed) else None

                def wait(self, timeout=None) -> int:
                    return 0

                def terminate(self) -> None:
                    self.terminated = True

            procs: list[_SlowProc] = []

            def fake_popen(_cmd, **_kw):
                nonlocal popen_calls
                popen_calls += 1
                p = _SlowProc()
                procs.append(p)
                return p

            pcm = bytes([1, 0]) * (480 * 4)  # 4 slices of 960 bytes @ 24 kHz

            def fake_stream(_clean, _cancel_ev):
                # Split across two streamed Qwen chunks for the same clause; second chunk
                # must not duplicate clause text or double-count total_chars.
                yield pcm[:1920], 24000, "qwen"
                yield pcm[1920:], 24000, "qwen"

            with (
                mock.patch.object(sw, "SPEAK_DIR", speak_dir),
                mock.patch.object(sw, "TTS_ENGINE", "qwen"),
                mock.patch.object(sw.subprocess, "Popen", side_effect=fake_popen),
                mock.patch.object(sw, "stream_qwen_pcm", side_effect=fake_stream),
            ):
                speaker = sw.StreamingSpeaker(fake_tts, (b"", 24000), fake_events)
                self.assertEqual(speaker.interrupted_text(), "[interrupted]")
                self.assertFalse(speaker.paused)
                speaker.begin_turn_cursor("turn-1")
                # Pause after first slice is written (check synchronously by wrapping write).
                orig_write = _SlowStdin.write

                def write_and_pause(self_stdin, data: bytes) -> int:
                    n = orig_write(self_stdin, data)
                    if len(all_slices) == 1:
                        speaker.pause()
                        first_slice_written.set()
                    return n

                with mock.patch.object(_SlowStdin, "write", write_and_pause):
                    cq = sw.queue.Queue()
                    cq.put("你好世界")
                    cq.put(None)
                    th = speaker.start_stream(cq)
                    self.assertTrue(first_slice_written.wait(timeout=2.0))
                    sw.time.sleep(0.05)
                    self.assertTrue(speaker.paused)
                    self.assertEqual(len(all_slices), 1)
                    self.assertFalse(procs[0].terminated)
                    snap = speaker.cursor_snapshot(timestamp=42.0)
                    self.assertEqual(
                        snap,
                        {
                            "timestamp": 42.0,
                            "turn_id": "turn-1",
                            "played_chars": 2,
                            "total_chars": 4,
                            "text_prefix": "你好",
                        },
                    )
                    self.assertEqual(speaker.interrupted_text(), "你好 [interrupted]")
                    speaker.resume()
                    th.join(timeout=5.0)

            self.assertFalse(th.is_alive())
            self.assertEqual(popen_calls, 1)
            self.assertEqual([len(s) for s in all_slices], [960, 960, 960, 960])
            self.assertEqual(b"".join(all_slices), pcm)
            self.assertEqual(speaker.cursor_snapshot(timestamp=43.0)["text_prefix"], "你好世界")
            self.assertEqual(speaker.cursor_snapshot(timestamp=43.0)["played_chars"], 4)
            self.assertEqual(speaker.cursor_snapshot(timestamp=43.0)["total_chars"], 4)

    def test_wait_with_barge_in_two_stage_confirm_and_wake(self) -> None:
        sw.apply_audio_settings(
            {"params": {"barge_in": {"enabled": True, "barge_in_rms": 0.10, "barge_in_chunks": 5}}}
        )

        class _SeqMic:
            def __init__(self, frames: list[np.ndarray | None]) -> None:
                self._frames = iter(frames)

            def read(self) -> np.ndarray | None:
                return next(self._frames, None)

        class _AliveThread:
            def __init__(self, alive: bool = True) -> None:
                self._alive = alive

            def is_alive(self) -> bool:
                return self._alive

        class _SpySpeaker:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def pause(self) -> None:
                self.calls.append("pause")

            def resume(self) -> None:
                self.calls.append("resume")

            def stop(self) -> None:
                self.calls.append("stop")

            def cursor_snapshot(self) -> dict[str, object]:
                self.calls.append("snapshot")
                return {
                    "timestamp": 99.0,
                    "turn_id": "t7",
                    "played_chars": 2,
                    "total_chars": 6,
                    "text_prefix": "你好",
                }

        class _SpyCancel:
            def __init__(self) -> None:
                self.cancelled = False

            def cancel(self) -> None:
                self.cancelled = True

        controls: list[tuple[str, dict[str, object]]] = []
        fake_events = types.SimpleNamespace(
            post_control=lambda kind, **kw: controls.append((kind, kw))
        )
        speaker = _SpySpeaker()
        cancel = _SpyCancel()
        loud = np.full(320, 0.25, dtype=np.float32)

        import itertools
        clock = itertools.count(1.0, 0.1)  # passes ACK_GUARD_SECS after 4 ticks
        with mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock)):
            res = sw.wait_with_barge_in(
                _SeqMic([loud] * 12),
                None,
                None,
                speaker,
                _AliveThread(True),
                cancel=cancel,
                events=fake_events,
                turn_id="t7",
                suspect_chunks=2,
                confirm_window_secs=0.40,
            )

        self.assertEqual(res, "barge_in")
        self.assertTrue(cancel.cancelled)
        self.assertEqual(speaker.calls, ["pause", "snapshot", "stop"])
        self.assertEqual([k for k, _ in controls], ["barge_in_suspect", "playback_cursor", "cancel_generation"])
        self.assertEqual(controls[0][1]["turn_id"], "t7")
        self.assertAlmostEqual(float(controls[0][1]["rms"]), 0.25, places=4)
        self.assertEqual(controls[1][1]["text_prefix"], "你好")
        self.assertEqual(controls[2][1]["reason"], "barge_in")
        self.assertEqual(controls[2][1]["turn_id"], "t7")

        # Wake word confirms immediately and emits playback_cursor + cancel_generation.
        controls.clear()
        speaker2 = _SpySpeaker()
        cancel2 = _SpyCancel()

        class _FakeKws:
            def __init__(self) -> None:
                self._ready = False

            def reset_stream(self, _s) -> None:
                pass

            def is_ready(self, _s) -> bool:
                if self._ready:
                    self._ready = False
                    return True
                return False

            def decode_stream(self, _s) -> None:
                pass

            def get_result(self, _s) -> str:
                return "花花"

        class _FakeKstream:
            def __init__(self, kws: _FakeKws) -> None:
                self._kws = kws

            def accept_waveform(self, _sr: int, _arr: np.ndarray) -> None:
                self._kws._ready = True

        fake_kws = _FakeKws()
        quiet = np.zeros(320, dtype=np.float32)
        clock2 = itertools.count(1.0, 0.2)
        with mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock2)):
            res2 = sw.wait_with_barge_in(
                _SeqMic([quiet] * 5),
                fake_kws,
                _FakeKstream(fake_kws),
                speaker2,
                _AliveThread(True),
                cancel=cancel2,
                events=fake_events,
                turn_id="t8",
            )
        self.assertEqual(res2, "barge_in")
        self.assertTrue(cancel2.cancelled)
        self.assertEqual(speaker2.calls, ["pause", "snapshot", "stop"])
        self.assertEqual([k for k, _ in controls], ["playback_cursor", "cancel_generation"])

        # barge_chunks == 1 emits suspect and confirms on the first loud chunk.
        sw.apply_audio_settings(
            {"params": {"barge_in": {"enabled": True, "barge_in_rms": 0.10, "barge_in_chunks": 1}}}
        )
        controls.clear()
        speaker3 = _SpySpeaker()
        cancel3 = _SpyCancel()
        clock3 = itertools.count(1.0, 0.2)
        with mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock3)):
            res3 = sw.wait_with_barge_in(
                _SeqMic([loud] * 5),
                None,
                None,
                speaker3,
                _AliveThread(True),
                cancel=cancel3,
                events=fake_events,
                turn_id="t9",
            )
        self.assertEqual(res3, "barge_in")
        self.assertEqual(speaker3.calls, ["pause", "snapshot", "stop"])
        self.assertEqual([k for k, _ in controls], ["barge_in_suspect", "playback_cursor", "cancel_generation"])

    def test_wait_with_barge_in_false_interruption_recovery_and_exit_resume(self) -> None:
        sw.apply_audio_settings(
            {"params": {"barge_in": {"enabled": True, "barge_in_rms": 0.10, "barge_in_chunks": 6}}}
        )

        class _SeqMic:
            def __init__(self, frames: list[np.ndarray | None]) -> None:
                self._frames = iter(frames)

            def read(self) -> np.ndarray | None:
                return next(self._frames, None)

        class _FiniteThread:
            def __init__(self, ticks: int) -> None:
                self._left = ticks

            def is_alive(self) -> bool:
                self._left -= 1
                return self._left >= 0

        class _SpySpeaker:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def pause(self) -> None:
                self.calls.append("pause")

            def resume(self) -> None:
                self.calls.append("resume")

            def stop(self) -> None:
                self.calls.append("stop")

        loud = np.full(320, 0.25, dtype=np.float32)
        quiet = np.zeros(320, dtype=np.float32)
        frames = [quiet] * 4 + [loud] * 2 + [quiet] * 6
        controls: list[tuple[str, dict[str, object]]] = []
        fake_events = types.SimpleNamespace(
            post_control=lambda kind, **kw: controls.append((kind, kw))
        )
        speaker = _SpySpeaker()

        import itertools
        clock = itertools.count(0.0, 0.1)
        with mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock)):
            res = sw.wait_with_barge_in(
                _SeqMic(frames),
                None,
                None,
                speaker,
                _FiniteThread(len(frames)),
                events=fake_events,
                suspect_chunks=2,
                confirm_window_secs=0.35,
            )
        self.assertIsNone(res)
        # First resume is unconfirmed recovery; second resume is clean loop exit.
        self.assertEqual(speaker.calls, ["pause", "resume", "resume"])
        self.assertEqual([k for k, _ in controls], ["barge_in_suspect"])

        # Mic death calls cancel, stop, and resume.
        speaker_dead = _SpySpeaker()
        cancelled: list[bool] = []
        fake_cancel = types.SimpleNamespace(cancel=lambda: cancelled.append(True))
        res_dead = sw.wait_with_barge_in(
            _SeqMic([None]),
            None,
            None,
            speaker_dead,
            _FiniteThread(3),
            cancel=fake_cancel,
        )
        self.assertIsNone(res_dead)
        self.assertEqual(cancelled, [True])
        self.assertEqual(speaker_dead.calls, ["stop", "resume"])

    def test_wait_with_barge_in_preserves_preroll_chunks(self) -> None:
        sw.apply_audio_settings(
            {"params": {"barge_in": {"enabled": True, "barge_in_rms": 0.030, "barge_in_chunks": 3}}}
        )

        class _PrerollMic:
            def __init__(self, frames: list[np.ndarray]) -> None:
                self._frames = iter(frames)
                self.pushed: list[np.ndarray] = []

            def push_preroll(self, chunks: list[np.ndarray]) -> None:
                self.pushed = list(chunks)

            def read(self) -> np.ndarray | None:
                return next(self._frames, None)

        class _AliveThread:
            def is_alive(self) -> bool:
                return True

        class _SpySpeaker:
            def pause(self) -> None:
                pass

            def resume(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def cursor_snapshot(self) -> dict[str, object]:
                return {}

        guard = [np.zeros(320, dtype=np.float32)] * 3
        quiet_pre = [np.full(320, 0.005 * i, dtype=np.float32) for i in range(1, 3)]
        loud = [np.full(320, 0.040 + 0.005 * i, dtype=np.float32) for i in range(3)]
        mic = _PrerollMic(guard + quiet_pre + loud)

        import itertools
        clock = itertools.count(1.0, 0.1)
        with mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock)):
            res = sw.wait_with_barge_in(
                mic,
                None,
                None,
                _SpySpeaker(),
                _AliveThread(),
                suspect_chunks=2,
                confirm_window_secs=0.40,
            )

        self.assertEqual(res, "barge_in")
        self.assertEqual(len(mic.pushed), 5)
        for got, exp in zip(mic.pushed, quiet_pre + loud):
            self.assertTrue(np.array_equal(got, exp))

        # Verify real Mic.push_preroll prepends and Mic.read() drains in order.
        real_mic = sw.Mic()
        real_mic.push_preroll([quiet_pre[1], loud[0]])
        real_mic.push_preroll([quiet_pre[0]])
        self.assertTrue(np.array_equal(real_mic.read(), quiet_pre[0]))
        self.assertTrue(np.array_equal(real_mic.read(), quiet_pre[1]))
        self.assertTrue(np.array_equal(real_mic.read(), loud[0]))

    def test_stream_daemon_turn_strips_no_reply_and_skips_empty_clause(self) -> None:
        def _run_with_sse(sse_lines: list[bytes]) -> tuple[list[str], str]:
            class _FakeResp:
                status = 200

                def __iter__(self):
                    return iter(sse_lines)

                def read(self) -> bytes:
                    return b""

            class _FakeConn:
                def __init__(self, *_a, **_kw) -> None:
                    pass

                def request(self, *_a, **_kw) -> None:
                    pass

                def getresponse(self) -> _FakeResp:
                    return _FakeResp()

                def close(self) -> None:
                    pass

            cq: sw.queue.Queue[str | None] = sw.queue.Queue()
            with mock.patch.object(sw.http.client, "HTTPConnection", _FakeConn):
                reply, _tok, err = sw.stream_daemon_turn("hi", cq, sw.TurnStreamCancel())
            self.assertIsNone(err)
            pushed: list[str] = []
            while not cq.empty():
                pushed.append(cq.get_nowait())
            return pushed, reply

        pushed_mixed, reply_mixed = _run_with_sse(
            [
                b"event: clause\n",
                b'data: {"clause": "[NO_REPLY]"}\n',
                b"\n",
                b"event: clause\n",
                b'data: {"clause": " [no_reply] \xe4\xbd\xa0\xe5\xa5\xbd "}\n',
                b"\n",
                b"event: done\n",
                b'data: {"reply": "[NO_REPLY] \xe4\xbd\xa0\xe5\xa5\xbd"}\n',
                b"\n",
            ]
        )
        self.assertEqual(pushed_mixed, ["你好"])
        self.assertEqual(reply_mixed, "[NO_REPLY] 你好")

        pushed_only, reply_only = _run_with_sse(
            [
                b"event: done\n",
                b'data: {"reply": "  [NO_REPLY]  "}\n',
                b"\n",
            ]
        )
        self.assertEqual(pushed_only, [])
        self.assertEqual(reply_only, "[NO_REPLY]")

        # Clause emotion metadata passes through as (text, emotion) while plain clauses stay str.
        pushed_em, reply_em = _run_with_sse(
            [
                b"event: clause\n",
                b'data: {"clause": "Oof, rough.", "index": 0, "emotion": "neutral"}\n',
                b"\n",
                b"event: clause\n",
                b'data: {"clause": "Can you check?", "index": 1, "emotion": "SAD"}\n',
                b"\n",
                b"event: clause\n",
                b'data: {"clause": "Plain clause.", "index": 2}\n',
                b"\n",
                b"event: done\n",
                b'data: {"reply": "Oof, rough. Can you check? Plain clause."}\n',
                b"\n",
            ]
        )
        self.assertEqual(
            pushed_em,
            [("Oof, rough.", "neutral"), ("Can you check?", "sad"), "Plain clause."],
        )
        self.assertEqual(reply_em, "Oof, rough. Can you check? Plain clause.")

        for raw_punct in ("[NO_REPLY].", "。[NO_REPLY]。"):
            with self.subTest(raw_punct=raw_punct, mode="clause"):
                pushed_c, reply_c = _run_with_sse(
                    [
                        b"event: clause\n",
                        f'data: {json.dumps({"clause": raw_punct}, ensure_ascii=False)}\n'.encode("utf-8"),
                        b"\n",
                        b"event: done\n",
                        f'data: {json.dumps({"reply": raw_punct}, ensure_ascii=False)}\n'.encode("utf-8"),
                        b"\n",
                    ]
                )
                self.assertEqual(pushed_c, [])
                self.assertEqual(reply_c, raw_punct)
            with self.subTest(raw_punct=raw_punct, mode="done"):
                pushed_d, reply_d = _run_with_sse(
                    [
                        b"event: done\n",
                        f'data: {json.dumps({"reply": raw_punct}, ensure_ascii=False)}\n'.encode("utf-8"),
                        b"\n",
                    ]
                )
                self.assertEqual(pushed_d, [])
                self.assertEqual(reply_d, raw_punct)

    def test_run_turn_no_reply_and_barge_in_events(self) -> None:
        events_log: list[tuple[str, dict[str, object]]] = []
        fake_events = types.SimpleNamespace(
            post=lambda ev, **kw: events_log.append((ev, kw)),
            post_control=lambda *_a, **_kw: None,
        )
        cursor_calls: list[str] = []

        class _FakeSpeaker:
            ack_ev = sw.threading.Event()
            first_audio_ts = 1.0
            done_ts = 1.1

            def begin_turn_cursor(self, turn_id: str = "") -> None:
                cursor_calls.append(turn_id)

            def start_stream(self, _cq):
                th = threading.Thread(target=lambda: None)
                th.start()
                return th

            def interrupted_text(self) -> str:
                return "你好 [interrupted]"

            def play_ack_async(self) -> None:
                pass

        class _NoopMic:
            def read(self):
                return None

        # 1) Follow-up [NO_REPLY] suppresses TTS and returns 'no_reply'.
        with (
            mock.patch.object(
                sw,
                "capture_command",
                return_value=(np.full(1600, 0.05, dtype=np.float32), 1.0),
            ),
            mock.patch.object(sw, "transcribe_utterance", return_value=("电视声音", "sensevoice")),
            mock.patch.object(sw, "stream_daemon_turn", return_value=("[NO_REPLY].", 1.0, None)),
            mock.patch.object(sw, "wait_with_barge_in", return_value=None),
        ):
            res = sw.run_turn(
                _NoopMic(),
                None,
                None,
                None,
                _FakeSpeaker(),
                fake_events,
                "follow_up",
                is_follow_up=True,
            )
        self.assertEqual(res, "no_reply")
        self.assertEqual(cursor_calls, [""])
        self.assertEqual(
            events_log,
            [
                ("speech_end", {"source": "vad"}),
                ("finish", {"source": "no_reply", "no_reply": True}),
            ],
        )

        # 2) Barge-in posts interrupted_text on event.
        events_log.clear()
        with (
            mock.patch.object(
                sw,
                "capture_command",
                return_value=(np.full(1600, 0.05, dtype=np.float32), 1.0),
            ),
            mock.patch.object(sw, "transcribe_utterance", return_value=("讲个故事", "sensevoice")),
            mock.patch.object(sw, "stream_daemon_turn", return_value=("你好世界", 1.0, None)),
            mock.patch.object(sw, "wait_with_barge_in", return_value="barge_in"),
        ):
            res_bi = sw.run_turn(
                _NoopMic(),
                None,
                None,
                None,
                _FakeSpeaker(),
                fake_events,
                "tap/api",
            )
        self.assertEqual(res_bi, "barge_in")
        self.assertEqual(
            events_log[-1],
            ("barge_in", {"source": "barge_in", "interrupted_text": "你好 [interrupted]"}),
        )

    def test_main_no_reply_keeps_follow_up_window_and_silence_posts_window_timeout(self) -> None:
        sw.apply_audio_settings({"settings": {"follow_up_window_secs": 12}})
        controls: list[tuple[str, dict[str, object]]] = []
        turn_calls: list[dict[str, object]] = []
        outcomes = iter(["ok", "no_reply", "silence"])

        class _FakePoster:
            def __init__(self, _base_url: str) -> None:
                pass

            def post(self, *_a, **_kw) -> None:
                pass

            def post_control(self, kind: str, **kw) -> None:
                controls.append((kind, kw))

            def close(self, timeout: float = 1.0) -> None:
                pass

        class _FakeWsWatcher:
            def __init__(self, _url: str, on_listen, on_audio_settings=None) -> None:
                on_listen()

            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def set_in_turn(self, _active: bool) -> None:
                pass

        class _FakeMic:
            def __init__(self) -> None:
                self._count = 0

            def open(self) -> None:
                pass

            def close(self) -> None:
                pass

            def read(self) -> np.ndarray | None:
                self._count += 1
                if self._count == 1:
                    return np.zeros(320, dtype=np.float32)
                return None

        class _FakeSpeaker:
            def __init__(self, *_a) -> None:
                self.speaking_ev = threading.Event()
                self.ack_ev = threading.Event()

            def stop(self) -> None:
                pass

        def fake_run_turn(*_a, onset_timeout_secs=None, is_follow_up=False, **_kw):
            turn_calls.append(
                {"onset_timeout_secs": onset_timeout_secs, "is_follow_up": is_follow_up}
            )
            return next(outcomes)

        mono_vals = iter([100.0, 103.5, 104.0, 105.0, 106.0])
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            speak_dir = Path(tmp) / "speak"
            with (
                mock.patch.object(sw, "STATE_DIR", state_dir),
                mock.patch.object(sw, "SPEAK_DIR", speak_dir),
                mock.patch.object(sw, "WAKE_ENGINE", "sherpa"),
                mock.patch.object(sw, "sherpa_onnx", types.SimpleNamespace()),
                mock.patch.object(sw, "DaemonEventPoster", _FakePoster),
                mock.patch.object(sw, "ExternalStateWsWatcher", _FakeWsWatcher),
                mock.patch.object(
                    sw,
                    "build_kws",
                    return_value=types.SimpleNamespace(
                        create_stream=lambda: types.SimpleNamespace(
                            accept_waveform=lambda _sr, _samples: None
                        ),
                        is_ready=lambda _s: False,
                        reset_stream=lambda _s: None,
                    ),
                ),
                mock.patch.object(sw, "build_asr", return_value=object()),
                mock.patch.object(sw, "build_tts", return_value=object()),
                mock.patch.object(sw, "load_ack_pcm", return_value=(b"", 24000)),
                mock.patch.object(sw, "StreamingSpeaker", _FakeSpeaker),
                mock.patch.object(sw, "Mic", _FakeMic),
                mock.patch.object(sw, "run_turn", side_effect=fake_run_turn),
                mock.patch.object(sw.signal, "signal"),
                mock.patch.object(sw.time, "sleep", side_effect=KeyboardInterrupt),
                mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(mono_vals)),
                mock.patch.object(sw.time, "time", return_value=500.0),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    sw.main()

        self.assertEqual(len(turn_calls), 3)
        self.assertEqual(turn_calls[0], {"onset_timeout_secs": None, "is_follow_up": False})
        self.assertEqual(turn_calls[1], {"onset_timeout_secs": 12.0, "is_follow_up": True})
        self.assertTrue(turn_calls[2]["is_follow_up"])
        self.assertAlmostEqual(float(turn_calls[2]["onset_timeout_secs"]), 8.5, places=6)
        self.assertEqual(
            controls,
            [("window_timeout", {"timestamp": 500.0, "turn_id": None})],
        )


class TestSmartTurnIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_vad = sw.get_live_vad_config()
        sw.apply_vad_config({"sensitivity_pct": 60})

    def tearDown(self) -> None:
        sw.apply_vad_config(self._saved_vad)

    def test_whisper_log_mel_features_shapes_alignment_and_finiteness(self) -> None:
        sr = 16000
        t1 = np.arange(sr, dtype=np.float32) / sr
        tone_1s = (0.3 * np.sin(2.0 * math.pi * 440.0 * t1)).astype(np.float32)

        short_feat = sw.whisper_log_mel_features(tone_1s, sample_rate=sr)
        self.assertEqual(short_feat.shape, (1, 80, 800))
        self.assertEqual(short_feat.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(short_feat)))
        # Left-padded: first 600 frames are pure silence, last 80 frames carry tone energy.
        self.assertLess(float(np.max(short_feat[0, :, :600])), float(np.max(short_feat[0, :, 720:])))

        exact_audio = np.zeros(8 * sr, dtype=np.float32)
        exact_audio[-sr:] = tone_1s
        exact_feat = sw.whisper_log_mel_features(exact_audio, sample_rate=sr)
        self.assertEqual(exact_feat.shape, (1, 80, 800))
        self.assertEqual(exact_feat.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(exact_feat)))
        self.assertTrue(np.array_equal(short_feat, exact_feat))

        prefix = (0.4 * np.sin(2.0 * math.pi * 1200.0 * np.arange(2 * sr, dtype=np.float32) / sr)).astype(np.float32)
        long_audio = np.concatenate([prefix, exact_audio])
        long_feat = sw.whisper_log_mel_features(long_audio, sample_rate=sr)
        self.assertEqual(long_feat.shape, (1, 80, 800))
        self.assertEqual(long_feat.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(long_feat)))
        self.assertTrue(np.array_equal(long_feat, exact_feat))

    def test_whisper_log_mel_features_gain_invariance(self) -> None:
        sr = 16000
        t = np.arange(sr, dtype=np.float32) / sr
        wav = (0.3 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
        feat_full = sw.whisper_log_mel_features(wav, sample_rate=sr)
        feat_quiet = sw.whisper_log_mel_features(wav * np.float32(0.1), sample_rate=sr)
        self.assertTrue(np.all(np.isfinite(feat_full)))
        self.assertTrue(np.all(np.isfinite(feat_quiet)))
        self.assertTrue(np.allclose(feat_full, feat_quiet, atol=1e-2))

    def test_smart_turn_analyzer_mocked_onnxruntime(self) -> None:
        audio = np.full(1600, 0.1, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.onnx"
            analyzer_missing = sw.SmartTurnAnalyzer(missing, threshold=0.5, enabled=True)
            self.assertFalse(analyzer_missing.available)
            self.assertIsNone(analyzer_missing.predict(audio))

            model_file = Path(tmp) / "smart-turn-v3.2-cpu.onnx"
            model_file.write_bytes(b"fake-onnx")

            analyzer_disabled = sw.SmartTurnAnalyzer(model_file, threshold=0.5, enabled=False)
            self.assertFalse(analyzer_disabled.available)
            self.assertIsNone(analyzer_disabled.predict(audio))

            output_holder = {"value": np.array([[0.8]], dtype=np.float32)}
            captured: dict[str, object] = {}

            class _FakeSessionOptions:
                def __init__(self) -> None:
                    self.intra_op_num_threads = None
                    self.inter_op_num_threads = None
                    self.graph_optimization_level = None

            class _FakeSession:
                def __init__(self, path: str, sess_options=None, providers=None) -> None:
                    captured["path"] = path
                    captured["sess_options"] = sess_options
                    captured["providers"] = providers

                def get_inputs(self):
                    return [types.SimpleNamespace(name="input_features")]

                def run(self, _outputs, feed):
                    captured["input_keys"] = list(feed.keys())
                    captured["input_shape"] = feed["input_features"].shape
                    return [output_holder["value"]]

            fake_ort = types.SimpleNamespace(
                SessionOptions=_FakeSessionOptions,
                GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL="ORT_ENABLE_ALL"),
                InferenceSession=_FakeSession,
            )

            with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                analyzer = sw.SmartTurnAnalyzer(model_file, threshold=0.50, num_threads=3, enabled=True)

            self.assertTrue(analyzer.available)
            self.assertEqual(captured["path"], str(model_file))
            self.assertEqual(captured["providers"], ["CPUExecutionProvider"])
            opts = captured["sess_options"]
            self.assertEqual(opts.intra_op_num_threads, 3)
            self.assertEqual(opts.inter_op_num_threads, 1)
            self.assertEqual(opts.graph_optimization_level, "ORT_ENABLE_ALL")

            # Raw 0.8 stays 0.8 (no second sigmoid, which would produce ~0.69).
            res_high = analyzer.predict(audio)
            self.assertIsNotNone(res_high)
            assert res_high is not None
            self.assertTrue(res_high[0])
            self.assertAlmostEqual(res_high[1], 0.8, places=6)
            self.assertGreaterEqual(res_high[2], 0.0)
            self.assertEqual(captured["input_keys"], ["input_features"])
            self.assertEqual(captured["input_shape"], (1, 80, 800))

            output_holder["value"] = np.array([[0.2]], dtype=np.float32)
            res_low = analyzer.predict(audio)
            self.assertIsNotNone(res_low)
            assert res_low is not None
            self.assertFalse(res_low[0])
            self.assertAlmostEqual(res_low[1], 0.2, places=6)

            for bad in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(bad=bad):
                    output_holder["value"] = np.array([[bad]], dtype=np.float32)
                    self.assertIsNone(analyzer.predict(audio))

            self.assertIsNone(analyzer.predict(np.zeros(0, dtype=np.float32)))

    def test_capture_command_holds_incomplete_turn_and_preserves_start_audio(self) -> None:
        import itertools

        class _FakeMic:
            def __init__(self, frames: list[np.ndarray]) -> None:
                self._frames = iter(frames)

            def read(self) -> np.ndarray | None:
                return next(self._frames, None)

        class _FakeSmartTurn:
            def __init__(self, results: list[tuple[bool, float, float] | None], available: bool = True) -> None:
                self.available = available
                self._results = iter(results)
                self.seen_lengths: list[int] = []

            def predict(self, audio: np.ndarray, sample_rate: int = 16000):
                self.seen_lengths.append(int(audio.size))
                return next(self._results, (True, 0.9, 10.0))

        fake_events = types.SimpleNamespace(post=lambda *_a, **_kw: None)
        # First burst (marker amplitude 0.21), pause past hangover, quiet gap, second burst (0.31), final silence.
        burst1 = [np.full(320, 0.21, dtype=np.float32) for _ in range(15)]
        pause1 = [np.full(320, 0.0001, dtype=np.float32) for _ in range(38)]
        burst2 = [np.full(320, 0.31, dtype=np.float32) for _ in range(15)]
        pause2 = [np.full(320, 0.0001, dtype=np.float32) for _ in range(40)]
        frames = burst1 + pause1 + burst2 + pause2

        fake_st = _FakeSmartTurn([(False, 0.20, 12.0), (True, 0.88, 11.0)])
        clock = itertools.count(0.0, 0.02)
        with (
            mock.patch.object(sw, "SMART_TURN_RECHECK_SECS", 0.35),
            mock.patch.object(sw, "SMART_TURN_MAX_HOLD_SECS", 2.5),
            mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock)),
        ):
            audio, vad_end = sw.capture_command(_FakeMic(frames), fake_events, smart_turn=fake_st)

        self.assertIsNotNone(vad_end)
        self.assertIsNotNone(audio)
        assert audio is not None
        self.assertEqual(len(fake_st.seen_lengths), 2)
        self.assertGreater(fake_st.seen_lengths[1], fake_st.seen_lengths[0])
        # Original utterance start (burst1 at 0.21) and continuation (burst2 at 0.31) are both preserved.
        self.assertTrue(np.any(np.isclose(audio, 0.21, atol=1e-5)))
        self.assertTrue(np.any(np.isclose(audio, 0.31, atol=1e-5)))

        # Fallback: smart_turn=None and smart_turn.available=False both commit on first VAD end.
        for label, st in (("none", None), ("unavailable", _FakeSmartTurn([(False, 0.1, 5.0)], available=False))):
            with self.subTest(fallback=label):
                clock_fb = itertools.count(0.0, 0.02)
                with mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock_fb)):
                    audio_fb, vad_end_fb = sw.capture_command(_FakeMic(frames), fake_events, smart_turn=st)
                self.assertIsNotNone(vad_end_fb)
                self.assertIsNotNone(audio_fb)
                assert audio_fb is not None
                self.assertTrue(np.any(np.isclose(audio_fb, 0.21, atol=1e-5)))
                self.assertFalse(np.any(np.isclose(audio_fb, 0.31, atol=1e-5)))
                if st is not None:
                    self.assertEqual(st.seen_lengths, [])

        # Max-hold cap commits even when smart_turn keeps returning incomplete.
        silent_tail = [np.full(320, 0.0001, dtype=np.float32) for _ in range(180)]
        always_incomplete = _FakeSmartTurn([(False, 0.15, 10.0)] * 20)
        clock_max = itertools.count(0.0, 0.02)
        with (
            mock.patch.object(sw, "SMART_TURN_RECHECK_SECS", 0.35),
            mock.patch.object(sw, "SMART_TURN_MAX_HOLD_SECS", 1.0),
            mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock_max)),
        ):
            audio_max, vad_end_max = sw.capture_command(
                _FakeMic(burst1 + silent_tail),
                fake_events,
                smart_turn=always_incomplete,
            )
        self.assertIsNotNone(vad_end_max)
        self.assertIsNotNone(audio_max)
        assert audio_max is not None
        self.assertTrue(np.any(np.isclose(audio_max, 0.21, atol=1e-5)))
        self.assertGreaterEqual(len(always_incomplete.seen_lengths), 2)
        self.assertLessEqual(len(always_incomplete.seen_lengths), 4)

    def test_capture_command_skips_hold_at_max_utterance_and_zero_max_hold(self) -> None:
        import itertools

        class _FakeMic:
            def __init__(self, frames: list[np.ndarray]) -> None:
                self._frames = iter(frames)

            def read(self) -> np.ndarray | None:
                return next(self._frames, None)

        class _SpySmartTurn:
            def __init__(self) -> None:
                self.available = True
                self.calls = 0

            def predict(self, _audio: np.ndarray, sample_rate: int = 16000):
                self.calls += 1
                return (False, 0.10, 5.0)

        fake_events = types.SimpleNamespace(post=lambda *_a, **_kw: None)
        speech_frames = [np.full(320, 0.20, dtype=np.float32) for _ in range(60)]
        spy_max = _SpySmartTurn()
        clock_max = itertools.count(0.0, 0.02)
        with (
            mock.patch.object(sw, "MAX_UTTERANCE_SECS", 1.0),
            mock.patch.object(sw, "SMART_TURN_MAX_HOLD_SECS", 2.5),
            mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock_max)),
        ):
            audio_max, vad_end_max = sw.capture_command(_FakeMic(speech_frames), fake_events, smart_turn=spy_max)
        self.assertIsNotNone(vad_end_max)
        self.assertIsNotNone(audio_max)
        assert audio_max is not None
        self.assertEqual(audio_max.size, 16000)
        self.assertEqual(spy_max.calls, 0)

        burst = [np.full(320, 0.20, dtype=np.float32) for _ in range(15)]
        pause = [np.full(320, 0.0001, dtype=np.float32) for _ in range(40)]
        spy_zero = _SpySmartTurn()
        clock_zero = itertools.count(0.0, 0.02)
        with (
            mock.patch.object(sw, "SMART_TURN_MAX_HOLD_SECS", 0.0),
            mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock_zero)),
        ):
            audio_zero, vad_end_zero = sw.capture_command(_FakeMic(burst + pause), fake_events, smart_turn=spy_zero)
        self.assertIsNotNone(vad_end_zero)
        self.assertIsNotNone(audio_zero)
        self.assertEqual(spy_zero.calls, 0)

    def test_capture_command_resets_hold_timer_when_speech_resumes(self) -> None:
        import itertools

        class _FakeMic:
            def __init__(self, frames: list[np.ndarray]) -> None:
                self._frames = iter(frames)

            def read(self) -> np.ndarray | None:
                return next(self._frames, None)

        class _FakeSmartTurn:
            def __init__(self, results: list[tuple[bool, float, float]]) -> None:
                self.available = True
                self._results = iter(results)
                self.seen_lengths: list[int] = []

            def predict(self, audio: np.ndarray, sample_rate: int = 16000):
                self.seen_lengths.append(int(audio.size))
                return next(self._results, (True, 0.9, 5.0))

        fake_events = types.SimpleNamespace(post=lambda *_a, **_kw: None)
        burst1 = [np.full(320, 0.21, dtype=np.float32) for _ in range(15)]
        pause1 = [np.full(320, 0.0001, dtype=np.float32) for _ in range(38)]
        # 40 frames (0.8s) of resumed speech + 38 frames (0.76s) silence > SMART_TURN_MAX_HOLD_SECS (0.6s).
        burst2 = [np.full(320, 0.31, dtype=np.float32) for _ in range(40)]
        pause2 = [np.full(320, 0.0001, dtype=np.float32) for _ in range(38)]
        tail_silence = [np.full(320, 0.0001, dtype=np.float32) for _ in range(30)]
        frames = burst1 + pause1 + burst2 + pause2 + tail_silence

        fake_st = _FakeSmartTurn(
            [
                (False, 0.20, 10.0),  # end #1 -> starts hold #1
                (False, 0.25, 10.0),  # end #2 -> only called if hold #1 timer was reset
                (True, 0.90, 10.0),   # recheck during hold #2 -> commits
            ]
        )
        clock = itertools.count(0.0, 0.02)
        with (
            mock.patch.object(sw, "SMART_TURN_RECHECK_SECS", 0.35),
            mock.patch.object(sw, "SMART_TURN_MAX_HOLD_SECS", 0.6),
            mock.patch.object(sw.time, "monotonic", side_effect=lambda: next(clock)),
        ):
            audio, vad_end = sw.capture_command(_FakeMic(frames), fake_events, smart_turn=fake_st)

        self.assertIsNotNone(vad_end)
        self.assertIsNotNone(audio)
        assert audio is not None
        self.assertEqual(len(fake_st.seen_lengths), 3)
        self.assertTrue(np.any(np.isclose(audio, 0.21, atol=1e-5)))
        self.assertTrue(np.any(np.isclose(audio, 0.31, atol=1e-5)))


if __name__ == "__main__":
    unittest.main()
