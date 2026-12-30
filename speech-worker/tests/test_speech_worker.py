"""Unit tests for speech_worker pure helpers (ASR preprocessing, SSE, hybrid routing)."""
from __future__ import annotations

import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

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
        self.assertEqual(sw.BARGE_IN_RMS, 0.09)
        self.assertEqual(sw.BARGE_IN_CHUNKS, 12)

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


if __name__ == "__main__":
    unittest.main()
