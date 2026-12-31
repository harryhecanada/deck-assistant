#!/usr/bin/env python3
"""Slim Python speech worker for deck-assistant.

Owns only real-time audio capture, wake word detection (hybrid dualmic +
two-tier sherpa KWS, plus sherpa/dualmic fallbacks), light ASR preprocessing,
SenseVoice local ASR, barge-in, and streaming TTS playback (Matcha local or
Rust-cached edge-tts PCM). All orchestration, fast-paths, LLM streaming, smart
home control, display power, and UI events run through Rust `deck-assistantd`
at `127.0.0.1:8930`.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import http.client
import json
import logging
import math
import os
import queue
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np

try:
    import sherpa_onnx  # type: ignore
except ImportError:  # pragma: no cover - allows stdlib unit tests without sherpa
    sherpa_onnx = None

try:
    from scipy.signal import lfilter as _scipy_lfilter  # type: ignore
except ImportError:
    _scipy_lfilter = None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


# ---------------------------------------------------------------- config
STATE_DIR = Path.home() / ".local/state/huahua"
SPEAK_DIR = Path(os.environ.get("XDG_RUNTIME_DIR", "/run/user/1000")) / "huahua-speaking"

log = logging.getLogger("speech_worker")

API_BASE = os.environ.get("DECK_API_BASE", "http://127.0.0.1:8930").rstrip("/")
DAEMON_WS_URL = os.environ.get(
    "DECK_WS_URL",
    API_BASE.replace("https://", "wss://").replace("http://", "ws://") + "/ws",
)
TTS_PCM_URL = f"{API_BASE}/api/tts/pcm"

PIPEWIRE_SOURCE = os.environ.get("DECK_PIPEWIRE_SOURCE", "deck-farfield-mic")
SAMPLE_RATE = 16000
CHUNK_SAMPLES = 320  # 20 ms
CHUNK_BYTES = CHUNK_SAMPLES * 2
CHUNK_SECS = CHUNK_SAMPLES / SAMPLE_RATE

MODELS_DIR = Path(os.environ.get("DECK_MODELS_DIR", "/usr/share/deck-assistant/models"))
KWS_DIR = MODELS_DIR / "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
KEYWORDS_FILE = MODELS_DIR / "keywords_huahua.txt"
ASR_DIR = MODELS_DIR / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
TTS_DIR = MODELS_DIR / "vits-icefall-zh-aishell3"
MELO_DIR = Path.home() / ".local/share/deck-assistant/models/vits-melo-tts-zh_en"
MATCHA_DIR = Path.home() / ".local/share/deck-assistant/models/matcha-icefall-zh-baker"
MATCHA_VOCODER = Path.home() / ".local/share/deck-assistant/models/vocos-22khz-univ.onnx"

PLAYBACK_SINK = os.environ.get("DECK_PLAYBACK_SINK", "").strip()
TTS_SID = int(os.environ.get("DECK_TTS_SID", "173"))
TTS_ENGINE = os.environ.get("DECK_TTS_ENGINE", "local").strip().lower()
TTS_LOCAL_MODEL = os.environ.get("DECK_TTS_LOCAL_MODEL", "auto").strip().lower()
TTS_EDGE_VOICE = os.environ.get("DECK_TTS_EDGE_VOICE", "zh-CN-XiaoxiaoNeural").strip()
TTS_EDGE_SR = 24000
TTS_EDGE_TIMEOUT = float(os.environ.get("DECK_TTS_EDGE_TIMEOUT", "5.0"))
TTS_QWEN_URL = os.environ.get("DECK_TTS_QWEN_URL", "http://127.0.0.1:8935").rstrip("/")
TTS_QWEN_VOICE = os.environ.get("DECK_TTS_QWEN_VOICE", "xiaoxiao").strip()
TTS_QWEN_LANG = os.environ.get("DECK_TTS_QWEN_LANG", "auto").strip()
TTS_QWEN_DIR = Path(
    os.environ.get(
        "DECK_TTS_QWEN_DIR",
        str(Path.home() / ".local/share/deck-assistant/models/qwen3-tts-0.6b-clone"),
    )
)
TTS_QWEN_SR = 24000
TTS_QWEN_SEED = int(os.environ.get("DECK_TTS_QWEN_SEED", "42"))
TTS_QWEN_TIMEOUT = float(os.environ.get("DECK_TTS_QWEN_TIMEOUT", "15.0"))
TTS_QWEN_GAIN = float(os.environ.get("DECK_TTS_QWEN_GAIN", "1.10"))
TTS_TARGET_PEAK = 0.85
TTS_MAX_GAIN = 4.0

WAKE_COOLDOWN_SECS = 1.2
KWS_SCORE = 2.6
KWS_THRESHOLD = 0.10

WAKE_ENGINE = os.environ.get("DECK_WAKE_ENGINE", "hybrid").strip().lower()
DUALMIC_PYTHON = os.environ.get(
    "DECK_WAKE_PYTHON", str(Path.home() / ".local/share/deck-assistant/wake-venv/bin/python")
)
DUALMIC_BIN = os.environ.get("DECK_WAKE_BIN", str(Path.home() / ".local/bin/deck-wake-dualmic"))
DUALMIC_MODEL = os.environ.get(
    "DECK_WAKE_MODEL", str(Path.home() / ".local/share/deck-assistant/models/wake_dualmic.onnx")
)
DUALMIC_SOURCE = os.environ.get(
    "DECK_WAKE_SOURCE", "alsa_input.pci-0000_04_00.5-platform-acp5x_mach.0.HiFi__Mic__source"
)
DUALMIC_THRESHOLD = os.environ.get("DECK_WAKE_THRESHOLD", "0.06")
DUALMIC_PATIENCE = os.environ.get("DECK_WAKE_PATIENCE", "1")
DUALMIC_COOLDOWN_MS = os.environ.get("DECK_WAKE_COOLDOWN_MS", "400")
DUALMIC_MIN_RMS = os.environ.get("DECK_WAKE_MIN_RMS", "0.002")
DUALMIC_BIAS_PROB = float(os.environ.get("DECK_WAKE_BIAS_PROB", "0.25"))
DUALMIC_AUTO_TRIGGER_PROB = float(os.environ.get("DECK_WAKE_AUTO_TRIGGER_PROB", "0.0"))
KWS_LOOSE_SCORE = float(os.environ.get("DECK_WAKE_KWS_LOOSE_SCORE", "3.2"))
KWS_LOOSE_THRESHOLD = float(os.environ.get("DECK_WAKE_KWS_LOOSE_THRESHOLD", "0.03"))

HYBRID_RING_SECS = 3.0
HYBRID_CHECK_SECS = 1.6
HYBRID_TRAIL_SILENCE_SAMPLES = 6400  # 0.4 s
HYBRID_RECHECK_DELAY_SECS = 0.16
HYBRID_MISS_LOG_MIN_INTERVAL = 2.0
_DUALMIC_PROB_RE = re.compile(r"\bprob=([0-9]+(?:\.[0-9]+)?)")

ACK_TEXT = "在"
ACK_GUARD_SECS = 0.35
SPEECH_RMS_THRESHOLD = 0.0038
BARGE_IN_RMS = float(os.environ.get("DECK_BARGE_IN_RMS", "0.033"))
BARGE_IN_CHUNKS = int(os.environ.get("DECK_BARGE_IN_CHUNKS", "12"))  # 240 ms sustained speech
BARGE_IN_SUSPECT_CHUNKS = int(os.environ.get("DECK_BARGE_IN_SUSPECT_CHUNKS", "3"))  # ~60 ms @ 20 ms chunks
BARGE_IN_CONFIRM_WINDOW_SECS = float(os.environ.get("DECK_BARGE_IN_CONFIRM_WINDOW_SECS", "0.40"))
NO_REPLY_TOKEN = "[NO_REPLY]"
ONSET_TIMEOUT_SECS = 6.5
SILENCE_HANGOVER_SECS = float(os.environ.get("DECK_VAD_HANGOVER_SECS", "0.65"))
MAX_UTTERANCE_SECS = float(os.environ.get("DECK_VAD_MAX_UTTERANCE_SECS", "28.0"))
MIN_SPEECH_SECS = float(os.environ.get("DECK_VAD_MIN_SPEECH_SECS", "0.22"))
PRE_ROLL_CHUNKS = int(os.environ.get("DECK_VAD_PRE_ROLL_CHUNKS", "14"))  # 280 ms @ 20 ms chunks
VAD_START_THRESHOLD = float(os.environ.get("DECK_VAD_START_THRESHOLD", "0.60"))
VAD_KEEP_THRESHOLD = float(os.environ.get("DECK_VAD_KEEP_THRESHOLD", "0.28"))

SMART_TURN_ENABLED = _env_bool("DECK_SMART_TURN_ENABLED", True)
SMART_TURN_MODEL = Path(
    os.environ.get(
        "DECK_SMART_TURN_MODEL",
        str(Path.home() / ".local/share/deck-assistant/models/smart-turn/smart-turn-v3.2-cpu.onnx"),
    )
)
SMART_TURN_THRESHOLD = float(os.environ.get("DECK_SMART_TURN_THRESHOLD", "0.50"))
SMART_TURN_MAX_HOLD_SECS = float(os.environ.get("DECK_SMART_TURN_MAX_HOLD_SECS", "2.5"))
SMART_TURN_THREADS = int(os.environ.get("DECK_SMART_TURN_THREADS", "4"))
SMART_TURN_RECHECK_SECS = float(os.environ.get("DECK_SMART_TURN_RECHECK_SECS", "0.35"))

ASR_PREPROCESS = _env_bool("DECK_ASR_PREPROCESS", True)
ASR_HPF_HZ = float(os.environ.get("DECK_ASR_HPF_HZ", "85.0"))
ASR_TARGET_RMS = float(os.environ.get("DECK_ASR_TARGET_RMS", "0.1259"))  # -18 dBFS
ASR_FLOOR_RMS = 0.004
ASR_MAX_GAIN = 10.0
ASR_PEAK_LIMIT = float(os.environ.get("DECK_ASR_PEAK_LIMIT", "0.8913"))  # -1 dBFS
ASR_PAD_MS = 200.0
ASR_ENGINE = os.environ.get("DECK_ASR_ENGINE", "sensevoice").strip().lower()
ASR_QWEN_URL = os.environ.get("DECK_ASR_QWEN_URL", "http://127.0.0.1:8936").rstrip("/")
ASR_QWEN_LANG = os.environ.get("DECK_ASR_QWEN_LANG", "").strip()
ASR_QWEN_PROMPT = os.environ.get(
    "DECK_ASR_QWEN_PROMPT",
    "花花，开灯，关灯，看看灯，天气，Home Assistant，Steam Deck，Wi-Fi，客厅，卧室，厨房",
).strip()
ASR_QWEN_TIMEOUT = float(os.environ.get("DECK_ASR_QWEN_TIMEOUT", "6.0"))

PUNCT_ONLY = re.compile(r"^[\s\W_]*$", re.UNICODE)
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


# ---------------------------------------------------------------- pure helpers
def _round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def is_no_reply(text: str | None) -> bool:
    """Return True when text has [NO_REPLY] (case-insensitive) plus only whitespace/punctuation."""
    if not text:
        return False
    rest = text.strip()
    if not rest:
        return False
    token_len = len(NO_REPLY_TOKEN)
    token_lower = NO_REPLY_TOKEN.lower()
    found = False
    i = 0
    n = len(rest)
    while i < n:
        if rest[i : i + token_len].lower() == token_lower:
            found = True
            i += token_len
            continue
        if rest[i].isalnum():
            return False
        i += 1
    return found


def strip_no_reply_token(text: str) -> str:
    """Strip leading/trailing whitespace and [NO_REPLY] tokens (case-insensitive)."""
    token_len = len(NO_REPLY_TOKEN)
    token_lower = NO_REPLY_TOKEN.lower()
    s = text.strip()
    while s:
        if s[:token_len].lower() == token_lower:
            s = s[token_len:].lstrip()
            continue
        if len(s) >= token_len and s[-token_len:].lower() == token_lower:
            s = s[:-token_len].rstrip()
            continue
        break
    return s


_SPOKEN_EMOTIONS = (
    "neutral",
    "happy",
    "curious",
    "working",
    "sad",
    "surprised",
    "thinking",
    "excited",
)
_XML_THINK_RE = re.compile(r"<(think|thinking)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_EMOTION_TAG_RE = re.compile(
    r"(?:\[\s*(?:" + "|".join(_SPOKEN_EMOTIONS) + r")\s*\]|【\s*(?:" + "|".join(_SPOKEN_EMOTIONS) + r")\s*】)",
    re.IGNORECASE,
)


def strip_spoken_tags(text: str) -> str:
    """Defense-in-depth TTS filter: strip emotion tags and <think>/<thinking> XML blocks."""
    if not text:
        return ""
    cleaned = _XML_THINK_RE.sub("", text)
    cleaned = _EMOTION_TAG_RE.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def vad_params_from_sensitivity(pct: float) -> dict[str, float | int]:
    """Map sensitivity percentage (0..100) to concrete VAD/wake parameters matching Rust."""
    num = _finite_number(pct)
    if num is None:
        raise ValueError(f"invalid sensitivity_pct: {pct!r}")
    clamped = _round_half_up(max(0.0, min(100.0, num)))
    s = clamped / 100.0
    return {
        "sensitivity_pct": clamped,
        "start_threshold": 0.85 - 0.50 * s,
        "keep_threshold": 0.45 - 0.30 * s,
        "speech_rms_threshold": 0.008 - 0.007 * s,
        "vad_energy_db": -26.0 - 22.0 * s,
        "wake_threshold": 0.20 - 0.18 * s,
        "min_speech_ms": _round_half_up(300.0 - 160.0 * s),
        "hangover_ms": _round_half_up(450.0 + 450.0 * s),
    }


def _initial_vad_config() -> dict[str, float | int]:
    raw_pct = os.environ.get("DECK_VAD_SENSITIVITY_PCT", "").strip()
    if raw_pct:
        try:
            return vad_params_from_sensitivity(float(raw_pct))
        except ValueError:
            log.warning("[vad] ignoring invalid DECK_VAD_SENSITIVITY_PCT=%r", raw_pct)
    base = vad_params_from_sensitivity(60)
    base.update(
        {
            "start_threshold": VAD_START_THRESHOLD,
            "keep_threshold": VAD_KEEP_THRESHOLD,
            "speech_rms_threshold": SPEECH_RMS_THRESHOLD,
            "min_speech_ms": _round_half_up(MIN_SPEECH_SECS * 1000.0),
            "hangover_ms": _round_half_up(SILENCE_HANGOVER_SECS * 1000.0),
        }
    )
    return base


_VAD_CONFIG_LOCK = threading.Lock()
_AUDIO_SETTINGS_LOCK = threading.Lock()
_LIVE_VAD_CONFIG: dict[str, float | int] = _initial_vad_config()

_DEFAULT_ASR_HOTWORDS = [
    "花花",
    "开灯",
    "关灯",
    "看看灯",
    "天气",
    "Home Assistant",
    "Steam Deck",
    "Wi-Fi",
    "客厅",
    "卧室",
    "厨房",
]


def _clamp_asr_hotwords(raw: Any) -> list[str] | None:
    if not isinstance(raw, list):
        return None
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            return None
        trimmed = item.strip()
        if not trimmed or trimmed in seen:
            continue
        seen.add(trimmed)
        out.append(trimmed)
    return out


def wake_params_from_sensitivity(pct: float) -> dict[str, float | int]:
    num = _finite_number(pct)
    if num is None:
        raise ValueError(f"invalid wake_sensitivity_pct: {pct!r}")
    clamped = _round_half_up(max(0.0, min(100.0, num)))
    s = clamped / 100.0
    return {
        "sensitivity_pct": clamped,
        "wake_threshold": 0.16 - 0.14 * s,
        "bias_prob": 0.40 - 0.34 * s,
        "min_rms": 0.005 - 0.0042 * s,
        "loose_threshold": 0.05 - 0.035 * s,
        "loose_score": 2.6 + 1.4 * s,
    }


def barge_in_params_from_sensitivity(pct: float, enabled: bool = True) -> dict[str, float | int | bool]:
    num = _finite_number(pct)
    if num is None:
        raise ValueError(f"invalid barge_in_sensitivity_pct: {pct!r}")
    clamped = _round_half_up(max(0.0, min(100.0, num)))
    s = clamped / 100.0
    return {
        "enabled": bool(enabled),
        "sensitivity_pct": clamped,
        "barge_in_rms": 0.060 - 0.054 * s,
        "barge_in_chunks": _round_half_up(20.0 - 14.0 * s),
    }


def _copy_audio_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    settings = dict(cfg["settings"])
    settings["asr_hotwords"] = list(settings["asr_hotwords"])
    params = dict(cfg["params"])
    params["vad"] = dict(params["vad"])
    params["wake"] = dict(params["wake"])
    params["barge_in"] = dict(params["barge_in"])
    return {"settings": settings, "params": params}


def _initial_audio_settings() -> dict[str, Any]:
    vad = dict(_LIVE_VAD_CONFIG)
    raw_hotwords = [p.strip() for p in re.split(r"[，,]", ASR_QWEN_PROMPT) if p.strip()]
    hotwords = _clamp_asr_hotwords(raw_hotwords)
    if hotwords is None:
        hotwords = list(_DEFAULT_ASR_HOTWORDS)
    gain_num = _finite_number(TTS_QWEN_GAIN)
    tts_gain = max(0.2, min(2.0, gain_num)) if gain_num is not None else 1.10
    wake_thr = _finite_number(float(DUALMIC_THRESHOLD)) if DUALMIC_THRESHOLD else None
    wake_min_rms = _finite_number(float(DUALMIC_MIN_RMS)) if DUALMIC_MIN_RMS else None
    settings: dict[str, Any] = {
        "vad_sensitivity_pct": int(vad["sensitivity_pct"]),
        "wake_sensitivity_pct": 60,
        "hangover_ms_override": None,
        "barge_in_enabled": True,
        "barge_in_sensitivity_pct": 50,
        "follow_up_window_secs": 0,
        "asr_hotwords": hotwords,
        "tts_gain": tts_gain,
        "night_volume_cap_enabled": False,
        "night_tts_gain": 0.55,
        "night_start_hour": 22,
        "night_end_hour": 7,
    }
    params: dict[str, Any] = {
        "vad": vad,
        "wake": {
            "sensitivity_pct": 60,
            "wake_threshold": wake_thr if (wake_thr is not None and wake_thr > 0.0) else 0.06,
            "bias_prob": float(DUALMIC_BIAS_PROB),
            "min_rms": wake_min_rms if (wake_min_rms is not None and wake_min_rms >= 0.0) else 0.002,
            "loose_threshold": float(KWS_LOOSE_THRESHOLD),
            "loose_score": float(KWS_LOOSE_SCORE),
        },
        "barge_in": {
            "enabled": True,
            "sensitivity_pct": 50,
            "barge_in_rms": float(BARGE_IN_RMS),
            "barge_in_chunks": max(1, int(BARGE_IN_CHUNKS)),
        },
        "follow_up_window_secs": 0,
        "asr_prompt": ASR_QWEN_PROMPT if ASR_QWEN_PROMPT else "，".join(hotwords),
        "tts_gain": tts_gain,
        "night_volume_cap_enabled": False,
        "night_tts_gain": 0.55,
        "night_start_hour": 22,
        "night_end_hour": 7,
    }
    return {"settings": settings, "params": params}


_LIVE_AUDIO_SETTINGS: dict[str, Any] = _initial_audio_settings()

_AUDIO_SETTINGS_KEYS = frozenset(
    {
        "vad_sensitivity_pct",
        "wake_sensitivity_pct",
        "hangover_ms_override",
        "barge_in_enabled",
        "barge_in_sensitivity_pct",
        "follow_up_window_secs",
        "asr_hotwords",
        "tts_gain",
        "night_volume_cap_enabled",
        "night_tts_gain",
        "night_start_hour",
        "night_end_hour",
    }
)


def get_live_vad_config() -> dict[str, float | int]:
    """Return a thread-safe snapshot of the active VAD parameter dictionary."""
    with _VAD_CONFIG_LOCK:
        return dict(_LIVE_VAD_CONFIG)


def get_live_audio_settings() -> dict[str, Any]:
    """Return a thread-safe deep copy of the active audio settings and resolved params."""
    with _AUDIO_SETTINGS_LOCK:
        return _copy_audio_settings(_LIVE_AUDIO_SETTINGS)


def _normalize_vad_dict(params_obj: dict[str, Any], pct_num: float) -> dict[str, float | int]:
    fallback = vad_params_from_sensitivity(pct_num)
    next_cfg: dict[str, float | int] = {"sensitivity_pct": fallback["sensitivity_pct"]}

    for key in (
        "start_threshold",
        "keep_threshold",
        "speech_rms_threshold",
        "vad_energy_db",
        "wake_threshold",
    ):
        val = _finite_number(params_obj.get(key))
        next_cfg[key] = val if val is not None else fallback[key]

    if float(next_cfg["speech_rms_threshold"]) <= 0.0:
        next_cfg["speech_rms_threshold"] = fallback["speech_rms_threshold"]
    if float(next_cfg["start_threshold"]) <= float(next_cfg["keep_threshold"]):
        next_cfg["start_threshold"] = fallback["start_threshold"]
        next_cfg["keep_threshold"] = fallback["keep_threshold"]

    for key in ("min_speech_ms", "hangover_ms"):
        val = _finite_number(params_obj.get(key))
        next_cfg[key] = _round_half_up(val) if (val is not None and val > 0.0) else fallback[key]
    return next_cfg


def _apply_vad_config_checked(payload: Any) -> tuple[dict[str, float | int], bool]:
    if not isinstance(payload, dict):
        return get_live_vad_config(), False
    params_obj = payload.get("params") if isinstance(payload.get("params"), dict) else payload
    pct_num = _finite_number(payload.get("sensitivity_pct"))
    if pct_num is None and params_obj is not payload:
        pct_num = _finite_number(params_obj.get("sensitivity_pct"))
    if pct_num is None:
        return get_live_vad_config(), False

    next_cfg = _normalize_vad_dict(params_obj, pct_num)
    with _AUDIO_SETTINGS_LOCK:
        with _VAD_CONFIG_LOCK:
            _LIVE_VAD_CONFIG.clear()
            _LIVE_VAD_CONFIG.update(next_cfg)
            snapshot = dict(_LIVE_VAD_CONFIG)
        _LIVE_AUDIO_SETTINGS["settings"]["vad_sensitivity_pct"] = int(snapshot["sensitivity_pct"])
        _LIVE_AUDIO_SETTINGS["params"]["vad"] = dict(snapshot)
        return snapshot, True


def apply_vad_config(payload: dict[str, Any]) -> dict[str, float | int]:
    """Validate and apply a vad_config payload to the live config, ignoring malformed inputs."""
    cfg, _ = _apply_vad_config_checked(payload)
    return cfg


def _apply_audio_settings_checked(payload: Any) -> tuple[dict[str, Any], bool]:
    if not isinstance(payload, dict):
        return get_live_audio_settings(), False

    raw_settings = payload.get("settings")
    raw_params = payload.get("params")
    if "settings" in payload and not isinstance(raw_settings, dict):
        return get_live_audio_settings(), False
    if "params" in payload and not isinstance(raw_params, dict):
        return get_live_audio_settings(), False

    settings_obj: dict[str, Any] = raw_settings if isinstance(raw_settings, dict) else {}
    params_obj: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
    if not settings_obj and not params_obj:
        if not any(k in payload for k in _AUDIO_SETTINGS_KEYS):
            return get_live_audio_settings(), False
        settings_obj = payload

    with _AUDIO_SETTINGS_LOCK:
        cur_settings = dict(_LIVE_AUDIO_SETTINGS["settings"])
        cur_settings["asr_hotwords"] = list(cur_settings["asr_hotwords"])
        cur_params = _LIVE_AUDIO_SETTINGS["params"]
        updated_any = False
        vad_setting_updated = False
        wake_setting_updated = False
        barge_in_sens_updated = False
        barge_in_enabled_updated = False
        hangover_setting_updated = False

        for pct_key in ("vad_sensitivity_pct", "wake_sensitivity_pct", "barge_in_sensitivity_pct"):
            if pct_key in settings_obj:
                num = _finite_number(settings_obj[pct_key])
                if num is not None:
                    cur_settings[pct_key] = _round_half_up(max(0.0, min(100.0, num)))
                    updated_any = True
                    if pct_key == "vad_sensitivity_pct":
                        vad_setting_updated = True
                    elif pct_key == "wake_sensitivity_pct":
                        wake_setting_updated = True
                    elif pct_key == "barge_in_sensitivity_pct":
                        barge_in_sens_updated = True

        if "hangover_ms_override" in settings_obj:
            raw_ov = settings_obj["hangover_ms_override"]
            if raw_ov is None:
                cur_settings["hangover_ms_override"] = None
                hangover_setting_updated = True
                updated_any = True
            else:
                num = _finite_number(raw_ov)
                if num is not None:
                    cur_settings["hangover_ms_override"] = _round_half_up(max(300.0, min(1500.0, num)))
                    hangover_setting_updated = True
                    updated_any = True

        for bool_key in ("barge_in_enabled", "night_volume_cap_enabled"):
            if bool_key in settings_obj and isinstance(settings_obj[bool_key], bool):
                cur_settings[bool_key] = settings_obj[bool_key]
                updated_any = True
                if bool_key == "barge_in_enabled":
                    barge_in_enabled_updated = True

        if "follow_up_window_secs" in settings_obj:
            num = _finite_number(settings_obj["follow_up_window_secs"])
            if num is not None:
                cur_settings["follow_up_window_secs"] = _round_half_up(max(0.0, min(15.0, num)))
                updated_any = True

        hotwords_updated = False
        if "asr_hotwords" in settings_obj:
            cleaned = _clamp_asr_hotwords(settings_obj["asr_hotwords"])
            if cleaned is not None:
                cur_settings["asr_hotwords"] = cleaned
                hotwords_updated = True
                updated_any = True

        if "tts_gain" in settings_obj:
            num = _finite_number(settings_obj["tts_gain"])
            if num is not None:
                cur_settings["tts_gain"] = max(0.2, min(2.0, num))
                updated_any = True

        if "night_tts_gain" in settings_obj:
            num = _finite_number(settings_obj["night_tts_gain"])
            if num is not None:
                cur_settings["night_tts_gain"] = max(0.1, min(1.5, num))
                updated_any = True

        for hour_key in ("night_start_hour", "night_end_hour"):
            if hour_key in settings_obj:
                num = _finite_number(settings_obj[hour_key])
                if num is not None:
                    cur_settings[hour_key] = _round_half_up(max(0.0, min(23.0, num)))
                    updated_any = True

        raw_vad = params_obj.get("vad") if isinstance(params_obj.get("vad"), dict) else None
        raw_wake = params_obj.get("wake") if isinstance(params_obj.get("wake"), dict) else None
        raw_barge = params_obj.get("barge_in") if isinstance(params_obj.get("barge_in"), dict) else None
        raw_asr_prompt = params_obj.get("asr_prompt") if isinstance(params_obj.get("asr_prompt"), str) else None

        vad_next = (
            vad_params_from_sensitivity(float(cur_settings["vad_sensitivity_pct"]))
            if vad_setting_updated
            else dict(cur_params["vad"])
        )
        raw_vad_has_hangover = False
        if raw_vad is not None:
            vad_base = dict(vad_next)
            start_keep_applied = False
            other_vad_applied = False
            for key in (
                "start_threshold",
                "keep_threshold",
                "speech_rms_threshold",
                "vad_energy_db",
                "wake_threshold",
            ):
                val = _finite_number(raw_vad.get(key))
                if val is None or (key == "speech_rms_threshold" and val <= 0.0):
                    continue
                vad_next[key] = val
                if key in ("start_threshold", "keep_threshold"):
                    start_keep_applied = True
                else:
                    other_vad_applied = True
            if float(vad_next["start_threshold"]) <= float(vad_next["keep_threshold"]):
                vad_next["start_threshold"] = vad_base["start_threshold"]
                vad_next["keep_threshold"] = vad_base["keep_threshold"]
                start_keep_applied = False
            for key in ("min_speech_ms", "hangover_ms"):
                val = _finite_number(raw_vad.get(key))
                if val is not None and val > 0.0:
                    vad_next[key] = _round_half_up(val)
                    other_vad_applied = True
                    if key == "hangover_ms":
                        raw_vad_has_hangover = True
            if start_keep_applied or other_vad_applied:
                updated_any = True

        if cur_settings["hangover_ms_override"] is not None:
            vad_next["hangover_ms"] = int(cur_settings["hangover_ms_override"])
        elif hangover_setting_updated and not raw_vad_has_hangover:
            vad_next["hangover_ms"] = int(
                vad_params_from_sensitivity(float(cur_settings["vad_sensitivity_pct"]))["hangover_ms"]
            )

        wake_next = (
            wake_params_from_sensitivity(float(cur_settings["wake_sensitivity_pct"]))
            if wake_setting_updated
            else dict(cur_params["wake"])
        )
        if raw_wake is not None:
            for key, min_val in (
                ("wake_threshold", 1e-6),
                ("bias_prob", 0.0),
                ("min_rms", 0.0),
                ("loose_threshold", 1e-6),
                ("loose_score", 1e-6),
            ):
                val = _finite_number(raw_wake.get(key))
                if val is not None and val >= min_val:
                    wake_next[key] = val
                    updated_any = True

        barge_next = (
            barge_in_params_from_sensitivity(
                float(cur_settings["barge_in_sensitivity_pct"]),
                enabled=bool(cur_settings["barge_in_enabled"]),
            )
            if barge_in_sens_updated
            else dict(cur_params["barge_in"])
        )
        if barge_in_enabled_updated:
            barge_next["enabled"] = bool(cur_settings["barge_in_enabled"])
        if raw_barge is not None:
            if isinstance(raw_barge.get("enabled"), bool):
                barge_next["enabled"] = raw_barge["enabled"]
                cur_settings["barge_in_enabled"] = raw_barge["enabled"]
                updated_any = True
            rms_val = _finite_number(raw_barge.get("barge_in_rms"))
            if rms_val is not None and rms_val > 0.0:
                barge_next["barge_in_rms"] = rms_val
                updated_any = True
            chunks_val = _finite_number(raw_barge.get("barge_in_chunks"))
            if chunks_val is not None and chunks_val >= 1.0:
                barge_next["barge_in_chunks"] = _round_half_up(chunks_val)
                updated_any = True

        if hotwords_updated:
            asr_prompt = "，".join(cur_settings["asr_hotwords"])
        elif raw_asr_prompt is not None:
            asr_prompt = raw_asr_prompt.strip()
            updated_any = True
        else:
            asr_prompt = str(cur_params["asr_prompt"])

        if not updated_any:
            return _copy_audio_settings(_LIVE_AUDIO_SETTINGS), False

        next_bundle = {
            "settings": cur_settings,
            "params": {
                "vad": vad_next,
                "wake": wake_next,
                "barge_in": barge_next,
                "follow_up_window_secs": int(cur_settings["follow_up_window_secs"]),
                "asr_prompt": asr_prompt,
                "tts_gain": float(cur_settings["tts_gain"]),
                "night_volume_cap_enabled": bool(cur_settings["night_volume_cap_enabled"]),
                "night_tts_gain": float(cur_settings["night_tts_gain"]),
                "night_start_hour": int(cur_settings["night_start_hour"]),
                "night_end_hour": int(cur_settings["night_end_hour"]),
            },
        }
        _LIVE_AUDIO_SETTINGS.clear()
        _LIVE_AUDIO_SETTINGS.update(next_bundle)
        with _VAD_CONFIG_LOCK:
            _LIVE_VAD_CONFIG.clear()
            _LIVE_VAD_CONFIG.update(vad_next)
        return _copy_audio_settings(_LIVE_AUDIO_SETTINGS), True


def apply_audio_settings(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and apply an audio_settings payload, updating both VAD and audio state."""
    cfg, _ = _apply_audio_settings_checked(payload)
    return cfg


def effective_qwen_tts_gain(hour: int | None = None) -> float:
    """Return active Qwen TTS gain honoring night volume cap at the given local hour."""
    p = get_live_audio_settings()["params"]
    base_gain = float(p["tts_gain"])
    if not p["night_volume_cap_enabled"]:
        return base_gain
    start = int(p["night_start_hour"]) % 24
    end = int(p["night_end_hour"]) % 24
    if start == end:
        return base_gain
    h = int(time.localtime().tm_hour if hour is None else hour) % 24
    in_night = (start <= h < end) if start < end else (h >= start or h < end)
    if in_night:
        return min(base_gain, float(p["night_tts_gain"]))
    return base_gain


def select_hybrid_tier(
    prob: float,
    bias_prob: float = DUALMIC_BIAS_PROB,
    auto_trigger_prob: float = DUALMIC_AUTO_TRIGGER_PROB,
    has_loose: bool = True,
) -> str:
    """Route a dualmic wake candidate into 'auto', 'loose', or 'strict' tier."""
    if auto_trigger_prob > 0.0 and prob >= auto_trigger_prob:
        return "auto"
    if has_loose and bias_prob > 0.0 and prob >= bias_prob:
        return "loose"
    return "strict"


def parse_dualmic_prob(evt: str) -> float:
    m = _DUALMIC_PROB_RE.search(evt)
    return float(m.group(1)) if m else 0.0


def iter_sse_events(lines: Iterable[bytes | str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Parse SSE lines into (event_name, json_payload) pairs."""
    event_name = "message"
    data_lines: list[str] = []
    for raw in lines:
        line = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else raw
        line = line.rstrip("\r\n")
        if not line:
            if data_lines:
                raw_data = "\n".join(data_lines)
                data_lines.clear()
                ev = event_name
                event_name = "message"
                try:
                    payload = json.loads(raw_data)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    yield ev, payload
                else:
                    yield ev, {"data": payload}
            else:
                event_name = "message"
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip() or "message"
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if data_lines:
        raw_data = "\n".join(data_lines)
        try:
            payload = json.loads(raw_data)
            yield event_name, payload if isinstance(payload, dict) else {"data": payload}
        except json.JSONDecodeError:
            pass


def _highpass_1pole(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Apply causal 1-pole HPF y[n] = a * (y[n-1] + x[n] - x[n-1])."""
    n = int(x.size)
    if n == 0 or cutoff_hz <= 0.0:
        return x
    alpha = math.exp(-2.0 * math.pi * cutoff_hz / float(sr))
    if n == 1:
        return (x * np.float32(alpha)).astype(np.float32)
    if _scipy_lfilter is not None:
        return _scipy_lfilter([alpha, -alpha], [1.0, -alpha], x).astype(np.float32)
    # Zero-padded rfft implements the exact causal IIR transfer function in numpy.
    tail = min(max(512, int(round(sr * 0.05))), 2048)
    n_fft = 1 << (n + tail - 1).bit_length()
    w = 2.0 * np.pi * np.fft.rfftfreq(n_fft)
    z_inv = np.exp(-1j * w)
    h = alpha * (1.0 - z_inv) / (1.0 - alpha * z_inv)
    y = np.fft.irfft(np.fft.rfft(x.astype(np.float64), n=n_fft) * h, n=n_fft)[:n]
    return y.astype(np.float32)


def butterworth_highpass_2nd(
    x: np.ndarray,
    sr: int = SAMPLE_RATE,
    cutoff_hz: float = 85.0,
) -> np.ndarray:
    """Apply causal 2nd-order Butterworth high-pass filter via bilinear transform."""
    arr = np.asarray(x, dtype=np.float32)
    n = int(arr.size)
    if n == 0 or cutoff_hz <= 0.0 or sr <= 0 or cutoff_hz >= 0.5 * sr:
        return arr
    k = math.tan(math.pi * float(cutoff_hz) / float(sr))
    k2 = k * k
    sqrt2_k = math.sqrt(2.0) * k
    norm = 1.0 / (1.0 + sqrt2_k + k2)
    b0 = norm
    b1 = -2.0 * norm
    b2 = norm
    a1 = 2.0 * (k2 - 1.0) * norm
    a2 = (1.0 - sqrt2_k + k2) * norm
    if _scipy_lfilter is not None:
        return _scipy_lfilter([b0, b1, b2], [1.0, a1, a2], arr).astype(np.float32)
    flat = arr.reshape(-1).astype(np.float64)
    tail = min(max(1024, int(round(4.0 * sr / max(cutoff_hz, 1.0)))), 16384)
    n_fft = 1 << (flat.size + tail - 1).bit_length()
    w = 2.0 * np.pi * np.fft.rfftfreq(n_fft)
    z_inv = np.exp(-1j * w)
    z_inv2 = z_inv * z_inv
    h = (b0 + b1 * z_inv + b2 * z_inv2) / (1.0 + a1 * z_inv + a2 * z_inv2)
    y = np.fft.irfft(np.fft.rfft(flat, n=n_fft) * h, n=n_fft)[: flat.size]
    return y.reshape(arr.shape).astype(np.float32)


def soft_limit(
    x: np.ndarray,
    limit: float = 0.8913,
    knee_ratio: float = 0.75,
) -> np.ndarray:
    """Leave |x| <= knee untouched and tanh-compress peaks smoothly toward limit."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr
    if limit <= 0.0:
        return np.zeros_like(arr, dtype=np.float32)
    ratio = max(0.0, min(1.0, float(knee_ratio)))
    knee = float(limit) * ratio
    headroom = float(limit) - knee
    if headroom <= 1e-12:
        return np.clip(arr, -float(limit), float(limit)).astype(np.float32)
    x64 = arr.astype(np.float64)
    abs_x = np.abs(x64)
    mask = abs_x > knee
    if not np.any(mask):
        return arr
    out = x64.copy()
    excess = (abs_x[mask] - knee) / headroom
    out[mask] = np.sign(x64[mask]) * (knee + headroom * np.tanh(excess))
    return out.astype(np.float32)


def normalize_utterance_rms(
    x: np.ndarray,
    target_dbfs: float = -18.0,
    peak_dbfs: float = -1.0,
    floor_dbfs: float = -50.0,
    max_gain_db: float = 24.0,
) -> np.ndarray:
    """Remove DC, silence-safe scale toward target_dbfs, and soft-limit to peak_dbfs."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        return arr
    dc = float(np.mean(arr, dtype=np.float64))
    y = arr.astype(np.float64) - dc
    rms = float(np.sqrt(np.mean(y * y, dtype=np.float64)))
    floor_rms = 10.0 ** (float(floor_dbfs) / 20.0)
    if rms >= floor_rms:
        target_rms = 10.0 ** (float(target_dbfs) / 20.0)
        max_gain = 10.0 ** (float(max_gain_db) / 20.0)
        gain = min(target_rms / rms, max_gain)
        y = y * gain
    peak_limit = 10.0 ** (float(peak_dbfs) / 20.0)
    return soft_limit(y.astype(np.float32), limit=peak_limit)


def preprocess_for_asr(
    audio_16k: np.ndarray,
    sr: int = SAMPLE_RATE,
    *,
    hp_hz: float = ASR_HPF_HZ,
    target_rms: float = ASR_TARGET_RMS,
    floor_rms: float = ASR_FLOOR_RMS,
    max_gain: float = ASR_MAX_GAIN,
    peak_limit: float = ASR_PEAK_LIMIT,
    pad_ms: float = ASR_PAD_MS,
) -> np.ndarray:
    """DC removal, 2nd-order Butterworth HPF, silence-safe RMS norm, soft limiter, and padding."""
    x = np.ascontiguousarray(np.asarray(audio_16k, dtype=np.float32).reshape(-1))
    if x.size == 0:
        return x
    dc = np.float32(np.mean(x, dtype=np.float64))
    x = x - dc
    x = butterworth_highpass_2nd(x, sr, hp_hz)
    rms = float(np.sqrt(np.mean(x * x, dtype=np.float64)))
    if rms >= floor_rms:
        gain = min(target_rms / rms, max_gain)
        x = (x * np.float32(gain)).astype(np.float32)
    x = soft_limit(x, limit=peak_limit)
    pad = int(round(pad_ms * 0.001 * sr))
    if pad > 0:
        x = np.pad(x, (pad, pad), mode="constant", constant_values=0.0)
    return np.ascontiguousarray(x, dtype=np.float32)


class PathBRingBuffer:
    """Rolling buffer of undenoised raw post-AEC float32 16 kHz audio indexed by sample offset."""

    def __init__(self, capacity_samples: int = 48000) -> None:
        cap = max(1, int(capacity_samples))
        self._buf = np.zeros(cap, dtype=np.float32)
        self._capacity = cap
        self._write_pos = 0
        self._total_samples = 0

    @property
    def total_samples(self) -> int:
        return self._total_samples

    def push(self, chunk: np.ndarray) -> tuple[int, int]:
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = int(arr.size)
        start = self._total_samples
        if n == 0:
            return start, start
        if n >= self._capacity:
            self._buf[:] = arr[-self._capacity :]
            self._write_pos = 0
        else:
            end_pos = self._write_pos + n
            if end_pos <= self._capacity:
                self._buf[self._write_pos : end_pos] = arr
            else:
                first = self._capacity - self._write_pos
                self._buf[self._write_pos :] = arr[:first]
                self._buf[: end_pos - self._capacity] = arr[first:]
            self._write_pos = end_pos % self._capacity
        self._total_samples += n
        return start, self._total_samples

    def slice_range(self, start_sample: int, end_sample: int) -> np.ndarray:
        earliest = max(0, self._total_samples - self._capacity)
        s = max(int(start_sample), earliest)
        e = min(int(end_sample), self._total_samples)
        if e <= s:
            return np.zeros(0, dtype=np.float32)
        count = e - s
        offset_from_end = self._total_samples - s
        buf_start = (self._write_pos - offset_from_end) % self._capacity
        buf_end = buf_start + count
        if buf_end <= self._capacity:
            return self._buf[buf_start:buf_end].copy()
        first = self._capacity - buf_start
        return np.concatenate([self._buf[buf_start:], self._buf[: count - first]])


class VadHysteresisStateMachine:
    """Dual-threshold hysteresis VAD state machine returning Path B sample ranges."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_samples: int = 320,
        start_threshold: float = 0.60,
        keep_threshold: float = 0.28,
        min_speech_ms: float = 220.0,
        hangover_ms: float = 650.0,
        max_utterance_s: float = 28.0,
        pre_roll_ms: float = 280.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.frame_samples = int(frame_samples)
        self.start_threshold = float(start_threshold)
        self.keep_threshold = float(keep_threshold)
        self.min_speech_samples = int(round(min_speech_ms * 0.001 * self.sample_rate))
        self.hangover_samples = int(round(hangover_ms * 0.001 * self.sample_rate))
        self.max_utterance_samples = int(round(max_utterance_s * self.sample_rate))
        self.pre_roll_samples = int(round(pre_roll_ms * 0.001 * self.sample_rate))
        self.state = "idle"
        self.speech_start = 0
        self.last_voice_end = 0
        self.voiced_samples = 0

    def reset(self) -> None:
        self.state = "idle"
        self.speech_start = 0
        self.last_voice_end = 0
        self.voiced_samples = 0

    def reopen_for_hold(self, speech_start: int | None = None) -> None:
        """Reopen an ended utterance from its start.

        Leaves ``last_voice_end = 0`` (from ``reset()``) so throttled Smart Turn
        rechecks can fire on subsequent silence frames faster than ``hangover_ms``.
        """
        self.state = "active"
        if speech_start is not None:
            self.speech_start = max(0, int(speech_start))
        self.voiced_samples = max(self.voiced_samples, self.min_speech_samples)

    def step(
        self,
        prob: float,
        frame_start: int,
        frame_end: int,
    ) -> tuple[str, tuple[int, int] | None]:
        if self.state == "idle":
            if prob >= self.start_threshold:
                self.state = "active"
                self.speech_start = max(0, frame_start - self.pre_roll_samples)
                self.last_voice_end = frame_end
                self.voiced_samples = max(0, frame_end - frame_start)
                return "start", None
            return "idle", None

        if prob >= self.keep_threshold:
            self.last_voice_end = frame_end
            self.voiced_samples += max(0, frame_end - frame_start)

        if (frame_end - self.last_voice_end) >= self.hangover_samples:
            span = (self.speech_start, frame_end)
            is_blip = self.voiced_samples < self.min_speech_samples
            self.reset()
            if is_blip:
                return "blip", None
            return "end", span

        if (frame_end - self.speech_start) >= self.max_utterance_samples:
            span = (self.speech_start, frame_end)
            self.reset()
            return "end", span

        return "continue", None


_WHISPER_N_FFT = 400
_WHISPER_HOP_LENGTH = 160
_WHISPER_N_MELS = 80
_WHISPER_CHUNK_SECS = 8
_WHISPER_HANN_WINDOW: np.ndarray | None = None
_WHISPER_MEL_FILTERBANKS: dict[int, np.ndarray] = {}


def _slaney_hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    arr = np.asarray(hz, dtype=np.float64)
    out = np.where(arr >= min_log_hz, min_log_mel + np.log(np.maximum(arr, min_log_hz) / min_log_hz) / logstep, arr / f_sp)
    return float(out) if np.ndim(hz) == 0 else out


def _slaney_mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    arr = np.asarray(mel, dtype=np.float64)
    out = np.where(arr >= min_log_mel, min_log_hz * np.exp(logstep * (arr - min_log_mel)), f_sp * arr)
    return float(out) if np.ndim(mel) == 0 else out


def _get_whisper_window() -> np.ndarray:
    global _WHISPER_HANN_WINDOW
    if _WHISPER_HANN_WINDOW is None:
        _WHISPER_HANN_WINDOW = np.hanning(_WHISPER_N_FFT + 1)[:-1].astype(np.float32)
    return _WHISPER_HANN_WINDOW


def _get_whisper_mel_filterbank(sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    sr = int(sample_rate)
    cached = _WHISPER_MEL_FILTERBANKS.get(sr)
    if cached is not None:
        return cached
    fmin = 0.0
    fmax = 8000.0 if sr == 16000 else sr / 2.0
    mel_pts = np.linspace(
        float(_slaney_hz_to_mel(fmin)),
        float(_slaney_hz_to_mel(fmax)),
        _WHISPER_N_MELS + 2,
        dtype=np.float64,
    )
    hz_pts = np.asarray(_slaney_mel_to_hz(mel_pts), dtype=np.float64)
    fft_freqs = np.fft.rfftfreq(_WHISPER_N_FFT, d=1.0 / sr)
    f_diff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / f_diff[:-1, None]
    upper = ramps[2:] / f_diff[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (hz_pts[2:] - hz_pts[:-2])
    weights *= enorm[:, None]
    fb = weights.astype(np.float32)
    _WHISPER_MEL_FILTERBANKS[sr] = fb
    return fb


def whisper_log_mel_features(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Compute right-aligned 8-second Whisper 80-bin log-mel features with shape (1, 80, 800)."""
    sr = int(sample_rate)
    target_len = _WHISPER_CHUNK_SECS * sr
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size > target_len:
        arr = arr[-target_len:]
    elif arr.size < target_len:
        arr = np.pad(arr, (target_len - arr.size, 0), mode="constant")
    mean = arr.mean()
    var = arr.var()
    arr = ((arr - mean) / np.sqrt(var + np.float32(1e-7))).astype(np.float32, copy=False)
    pad = _WHISPER_N_FFT // 2
    padded = np.pad(arr, (pad, pad), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, _WHISPER_N_FFT)[::_WHISPER_HOP_LENGTH][:-1]
    window = _get_whisper_window()
    spec = np.fft.rfft(frames * window, n=_WHISPER_N_FFT, axis=-1)
    magnitudes = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32, copy=False)
    mel_spec = _get_whisper_mel_filterbank(sr) @ magnitudes.T
    log_spec = np.log10(np.maximum(mel_spec, np.float32(1e-10)))
    log_spec = np.maximum(log_spec, log_spec.max() - np.float32(8.0))
    log_spec = (log_spec + np.float32(4.0)) / np.float32(4.0)
    return log_spec.astype(np.float32, copy=False)[None, :, :]


class SmartTurnAnalyzer:
    """Optional ONNX endpointing detector predicting whether a user turn is complete."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        threshold: float = SMART_TURN_THRESHOLD,
        num_threads: int = SMART_TURN_THREADS,
        enabled: bool = True,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.threshold = float(threshold)
        self.num_threads = max(1, int(num_threads))
        self.enabled = bool(enabled)
        self.available = False
        self._session: Any = None
        self._input_name = "input_features"

        if not self.enabled or self.model_path is None or not self.model_path.is_file():
            return
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError:
            log.info("[smart-turn] onnxruntime not installed; semantic turn detection disabled")
            return
        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.num_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inputs = session.get_inputs()
            if inputs:
                self._input_name = inputs[0].name
            self._session = session
            self.available = True
        except Exception as exc:
            log.warning("[smart-turn] failed to load model %s: %s", self.model_path, exc)

    def predict(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
    ) -> tuple[bool, float, float] | None:
        """Return (is_complete, prob, elapsed_ms) or None if unavailable, empty, or failed."""
        if not self.available or self._session is None:
            return None
        t0 = time.monotonic()
        try:
            arr = np.asarray(audio, dtype=np.float32).reshape(-1)
            if arr.size == 0:
                return None
            features = whisper_log_mel_features(arr, sample_rate=sample_rate)
            outputs = self._session.run(None, {self._input_name: features})
        except Exception as exc:
            log.warning("[smart-turn] inference failed: %s", exc)
            return None
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if not outputs:
            return None
        flat = np.asarray(outputs[0]).reshape(-1)
        if flat.size == 0:
            return None
        # smart-turn-v3.2-cpu.onnx 'logits' is already sigmoided in [0.0, 1.0].
        prob = float(flat[0])
        if not math.isfinite(prob):
            return None
        return (prob >= self.threshold, prob, elapsed_ms)


def compute_path_a_score(
    frame: np.ndarray,
    noise_floor: float,
    threshold_rms: float = SPEECH_RMS_THRESHOLD,
) -> tuple[float, float]:
    """Compute Path A VAD probability in [0, 1] and slowly-adapting noise floor."""
    arr = np.asarray(frame, dtype=np.float32)
    floor = max(float(noise_floor), 1e-6)
    if arr.size == 0:
        return 0.0, floor
    rms = float(np.sqrt(np.mean(arr * arr, dtype=np.float64)))
    if rms < floor:
        updated_floor = 0.80 * floor + 0.20 * rms
    elif rms < threshold_rms:
        updated_floor = 0.92 * floor + 0.08 * rms
    else:
        updated_floor = floor
    updated_floor = max(updated_floor, 1e-6)
    snr = rms / updated_floor
    snr_score = max(0.0, min(1.0, (snr - 1.5) / 2.0))
    lvl_score = max(0.0, min(1.0, rms / max(float(threshold_rms), 1e-6)))
    prob = max(0.0, min(1.0, 0.75 * snr_score + 0.25 * lvl_score))
    return prob, updated_floor


def encode_wav_s16_bytes(audio_f32: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """Encode mono float32 samples into a canonical 16-bit PCM RIFF WAV byte string."""
    arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes() if arr.size else b""
    data_size = len(pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        int(sr),
        int(sr) * 2,
        2,
        16,
        b"data",
        data_size,
    )
    return header + pcm


def build_multipart_transcription(
    wav_bytes: bytes,
    *,
    language: str = "",
    prompt: str = "",
    response_format: str = "json",
    boundary: str | None = None,
) -> tuple[bytes, str]:
    """Build RFC 7578 multipart/form-data body and Content-Type header for /v1/audio/transcriptions."""
    bnd = boundary or f"----deck-asr-{os.urandom(12).hex()}"
    parts: list[bytes] = []

    def _add_field(name: str, value: str) -> None:
        parts.append(
            f"--{bnd}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )

    parts.append(
        f"--{bnd}\r\n"
        'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n".encode("utf-8")
        + wav_bytes
        + b"\r\n"
    )
    if response_format:
        _add_field("response_format", response_format)
    lang = (language or "").strip()
    if lang:
        _add_field("language", lang)
    pr = (prompt or "").strip()
    if pr:
        _add_field("prompt", pr)
    parts.append(f"--{bnd}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={bnd}"


def transcribe_qwen_http(
    audio_16k: np.ndarray,
    *,
    base_url: str | None = None,
    language: str | None = None,
    prompt: str | None = None,
    timeout: float | None = None,
) -> str:
    """POST WAV audio to Qwen3-ASR /v1/audio/transcriptions and return stripped text."""
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return ""
    url_base = (ASR_QWEN_URL if base_url is None else base_url).rstrip("/")
    lang = ASR_QWEN_LANG if language is None else language
    pr = str(get_live_audio_settings()["params"]["asr_prompt"]) if prompt is None else prompt
    to = ASR_QWEN_TIMEOUT if timeout is None else timeout
    wav_bytes = encode_wav_s16_bytes(arr, SAMPLE_RATE)
    body, content_type = build_multipart_transcription(wav_bytes, language=lang, prompt=pr)
    req = urllib.request.Request(
        f"{url_base}/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=to) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        raise RuntimeError("invalid Qwen ASR JSON response")
    return payload["text"].strip()


def transcribe_utterance(asr, audio_16k: np.ndarray, *, prompt: str | None = None) -> tuple[str, str]:
    """Transcribe preprocessed 16 kHz utterance via Qwen3-ASR HTTP or local SenseVoice."""
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return "", "sensevoice"
    if ASR_ENGINE == "qwen":
        try:
            return transcribe_qwen_http(arr, prompt=prompt), "qwen"
        except Exception as exc:
            log.warning("[asr] qwen fallback -> sensevoice: %s", exc)
    if asr is None:
        log.warning("[asr] sensevoice recognizer unavailable; returning empty transcript")
        return "", "none"
    stream = asr.create_stream()
    stream.accept_waveform(SAMPLE_RATE, arr)
    asr.decode_stream(stream)
    return (stream.result.text or "").strip(), "sensevoice"


def normalize_pcm_s16(
    samples_f32: np.ndarray,
    target_peak: float = TTS_TARGET_PEAK,
    max_gain: float = TTS_MAX_GAIN,
) -> bytes:
    """Peak-normalize float32 samples safely to target_peak without amplifying silence."""
    arr = np.asarray(samples_f32, dtype=np.float32)
    if arr.size == 0:
        return b""
    peak = float(np.max(np.abs(arr)))
    if peak < 1e-4:
        return np.zeros(arr.size, dtype=np.int16).tobytes()
    gain = min(target_peak / peak, max_gain)
    return (np.clip(arr * gain, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()


def declick_leading_pcm(
    pcm: bytes,
    sr: int = 24000,
    max_skip_ms: float = 70.0,
    fade_ms: float = 15.0,
) -> bytes:
    """Trim a leading codec pop followed by a quiet valley and apply a linear fade-in."""
    usable = len(pcm) - (len(pcm) % 2)
    if usable <= 0:
        return b""
    samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32) / 32768.0
    win = max(1, int(sr * 0.005))
    max_skip_samples = int(sr * max_skip_ms / 1000.0)
    if samples.size > win and max_skip_samples > win:
        w0_peak = float(np.max(np.abs(samples[:win])))
        if w0_peak >= 0.05:
            limit = min(samples.size, max_skip_samples)
            for start in range(win, limit, win):
                end = min(samples.size, start + win)
                if float(np.max(np.abs(samples[start:end]))) <= 0.025:
                    samples = samples[start:].copy()
                    break
    fade_len = min(samples.size, max(0, int(sr * fade_ms / 1000.0)))
    if fade_len > 0:
        samples[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def apply_pcm_gain_s16(pcm: bytes, gain: float = 1.10, peak_limit: float = 0.95) -> bytes:
    """Scale s16le PCM safely and clip to [-peak_limit, peak_limit]."""
    if not pcm:
        return b""
    if gain == 1.0:
        return pcm
    usable = len(pcm) - (len(pcm) % 2)
    if usable <= 0:
        return b""
    samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32) / 32768.0
    scaled = np.clip(samples * np.float32(gain), -float(peak_limit), float(peak_limit))
    return (scaled * 32767.0).astype("<i2").tobytes()


def qwen_max_new_tokens(text: str) -> int:
    """Bound Qwen3-TTS token generation budget from clause text length."""
    return min(384, max(80, len((text or "").strip()) * 10))


def voice_list_contains(payload: object, voice_name: str) -> bool:
    """Check whether a /v1/audio/voices payload contains voice_name."""
    target = (voice_name or "").strip()
    if not target:
        return False
    items: object
    if isinstance(payload, dict):
        items = payload.get("voices") if isinstance(payload.get("voices"), list) else payload.get("data")
    elif isinstance(payload, list):
        items = payload
    else:
        return False
    if not isinstance(items, list):
        return False
    for item in items:
        if isinstance(item, str) and item.strip() == target:
            return True
        if isinstance(item, dict):
            for key in ("name", "id"):
                val = item.get(key)
                if isinstance(val, str) and val.strip() == target:
                    return True
    return False


_QWEN_VOICE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_qwen_voice_name(name: str) -> str:
    """Validate that a Qwen voice name is a safe single path segment."""
    if not isinstance(name, str) or name in (".", "..") or not _QWEN_VOICE_NAME_RE.fullmatch(name):
        raise ValueError(f"invalid qwen voice name: {name!r}")
    return name


def build_qwen_register_payload(name: str, voice_dir: Path) -> dict[str, str]:
    """Read {name}.{txt,spk,rvq} from voice_dir into /v1/audio/voices registration JSON."""
    safe_name = _validate_qwen_voice_name(name)
    base_dir = voice_dir.resolve()
    paths: dict[str, Path] = {}
    for ext in ("txt", "spk", "rvq"):
        resolved = (base_dir / f"{safe_name}.{ext}").resolve()
        if not resolved.is_relative_to(base_dir):
            raise ValueError(f"qwen voice path escapes voice_dir: {resolved}")
        paths[ext] = resolved
    ref_text = paths["txt"].read_text(encoding="utf-8").strip()
    spk_b64 = base64.b64encode(paths["spk"].read_bytes()).decode("ascii")
    rvq_b64 = base64.b64encode(paths["rvq"].read_bytes()).decode("ascii")
    return {
        "name": safe_name,
        "ref_text": ref_text,
        "spk_b64": spk_b64,
        "rvq_b64": rvq_b64,
    }


# ---------------------------------------------------------------- daemon IPC
class DaemonEventPoster:
    """Non-blocking FIFO poster for /api/voice/event and /api/voice/control on deck-assistantd."""

    def __init__(self, base_url: str = API_BASE) -> None:
        base = base_url.rstrip("/")
        self._url = f"{base}/api/voice/event"
        self._control_url = f"{base}/api/voice/control"
        self._q: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(maxsize=128)
        self._thread = threading.Thread(target=self._loop, name="daemon-events", daemon=True)
        self._thread.start()

    def _enqueue(self, url: str, payload: dict[str, Any], label: str) -> None:
        try:
            self._q.put_nowait((url, payload))
        except queue.Full:
            log.warning("[ipc] event queue full; dropping %s", label)

    def post(self, event: str, **fields: Any) -> None:
        payload = {"event": event, **{k: v for k, v in fields.items() if v is not None}}
        self._enqueue(self._url, payload, event)

    def post_control(self, kind: str, **payload: Any) -> None:
        frame = {"kind": kind, **payload}
        self._enqueue(self._control_url, frame, f"control:{kind}")

    def close(self, timeout: float = 1.0) -> None:
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=timeout)

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            url, payload = item
            try:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.0) as resp:
                    resp.read()
            except Exception as exc:
                label = payload.get("event") or payload.get("kind")
                log.debug("[ipc] %s post failed: %s", label, exc)


def should_trigger_external_listen(prev_state: str | None, new_state: str) -> bool:
    """Only trigger on live idle -> listening transitions, never on initial snapshot."""
    return prev_state == "idle" and new_state == "listening"


class ExternalStateWsWatcher:
    """Minimal stdlib RFC6455 client watching ws://127.0.0.1:8930/ws for external wakes."""

    def __init__(
        self,
        ws_url: str,
        on_external_listen: Callable[[], None],
        on_audio_settings: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._ws_url = ws_url
        self._on_external_listen = on_external_listen
        self._on_audio_settings = on_audio_settings
        self._stop_ev = threading.Event()
        self._in_turn = False
        self._ignore_until = 0.0
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name="daemon-ws", daemon=True)

    def _handle_message(self, msg: dict[str, Any], prev_state: str | None) -> str | None:
        mtype = msg.get("type")
        if mtype == "vad_config":
            cfg, applied = _apply_vad_config_checked(msg)
            if applied:
                log.info(
                    "[vad] updated sensitivity=%d%% start=%.2f keep=%.2f rms=%.4f min_ms=%d hangover_ms=%d",
                    cfg["sensitivity_pct"],
                    cfg["start_threshold"],
                    cfg["keep_threshold"],
                    cfg["speech_rms_threshold"],
                    cfg["min_speech_ms"],
                    cfg["hangover_ms"],
                )
            return prev_state
        if mtype == "audio_settings":
            audio_cfg, applied = _apply_audio_settings_checked(msg)
            if applied:
                s = audio_cfg["settings"]
                p = audio_cfg["params"]
                log.info(
                    "[audio] updated vad=%d%% wake=%d%% hangover=%s barge_in=%s(%d%%) followup=%ds hotwords=%d tts_gain=%.2f night_cap=%s(%.2f %02d-%02d)",
                    s["vad_sensitivity_pct"],
                    s["wake_sensitivity_pct"],
                    s["hangover_ms_override"] if s["hangover_ms_override"] is not None else "auto",
                    "on" if p["barge_in"]["enabled"] else "off",
                    s["barge_in_sensitivity_pct"],
                    s["follow_up_window_secs"],
                    len(s["asr_hotwords"]),
                    p["tts_gain"],
                    "on" if p["night_volume_cap_enabled"] else "off",
                    p["night_tts_gain"],
                    p["night_start_hour"],
                    p["night_end_hour"],
                )
                if self._on_audio_settings is not None:
                    try:
                        self._on_audio_settings(audio_cfg)
                    except Exception as exc:
                        log.warning("[audio] on_audio_settings callback failed: %s", exc)
            return prev_state
        new_state: str | None = None
        if mtype == "snapshot" and isinstance(msg.get("snapshot"), dict):
            new_state = str(msg["snapshot"].get("assistant_state", "")).lower()
        elif mtype == "audio_tick":
            new_state = str(msg.get("assistant_state", "")).lower()
        if new_state:
            if should_trigger_external_listen(prev_state, new_state):
                if not self._should_ignore_external():
                    self._on_external_listen()
            return new_state
        return prev_state

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        with self._lock:
            sock = self._sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                try:
                    sock.close()
                except Exception:
                    pass
                self._sock = None

    def set_in_turn(self, active: bool, suppress_after_secs: float = 1.2) -> None:
        with self._lock:
            self._in_turn = active
            self._ignore_until = time.monotonic() + suppress_after_secs

    def _should_ignore_external(self) -> bool:
        with self._lock:
            return self._in_turn or time.monotonic() < self._ignore_until

    @staticmethod
    def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    @staticmethod
    def _send_frame(sock: socket.socket, opcode: int, payload: bytes = b"") -> None:
        mask = os.urandom(4)
        length = len(payload)
        if length < 126:
            hdr = struct.pack("!BB", 0x80 | opcode, 0x80 | length)
        elif length < 65536:
            hdr = struct.pack("!BBH", 0x80 | opcode, 0x80 | 126, length)
        else:
            hdr = struct.pack("!BBQ", 0x80 | opcode, 0x80 | 127, length)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        sock.sendall(hdr + mask + masked)

    def _connect(self) -> tuple[socket.socket, bytes]:
        parsed = urllib.parse.urlparse(self._ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/ws"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        sock = socket.create_connection((host, port), timeout=5.0)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        expect = base64.b64encode(
            hashlib.sha1((key + WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(req.encode("ascii"))
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise ConnectionError("EOF during websocket handshake")
            buf.extend(chunk)
            if len(buf) > 16384:
                sock.close()
                raise ConnectionError("websocket handshake header too large")
        sep = buf.index(b"\r\n\r\n")
        head = buf[:sep].decode("latin1")
        extra = bytes(buf[sep + 4 :])
        if " 101 " not in head.splitlines()[0]:
            sock.close()
            raise ConnectionError(f"websocket upgrade rejected: {head.splitlines()[0]}")
        if expect.lower() not in head.lower():
            sock.close()
            raise ConnectionError("websocket Sec-WebSocket-Accept mismatch")
        sock.settimeout(None)
        return sock, extra

    def _loop(self) -> None:
        backoff = 1.0
        while not self._stop_ev.is_set():
            sock: socket.socket | None = None
            try:
                sock, extra = self._connect()
                with self._lock:
                    self._sock = sock
                backoff = 1.0
                prev_state: str | None = None
                pending_bytes = bytearray(extra)

                def read_n(n: int) -> bytes | None:
                    while len(pending_bytes) < n:
                        chunk = sock.recv(max(4096, n - len(pending_bytes)))
                        if not chunk:
                            return None
                        pending_bytes.extend(chunk)
                    out = bytes(pending_bytes[:n])
                    del pending_bytes[:n]
                    return out

                frag_buf = bytearray()
                while not self._stop_ev.is_set():
                    hdr = read_n(2)
                    if not hdr:
                        break
                    fin = bool(hdr[0] & 0x80)
                    opcode = hdr[0] & 0x0F
                    masked = bool(hdr[1] & 0x80)
                    length = hdr[1] & 0x7F
                    if length == 126:
                        ext = read_n(2)
                        if not ext:
                            break
                        length = struct.unpack("!H", ext)[0]
                    elif length == 127:
                        ext = read_n(8)
                        if not ext:
                            break
                        length = struct.unpack("!Q", ext)[0]
                    if length > 4 * 1024 * 1024:
                        break
                    mask_key = read_n(4) if masked else b""
                    if masked and not mask_key:
                        break
                    payload = read_n(length) if length > 0 else b""
                    if payload is None:
                        break
                    if masked:
                        payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
                    if opcode == 0x8:  # close
                        break
                    if opcode == 0x9:  # ping
                        self._send_frame(sock, 0xA, payload)
                        continue
                    if opcode == 0xA:  # pong
                        continue
                    if opcode in (0x1, 0x0):
                        frag_buf.extend(payload)
                        if not fin:
                            continue
                        raw_msg = bytes(frag_buf)
                        frag_buf.clear()
                        try:
                            msg = json.loads(raw_msg.decode("utf-8", "replace"))
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(msg, dict):
                            continue
                        prev_state = self._handle_message(msg, prev_state)
            except Exception as exc:
                if not self._stop_ev.is_set():
                    log.debug("[ws] disconnected (%s); retrying in %.1fs", exc, backoff)
            finally:
                with self._lock:
                    if self._sock is sock:
                        self._sock = None
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
            if not self._stop_ev.is_set():
                time.sleep(backoff)
                backoff = min(5.0, backoff * 1.5)


class TurnStreamCancel:
    """Thread-safe canceller for an active HTTP SSE /api/voice/turn request."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._conn: http.client.HTTPConnection | None = None

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def attach(self, conn: http.client.HTTPConnection) -> bool:
        with self._lock:
            if self._cancelled:
                try:
                    conn.close()
                except Exception:
                    pass
                return False
            self._conn = conn
            return True

    def clear(self) -> None:
        with self._lock:
            self._conn = None

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            conn = self._conn
            self._conn = None
        if conn is not None:
            sock = conn.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
            try:
                conn.close()
            except Exception:
                pass


def _post_avatar_emotion_async(emotion: str, base_url: str = API_BASE) -> None:
    """Best-effort non-blocking POST /api/avatar/emotion right before clause playback."""
    em = str(emotion or "").strip().lower()
    if not em:
        return
    url = f"{base_url.rstrip('/')}/api/avatar/emotion"
    body = json.dumps({"emotion": em}, ensure_ascii=False).encode("utf-8")

    def _send() -> None:
        try:
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                resp.read()
        except Exception as exc:
            log.debug("[avatar] emotion sync failed (%s): %s", em, exc)

    threading.Thread(target=_send, name="avatar-emotion", daemon=True).start()


def stream_daemon_turn(
    prompt: str,
    clause_q: queue.Queue[str | tuple[str, str] | None],
    cancel: TurnStreamCancel,
    source: str = "voice",
) -> tuple[str, float | None, str | None]:
    """Stream POST /api/voice/turn SSE events and push clauses straight into TTS."""
    parsed = urllib.parse.urlparse(API_BASE)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=60.0)
    if not cancel.attach(conn):
        return "", None, None

    body = json.dumps(
        {"text": prompt, "source": source, "speak_via_daemon": False},
        ensure_ascii=False,
    ).encode("utf-8")
    first_tok_ts: float | None = None
    deltas: list[str] = []
    clauses_seen: list[str] = []
    try:
        conn.request(
            "POST",
            "/api/voice/turn",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        resp = conn.getresponse()
        if resp.status >= 400:
            err_body = resp.read().decode("utf-8", "replace")[:200]
            return "", first_tok_ts, f"HTTP {resp.status}: {err_body}"
        for ev, payload in iter_sse_events(resp):
            if cancel.cancelled:
                break
            if ev == "delta":
                delta = str(payload.get("delta") or "")
                if delta:
                    if first_tok_ts is None:
                        first_tok_ts = time.monotonic()
                    deltas.append(delta)
            elif ev == "clause":
                clause = str(payload.get("clause") or "").strip()
                if clause:
                    if first_tok_ts is None:
                        first_tok_ts = time.monotonic()
                    clauses_seen.append(clause)
                    if is_no_reply(clause):
                        continue
                    tts_clause = strip_spoken_tags(strip_no_reply_token(clause))
                    if tts_clause:
                        emotion = str(payload.get("emotion") or "").strip().lower()
                        clause_q.put((tts_clause, emotion) if emotion else tts_clause)
            elif ev == "error":
                return "", first_tok_ts, str(payload.get("error") or "daemon turn error")
            elif ev == "done":
                reply = str(payload.get("reply") or "").strip()
                if not reply:
                    reply = ("".join(deltas) or "".join(clauses_seen)).strip()
                if not clauses_seen and reply and not is_no_reply(reply):
                    tts_reply = strip_spoken_tags(strip_no_reply_token(reply))
                    if tts_reply:
                        emotion = str(payload.get("emotion") or "").strip().lower()
                        clause_q.put((tts_reply, emotion) if emotion else tts_reply)
                return reply, first_tok_ts, None
    except Exception as exc:
        if cancel.cancelled:
            return "", first_tok_ts, None
        return "", first_tok_ts, str(exc)
    finally:
        cancel.clear()
        try:
            conn.close()
        except Exception:
            pass
    reply = ("".join(deltas) or "".join(clauses_seen)).strip()
    return reply, first_tok_ts, None


# ---------------------------------------------------------------- model builders
def build_kws():
    assert sherpa_onnx is not None
    pick = lambda pat, alt: next(KWS_DIR.glob(pat), None) or next(KWS_DIR.glob(alt))
    log.info("[init] loading strict KWS %s", KWS_DIR.name)
    return sherpa_onnx.KeywordSpotter(
        tokens=str(KWS_DIR / "tokens.txt"),
        encoder=str(pick("encoder-epoch-99-*.int8.onnx", "encoder-*.onnx")),
        decoder=str(pick("decoder-epoch-99-*.int8.onnx", "decoder-*.onnx")),
        joiner=str(pick("joiner-epoch-99-*.int8.onnx", "joiner-*.onnx")),
        num_threads=2,
        max_active_paths=8,
        keywords_file=str(KEYWORDS_FILE),
        keywords_score=KWS_SCORE,
        keywords_threshold=KWS_THRESHOLD,
        provider="cpu",
    )


def build_kws_loose(
    loose_score: float | None = None,
    loose_threshold: float | None = None,
):
    """Build looser second-tier KWS reusing KEYWORDS_FILE tokens/sandhi list."""
    assert sherpa_onnx is not None
    wake_p = get_live_audio_settings()["params"]["wake"]
    score = float(wake_p["loose_score"] if loose_score is None else loose_score)
    threshold = float(wake_p["loose_threshold"] if loose_threshold is None else loose_threshold)
    pick = lambda pat, alt: next(KWS_DIR.glob(pat), None) or next(KWS_DIR.glob(alt))
    out_lines: list[str] = []
    for raw in KEYWORDS_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        rewritten = []
        for tok in line.split():
            if tok.startswith(":"):
                rewritten.append(f":{score:.2f}")
            elif tok.startswith("#"):
                rewritten.append(f"#{threshold:.3f}")
            else:
                rewritten.append(tok)
        out_lines.append(" ".join(rewritten))
    loose_path = Path(tempfile.gettempdir()) / "keywords_huahua_loose.txt"
    loose_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    log.info(
        "[init] loading loose KWS tier (score=%.2f, thr=%.3f)",
        score,
        threshold,
    )
    return sherpa_onnx.KeywordSpotter(
        tokens=str(KWS_DIR / "tokens.txt"),
        encoder=str(pick("encoder-epoch-99-*.int8.onnx", "encoder-*.onnx")),
        decoder=str(pick("decoder-epoch-99-*.int8.onnx", "decoder-*.onnx")),
        joiner=str(pick("joiner-epoch-99-*.int8.onnx", "joiner-*.onnx")),
        num_threads=2,
        max_active_paths=8,
        keywords_file=str(loose_path),
        keywords_score=score,
        keywords_threshold=threshold,
        provider="cpu",
    )


def build_asr():
    assert sherpa_onnx is not None
    log.info("[init] loading SenseVoice ASR %s", ASR_DIR.name)
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(ASR_DIR / "model.int8.onnx"),
        tokens=str(ASR_DIR / "tokens.txt"),
        num_threads=2,
        language="zh",
        use_itn=True,
        provider="cpu",
    )


def _select_local_tts_backend(
    preferred: str,
    melo_dir: Path,
    matcha_dir: Path,
    matcha_vocoder: Path,
    aishell_dir: Path,
) -> str:
    """Select local TTS backend ('melo', 'matcha', or 'aishell3') from preference and disk state."""
    del aishell_dir  # aishell3 is the unconditional last-resort fallback
    pref = (preferred or "auto").strip().lower()
    has_melo = (melo_dir / "model.onnx").exists()
    has_matcha = (matcha_dir / "model-steps-3.onnx").exists() and matcha_vocoder.exists()
    if pref == "melo" and has_melo:
        return "melo"
    if pref == "matcha" and has_matcha:
        return "matcha"
    if pref == "aishell3":
        return "aishell3"
    if has_melo:
        return "melo"
    if has_matcha:
        return "matcha"
    return "aishell3"


def _local_tts_source(sr: int) -> str:
    if sr == 44100:
        return "melo"
    if sr == 22050:
        return "matcha"
    return "local"


def _local_tts_params(tts) -> tuple[int, float]:
    if tts.sample_rate in (22050, 44100) or getattr(tts, "num_speakers", 1) == 1:
        return 0, 1.0
    return TTS_SID, 1.08


def build_tts():
    assert sherpa_onnx is not None
    pref = (TTS_LOCAL_MODEL or "auto").strip().lower()
    backend = _select_local_tts_backend(pref, MELO_DIR, MATCHA_DIR, MATCHA_VOCODER, TTS_DIR)
    if pref != "auto" and backend != pref:
        log.warning("[init] requested local TTS %r unavailable; using %s", pref, backend)

    if backend == "melo":
        log.info("[init] loading local TTS %s", MELO_DIR.name)
        fsts = [
            str(MELO_DIR / name)
            for name in ("phone.fst", "date.fst", "number.fst", "new_heteronym.fst")
            if (MELO_DIR / name).exists()
        ]
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(MELO_DIR / "model.onnx"),
                    lexicon=str(MELO_DIR / "lexicon.txt"),
                    tokens=str(MELO_DIR / "tokens.txt"),
                    dict_dir=str(MELO_DIR / "dict"),
                ),
                provider="cpu",
                num_threads=4,
            ),
            rule_fsts=",".join(fsts),
            max_num_sentences=1,
        )
        tts = sherpa_onnx.OfflineTts(cfg)
        log.info("[init] local TTS ready (melo, sr=%d)", tts.sample_rate)
        return tts

    if backend == "matcha":
        acoustic = MATCHA_DIR / "model-steps-3.onnx"
        log.info("[init] loading local TTS %s + %s", MATCHA_DIR.name, MATCHA_VOCODER.name)
        fsts = [
            str(MATCHA_DIR / name)
            for name in ("phone.fst", "date.fst", "number.fst")
            if (MATCHA_DIR / name).exists()
        ]
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                    acoustic_model=str(acoustic),
                    vocoder=str(MATCHA_VOCODER),
                    lexicon=str(MATCHA_DIR / "lexicon.txt"),
                    tokens=str(MATCHA_DIR / "tokens.txt"),
                    dict_dir=str(MATCHA_DIR / "dict"),
                ),
                provider="cpu",
                num_threads=4,
            ),
            rule_fsts=",".join(fsts),
            max_num_sentences=1,
        )
        tts = sherpa_onnx.OfflineTts(cfg)
        log.info("[init] local TTS ready (matcha, sr=%d)", tts.sample_rate)
        return tts

    log.info("[init] loading fallback local TTS %s", TTS_DIR.name)
    cfg = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(TTS_DIR / "model.onnx"),
                lexicon=str(TTS_DIR / "lexicon.txt"),
                tokens=str(TTS_DIR / "tokens.txt"),
            ),
            provider="cpu",
            num_threads=4,
        ),
        max_num_sentences=1,
    )
    tts = sherpa_onnx.OfflineTts(cfg)
    log.info("[init] local TTS ready (aishell3, sr=%d)", tts.sample_rate)
    return tts


def cache_ack_local(tts) -> tuple[bytes, int]:
    sid, speed = _local_tts_params(tts)
    a = tts.generate(ACK_TEXT, sid=sid, speed=speed)
    return normalize_pcm_s16(np.array(a.samples, dtype=np.float32)), tts.sample_rate


_QWEN_VOICE_LOCK = threading.Lock()
_QWEN_REGISTERED_VOICES: set[tuple[str, str]] = set()


def _invalidate_qwen_voice(base_url: str, voice_name: str) -> None:
    key = (base_url.rstrip("/"), voice_name)
    with _QWEN_VOICE_LOCK:
        _QWEN_REGISTERED_VOICES.discard(key)


def ensure_qwen_voice_registered(
    base_url: str = TTS_QWEN_URL,
    voice_name: str = TTS_QWEN_VOICE,
    voice_dir: Path = TTS_QWEN_DIR,
    timeout: float = 5.0,
) -> None:
    """Ensure voice_name is registered on qwentts.cpp tts-server, caching per (base_url, voice_name)."""
    base = base_url.rstrip("/")
    key = (base, voice_name)
    with _QWEN_VOICE_LOCK:
        if key in _QWEN_REGISTERED_VOICES:
            return
        with urllib.request.urlopen(f"{base}/v1/audio/voices", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if voice_list_contains(payload, voice_name):
            _QWEN_REGISTERED_VOICES.add(key)
            return
        reg_body = json.dumps(
            build_qwen_register_payload(voice_name, voice_dir),
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/v1/audio/voices",
            data=reg_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
        _QWEN_REGISTERED_VOICES.add(key)
        log.info("[tts] registered qwen voice %r at %s", voice_name, base)


def _qwen_speech_request(text: str) -> urllib.request.Request:
    body = json.dumps(
        {
            "input": text,
            "voice": TTS_QWEN_VOICE,
            "language": TTS_QWEN_LANG,
            "response_format": "pcm",
            "seed": TTS_QWEN_SEED,
            "max_new_tokens": qwen_max_new_tokens(text),
        },
        ensure_ascii=False,
    ).encode("utf-8")
    return urllib.request.Request(
        f"{TTS_QWEN_URL}/v1/audio/speech",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )


def fetch_qwen_pcm(text: str, timeout: float = TTS_QWEN_TIMEOUT) -> tuple[bytes, int, str]:
    """Synthesize full PCM via Qwen3-TTS, declick leading pop, and apply fixed gain."""
    ensure_qwen_voice_registered(TTS_QWEN_URL, TTS_QWEN_VOICE, TTS_QWEN_DIR)
    req = _qwen_speech_request(text)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except Exception:
        _invalidate_qwen_voice(TTS_QWEN_URL, TTS_QWEN_VOICE)
        raise
    if not raw or len(raw) % 2 != 0:
        raise RuntimeError(f"invalid qwen PCM length={len(raw)}")
    gain = effective_qwen_tts_gain()
    pcm = apply_pcm_gain_s16(declick_leading_pcm(raw, sr=TTS_QWEN_SR), gain=gain)
    if not pcm or len(pcm) % 2 != 0:
        raise RuntimeError(f"invalid processed qwen PCM length={len(pcm)}")
    return pcm, TTS_QWEN_SR, "qwen"


def stream_qwen_pcm(
    text: str,
    stop_ev: threading.Event,
    timeout: float = TTS_QWEN_TIMEOUT,
) -> Iterator[tuple[bytes, int, str]]:
    """Stream s16le 24 kHz PCM chunks from Qwen3-TTS, declicking the first 80 ms."""
    if stop_ev.is_set():
        return
    ensure_qwen_voice_registered(TTS_QWEN_URL, TTS_QWEN_VOICE, TTS_QWEN_DIR)
    req = _qwen_speech_request(text)
    gain = effective_qwen_tts_gain()
    min_head = int(TTS_QWEN_SR * 0.08) * 2
    head_buf = bytearray()
    head_emitted = False
    emitted_any = False
    carry = b""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            while not stop_ev.is_set():
                raw = r.read(4096)
                if not raw or stop_ev.is_set():
                    break
                data = carry + raw
                if len(data) % 2 != 0:
                    carry = data[-1:]
                    data = data[:-1]
                else:
                    carry = b""
                if not data:
                    continue
                if not head_emitted:
                    head_buf.extend(data)
                    if len(head_buf) >= min_head:
                        chunk = apply_pcm_gain_s16(
                            declick_leading_pcm(bytes(head_buf), sr=TTS_QWEN_SR),
                            gain=gain,
                        )
                        head_emitted = True
                        head_buf.clear()
                        if chunk:
                            emitted_any = True
                            yield chunk, TTS_QWEN_SR, "qwen"
                else:
                    chunk = apply_pcm_gain_s16(data, gain=gain)
                    if chunk:
                        emitted_any = True
                        yield chunk, TTS_QWEN_SR, "qwen"
        if not stop_ev.is_set() and carry:
            log.warning("[tts] qwen stream ended with trailing odd byte")
        if not stop_ev.is_set() and not head_emitted:
            if head_buf:
                chunk = apply_pcm_gain_s16(
                    declick_leading_pcm(bytes(head_buf), sr=TTS_QWEN_SR),
                    gain=gain,
                )
                head_buf.clear()
                if chunk:
                    emitted_any = True
                    yield chunk, TTS_QWEN_SR, "qwen"
            if not emitted_any:
                raise RuntimeError("qwen TTS returned empty PCM stream")
    except urllib.error.HTTPError as exc:
        if exc.code == 404 or not emitted_any:
            _invalidate_qwen_voice(TTS_QWEN_URL, TTS_QWEN_VOICE)
        raise
    except Exception:
        if not emitted_any:
            _invalidate_qwen_voice(TTS_QWEN_URL, TTS_QWEN_VOICE)
        raise


def fetch_edge_pcm(text: str, timeout: float = TTS_EDGE_TIMEOUT) -> tuple[bytes, int, str]:
    url = f"{TTS_PCM_URL}?voice={urllib.parse.quote(TTS_EDGE_VOICE)}&text={urllib.parse.quote(text)}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        pcm = r.read()
        sr = int(r.headers.get("X-TTS-Sample-Rate") or r.headers.get("X-Sample-Rate") or TTS_EDGE_SR)
        cache_state = r.headers.get("X-TTS-Cache") or r.headers.get("X-Cache") or "?"
    if not pcm or len(pcm) % 2 != 0:
        raise RuntimeError(f"invalid edge PCM length={len(pcm)}")
    return pcm, sr, f"edge:{cache_state}"


def load_ack_pcm(tts) -> tuple[bytes, int]:
    if TTS_ENGINE == "qwen":
        try:
            safe_voice: str | None = _validate_qwen_voice_name(TTS_QWEN_VOICE)
        except ValueError as exc:
            log.warning("[init] invalid qwen voice %r (%s); using local TTS", TTS_QWEN_VOICE, exc)
            safe_voice = None
        if safe_voice is not None:
            pcm_path = STATE_DIR / f"ack_zai_qwen_{safe_voice}_24k.pcm"
            if pcm_path.exists() and pcm_path.stat().st_size > 1000:
                log.info("[init] ack loaded from local qwen cache (%d bytes, %d Hz)", pcm_path.stat().st_size, TTS_QWEN_SR)
                return pcm_path.read_bytes(), TTS_QWEN_SR
            try:
                pcm, sr, _ = fetch_qwen_pcm(ACK_TEXT, timeout=TTS_QWEN_TIMEOUT)
                tmp = pcm_path.with_suffix(".pcm.part")
                tmp.write_bytes(pcm)
                tmp.replace(pcm_path)
                log.info("[init] ack fetched from qwen TTS (%d bytes, %d Hz)", len(pcm), sr)
                return pcm, sr
            except Exception as exc:
                log.warning("[init] ack qwen-tts fetch failed (%s); using local TTS", exc)
    if TTS_ENGINE == "edge":
        pcm_path = STATE_DIR / "ack_zai_xiaoxiao_24k.pcm"
        if pcm_path.exists() and pcm_path.stat().st_size > 1000:
            log.info("[init] ack loaded from local edge cache (%d bytes, %d Hz)", pcm_path.stat().st_size, TTS_EDGE_SR)
            return pcm_path.read_bytes(), TTS_EDGE_SR
        try:
            pcm, sr, _ = fetch_edge_pcm(ACK_TEXT, timeout=8.0)
            tmp = pcm_path.with_suffix(".pcm.part")
            tmp.write_bytes(pcm)
            tmp.replace(pcm_path)
            log.info("[init] ack fetched from Rust /api/tts/pcm (%d bytes, %d Hz)", len(pcm), sr)
            return pcm, sr
        except Exception as exc:
            log.warning("[init] ack edge-tts fetch failed (%s); using local TTS", exc)
    pcm, sr = cache_ack_local(tts)
    log.info("[init] ack synthesized locally (%d bytes, %d Hz)", len(pcm), sr)
    return pcm, sr


def _pacat_cmd(sr: int) -> list[str]:
    cmd = [
        "pacat",
        "--playback",
        "--raw",
        "--format=s16le",
        f"--rate={sr}",
        "--channels=1",
        "--latency-msec=150",
    ]
    if PLAYBACK_SINK:
        cmd.append(f"--device={PLAYBACK_SINK}")
    return cmd


# ---------------------------------------------------------------- streaming TTS
class StreamingSpeaker:
    """Streams clauses via local TTS (Melo 44.1 kHz / Matcha 22.05 kHz / VITS) or Rust edge-tts (24 kHz) into pacat."""

    def __init__(self, tts, ack_pcm: tuple[bytes, int], events: DaemonEventPoster) -> None:
        self.tts = tts
        self.sr = tts.sample_rate
        self.ack_pcm, self.ack_sr = ack_pcm
        self._events = events
        self.proc: subprocess.Popen | None = None
        self.stop_ev = threading.Event()
        self._cancel_ev: threading.Event | None = None
        self.speaking_ev = threading.Event()
        self.ack_ev = threading.Event()
        self.first_audio_ts: float | None = None
        self.done_ts: float | None = None
        self._lock = threading.Lock()
        self._paused_ev = threading.Event()
        self._cursor_lock = threading.Lock()
        self._cursor_turn_id: str = ""
        self._cursor_segments: list[tuple[str, int]] = []
        self._cursor_written_bytes: int = 0
        self._flag = SPEAK_DIR / f"sidecar-{os.getpid()}"

    def begin_turn_cursor(self, turn_id: str = "") -> None:
        with self._cursor_lock:
            self._cursor_turn_id = turn_id
            self._cursor_segments.clear()
            self._cursor_written_bytes = 0

    def pause(self) -> None:
        self._paused_ev.set()

    def resume(self) -> None:
        self._paused_ev.clear()

    @property
    def paused(self) -> bool:
        return self._paused_ev.is_set()

    def cursor_snapshot(self, timestamp: float | None = None) -> dict[str, Any]:
        ts = time.time() if timestamp is None else float(timestamp)
        with self._cursor_lock:
            turn_id = self._cursor_turn_id
            segments = list(self._cursor_segments)
            remaining = self._cursor_written_bytes
        total_chars = sum(len(text) for text, _ in segments)
        played_chars = 0
        prefix_parts: list[str] = []
        for text, seg_bytes in segments:
            if remaining <= 0:
                break
            if seg_bytes <= 0:
                continue
            if remaining >= seg_bytes:
                played_chars += len(text)
                prefix_parts.append(text)
                remaining -= seg_bytes
            else:
                nchars = (len(text) * remaining) // seg_bytes
                played_chars += nchars
                prefix_parts.append(text[:nchars])
                break
        return {
            "timestamp": ts,
            "turn_id": turn_id,
            "played_chars": played_chars,
            "total_chars": total_chars,
            "text_prefix": "".join(prefix_parts),
        }

    def interrupted_text(self) -> str:
        prefix = str(self.cursor_snapshot()["text_prefix"]).strip()
        if not prefix:
            return "[interrupted]"
        return f"{prefix} [interrupted]"

    def _open_pacat(self, sr: int, cancel_ev: threading.Event | None = None) -> subprocess.Popen | None:
        ev = cancel_ev if cancel_ev is not None else self.stop_ev
        with self._lock:
            if ev.is_set():
                return None
            p = subprocess.Popen(_pacat_cmd(sr), stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.proc = p
            return p

    def _close_pacat(
        self,
        p: subprocess.Popen | None,
        drain: bool,
        cancel_ev: threading.Event | None = None,
    ) -> None:
        if p is None:
            return
        ev = cancel_ev if cancel_ev is not None else self.stop_ev
        try:
            if p.stdin and not p.stdin.closed:
                p.stdin.close()
        except Exception:
            pass
        if drain and not ev.is_set():
            try:
                p.wait(timeout=45)
            except Exception:
                pass
        with self._lock:
            if p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass
            if self.proc is p:
                self.proc = None

    def _synth_clause(self, clean: str) -> tuple[bytes, int, str]:
        if TTS_ENGINE == "edge":
            try:
                return fetch_edge_pcm(clean)
            except Exception as exc:
                log.warning("[tts] edge fallback -> local: %s", exc)
        sid, speed = _local_tts_params(self.tts)
        audio = self.tts.generate(clean, sid=sid, speed=speed)
        if not audio.samples:
            return b"", self.sr, "local:empty"
        return normalize_pcm_s16(np.array(audio.samples, dtype=np.float32)), self.sr, _local_tts_source(self.sr)

    def play_ack_async(self) -> None:
        def _run() -> None:
            pcm, sr = self.ack_pcm, self.ack_sr
            if not pcm:
                pcm, sr = cache_ack_local(self.tts)
            self.ack_ev.set()
            self._events.post("speak_start", text=ACK_TEXT, source="ack")
            p = subprocess.Popen(_pacat_cmd(sr), stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
            try:
                assert p.stdin is not None
                p.stdin.write(pcm)
                p.stdin.close()
                p.wait(timeout=3)
            except Exception:
                p.kill()
            time.sleep(ACK_GUARD_SECS)
            self.ack_ev.clear()
            self._events.post("speak_end", text=ACK_TEXT, source="ack")

        threading.Thread(target=_run, daemon=True).start()

    def stop(self) -> None:
        with self._lock:
            self.stop_ev.set()
            if self._cancel_ev is not None:
                self._cancel_ev.set()
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.terminate()
                except Exception:
                    pass
        self._paused_ev.clear()
        self._flag.unlink(missing_ok=True)
        self.speaking_ev.clear()

    def start_stream(self, clause_q: queue.Queue[str | tuple[str, str] | None]) -> threading.Thread:
        with self._lock:
            if self._cancel_ev is not None:
                self._cancel_ev.set()
            cancel_ev = threading.Event()
            self._cancel_ev = cancel_ev
            self.stop_ev.clear()
        self._paused_ev.clear()
        self.first_audio_ts = None
        self.done_ts = None
        audio_q: queue.Queue[tuple[bytes, int, str, str, float, str] | None] = queue.Queue(
            maxsize=8 if TTS_ENGINE == "qwen" else 2
        )

        def _put_audio(
            item: tuple[bytes, int, str, str, float, str] | None,
            cancel_ev: threading.Event,
        ) -> bool:
            while not cancel_ev.is_set():
                try:
                    audio_q.put(item, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def _prefetch(cancel_ev: threading.Event) -> None:
            try:
                while not cancel_ev.is_set():
                    try:
                        q_item = clause_q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if q_item is None or cancel_ev.is_set():
                        break
                    if isinstance(q_item, tuple):
                        clause = q_item[0]
                        emotion = str(q_item[1]).strip().lower() if len(q_item) > 1 and q_item[1] else ""
                    else:
                        clause = q_item
                        emotion = ""
                    clean = re.sub(r"\s+", " ", re.sub(r"[「」*#`]+", "", clause)).strip()
                    if not clean:
                        continue
                    t0 = time.monotonic()
                    if TTS_ENGINE == "qwen":
                        emitted = False
                        try:
                            for pcm, sr, src in stream_qwen_pcm(clean, cancel_ev):
                                if cancel_ev.is_set():
                                    return
                                if not pcm:
                                    continue
                                synth_ms = (time.monotonic() - t0) * 1000.0 if not emitted else 0.0
                                seg_text = clean if not emitted else ""
                                seg_emotion = emotion if not emitted else ""
                                emitted = True
                                if not _put_audio((pcm, sr, src, seg_text, synth_ms, seg_emotion), cancel_ev):
                                    return
                        except Exception as exc:
                            if not cancel_ev.is_set():
                                if not emitted:
                                    log.warning("[tts] qwen fallback -> local: %s", exc)
                                    pcm, sr, src = self._synth_clause(clean)
                                    synth_ms = (time.monotonic() - t0) * 1000.0
                                    if not cancel_ev.is_set() and pcm:
                                        if not _put_audio((pcm, sr, src, clean, synth_ms, emotion), cancel_ev):
                                            return
                                else:
                                    log.warning("[tts] qwen stream interrupted: %s", exc)
                        continue
                    pcm, sr, src = self._synth_clause(clean)
                    synth_ms = (time.monotonic() - t0) * 1000.0
                    if cancel_ev.is_set() or not pcm:
                        continue
                    if not _put_audio((pcm, sr, src, clean, synth_ms, emotion), cancel_ev):
                        break
            finally:
                _put_audio(None, cancel_ev)

        def _worker(cancel_ev: threading.Event) -> None:
            if cancel_ev.is_set():
                return
            self.speaking_ev.set()
            self._flag.write_text("1")
            self._events.post("speak_start", text="", source="tts")
            threading.Thread(target=_prefetch, args=(cancel_ev,), daemon=True).start()
            p: subprocess.Popen | None = None
            p_sr: int | None = None
            last_played_emotion = ""
            try:
                while not cancel_ev.is_set():
                    try:
                        item = audio_q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if item is None or cancel_ev.is_set():
                        break
                    pcm, sr, src, text, synth_ms, emotion = item
                    if p is None or p_sr != sr or p.poll() is not None:
                        self._close_pacat(p, drain=True, cancel_ev=cancel_ev)
                        p = self._open_pacat(sr, cancel_ev=cancel_ev)
                        p_sr = sr
                        if p is None:
                            break
                    if emotion and emotion != last_played_emotion:
                        last_played_emotion = emotion
                        _post_avatar_emotion_async(emotion)
                    if self.first_audio_ts is None:
                        self.first_audio_ts = time.monotonic()
                        log.info(
                            "[tts] first audio src=%s sr=%d synth=%.0fms clause=%r",
                            src,
                            sr,
                            synth_ms,
                            text,
                        )
                    assert p.stdin is not None
                    slice_bytes = max(2, (sr // 50) * 2)
                    if cancel_ev.is_set():
                        break
                    with self._cursor_lock:
                        if not cancel_ev.is_set():
                            self._cursor_segments.append((text, len(pcm)))
                    for offset in range(0, len(pcm), slice_bytes):
                        if cancel_ev.is_set():
                            break
                        while self._paused_ev.is_set() and not cancel_ev.is_set():
                            time.sleep(0.015)
                        if cancel_ev.is_set():
                            break
                        chunk = pcm[offset : offset + slice_bytes]
                        p.stdin.write(chunk)
                        p.stdin.flush()
                        with self._cursor_lock:
                            if not cancel_ev.is_set():
                                self._cursor_written_bytes += len(chunk)
                self._close_pacat(p, drain=True, cancel_ev=cancel_ev)
                p = None
            except Exception as exc:
                if not cancel_ev.is_set():
                    log.warning("[tts] playback error: %s", exc)
            finally:
                self._close_pacat(p, drain=False, cancel_ev=cancel_ev)
                with self._lock:
                    is_current = self._cancel_ev is cancel_ev
                if is_current:
                    self._flag.unlink(missing_ok=True)
                    self.done_ts = time.monotonic()
                    self.speaking_ev.clear()
                    self._events.post("speak_end", text="", source="tts")

        th = threading.Thread(target=_worker, args=(cancel_ev,), daemon=True)
        th.start()
        return th


# ---------------------------------------------------------------- audio capture & wake
class Mic:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self._preroll: collections.deque[np.ndarray] = collections.deque()

    def push_preroll(self, chunks: Iterable[np.ndarray]) -> None:
        if not chunks:
            return
        new_q = collections.deque(chunks)
        if self._preroll:
            new_q.extend(self._preroll)
        self._preroll = new_q

    def open(self) -> None:
        cmd = [
            "pw-record",
            "--target",
            PIPEWIRE_SOURCE,
            "--raw",
            "--format",
            "s16",
            "--rate",
            str(SAMPLE_RATE),
            "--channels",
            "1",
            "-",
        ]
        log.info("[mic] capture: %s", " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def close(self) -> None:
        self._preroll.clear()
        if self.proc:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
            self.proc = None

    def read(self) -> np.ndarray | None:
        if self._preroll:
            return self._preroll.popleft()
        assert self.proc is not None and self.proc.stdout is not None
        buf = bytearray()
        while len(buf) < CHUNK_BYTES:
            part = self.proc.stdout.read(CHUNK_BYTES - len(buf))
            if not part:
                return None
            buf.extend(part)
        return np.frombuffer(bytes(buf), dtype=np.int16).astype(np.float32) / 32768.0


class StereoRingBuffer:
    """Fixed-size 16 kHz stereo float32 ring buffer with per-read DC removal."""

    def __init__(self, max_samples: int) -> None:
        self._buf = np.zeros((max(1, int(max_samples)), 2), dtype=np.float32)
        self._max = self._buf.shape[0]
        self._pos = 0
        self._filled = 0
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._buf.fill(0.0)
            self._pos = 0
            self._filled = 0

    def append(self, stereo: np.ndarray) -> None:
        arr = np.asarray(stereo, dtype=np.float32).reshape(-1, 2)
        n = int(arr.shape[0])
        if n == 0:
            return
        with self._lock:
            if n >= self._max:
                self._buf[:] = arr[-self._max :]
                self._pos = 0
                self._filled = self._max
                return
            end = self._pos + n
            if end <= self._max:
                self._buf[self._pos : end] = arr
            else:
                first = self._max - self._pos
                self._buf[self._pos :] = arr[:first]
                self._buf[: end - self._max] = arr[first:]
            self._pos = end % self._max
            self._filled = min(self._max, self._filled + n)

    def snapshot(self, max_samples: int | None = None) -> np.ndarray:
        with self._lock:
            if self._filled == 0:
                return np.zeros((0, 2), dtype=np.float32)
            if self._filled < self._max:
                data = self._buf[: self._filled].copy()
            else:
                data = np.concatenate([self._buf[self._pos :], self._buf[: self._pos]], axis=0)
        if max_samples is not None and data.shape[0] > max_samples:
            data = data[-max_samples:]
        if data.shape[0]:
            data = data - data.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
        return data


class RawStereoCaptureThread:
    """Continuously captures raw 16 kHz stereo PCM into StereoRingBuffer for hybrid Stage 2."""

    def __init__(self, source: str, ring: StereoRingBuffer) -> None:
        self._source = source
        self._ring = ring
        self._stop_ev = threading.Event()
        self._proc: subprocess.Popen | None = None

    def start(self) -> None:
        threading.Thread(target=self._loop, name="hybrid-raw", daemon=True).start()

    def stop(self) -> None:
        self._stop_ev.set()
        p = self._proc
        if p is not None and p.poll() is None:
            try:
                p.terminate()
                p.wait(timeout=2)
            except Exception:
                p.kill()
        self._proc = None

    def _loop(self) -> None:
        cmd = [
            "pw-record",
            "--target",
            self._source,
            "--raw",
            "--format",
            "s16",
            "--rate",
            str(SAMPLE_RATE),
            "--channels",
            "2",
            "-",
        ]
        while not self._stop_ev.is_set():
            log.info("[hybrid-raw] capture: %s", " ".join(cmd))
            try:
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                self._proc = p
                assert p.stdout is not None
                chunk_bytes = CHUNK_SAMPLES * 4
                while not self._stop_ev.is_set():
                    buf = bytearray()
                    while len(buf) < chunk_bytes:
                        part = p.stdout.read(chunk_bytes - len(buf))
                        if not part:
                            break
                        buf.extend(part)
                    if len(buf) < chunk_bytes:
                        break
                    arr = (
                        np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0
                    ).reshape(-1, 2)
                    self._ring.append(arr)
            except Exception as exc:
                if not self._stop_ev.is_set():
                    log.warning("[hybrid-raw] error: %s", exc)
            finally:
                if self._proc is not None:
                    try:
                        self._proc.terminate()
                        self._proc.wait(timeout=1)
                    except Exception:
                        pass
                    self._proc = None
            if not self._stop_ev.is_set():
                time.sleep(1.0)


def verify_hybrid_stereo_kws(
    kws,
    stereo_16k: np.ndarray,
    tail_secs: float = HYBRID_CHECK_SECS,
    trail_silence_samples: int = HYBRID_TRAIL_SILENCE_SAMPLES,
) -> tuple[str, float]:
    """Run Stage 2 KWS on ch0 and ch1 independently (avoids comb-filtering)."""
    t0 = time.perf_counter()
    if stereo_16k.size == 0:
        return "", 0.0
    arr = np.asarray(stereo_16k, dtype=np.float32).reshape(-1, 2)
    max_len = int(round(tail_secs * SAMPLE_RATE))
    if arr.shape[0] > max_len:
        arr = arr[-max_len:]
    kw = ""
    for ch in (0, 1):
        sig = arr[:, ch]
        if trail_silence_samples > 0:
            sig = np.concatenate([sig, np.zeros(trail_silence_samples, dtype=np.float32)])
        stream = kws.create_stream()
        stream.accept_waveform(SAMPLE_RATE, sig)
        while kws.is_ready(stream):
            kws.decode_stream(stream)
            res = kws.get_result(stream)
            if res:
                kw = res
                break
        if kw:
            break
    return kw, (time.perf_counter() - t0) * 1000.0


class DualMicWakeWatcher:
    """Manages standalone `deck-wake-dualmic` subprocess and exposes wake events."""

    def __init__(
        self,
        suppress_check: Callable[[], bool] | None = None,
        threshold: float | None = None,
        min_rms: float | None = None,
    ) -> None:
        wake_p = get_live_audio_settings()["params"]["wake"]
        self._suppress_check = suppress_check
        self._suppressed = threading.Event()
        self._stop_ev = threading.Event()
        self._restart_requested = threading.Event()
        self._q: queue.Queue[str] = queue.Queue()
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._threshold = float(wake_p["wake_threshold"] if threshold is None else threshold)
        self._min_rms = float(wake_p["min_rms"] if min_rms is None else min_rms)

    def _build_cmd(self, threshold: float | None = None, min_rms: float | None = None) -> list[str]:
        if threshold is None or min_rms is None:
            with self._lock:
                thr = self._threshold if threshold is None else threshold
                rms = self._min_rms if min_rms is None else min_rms
        else:
            thr = threshold
            rms = min_rms
        return [
            DUALMIC_PYTHON,
            "-u",
            DUALMIC_BIN,
            "--model",
            DUALMIC_MODEL,
            "--source",
            DUALMIC_SOURCE,
            "--threshold",
            f"{thr:.4f}",
            "--patience",
            str(DUALMIC_PATIENCE),
            "--cooldown-ms",
            str(DUALMIC_COOLDOWN_MS),
            "--min-rms",
            f"{rms:.5f}",
        ]

    def update_thresholds(self, threshold: float, min_rms: float) -> bool:
        """Update dualmic threshold/min_rms and restart child only on meaningful change."""
        thr_num = _finite_number(threshold)
        rms_num = _finite_number(min_rms)
        if thr_num is None or rms_num is None or thr_num <= 0.0 or rms_num < 0.0:
            return False
        with self._lock:
            if abs(thr_num - self._threshold) < 1e-4 and abs(rms_num - self._min_rms) < 1e-5:
                return False
            self._threshold = thr_num
            self._min_rms = rms_num
            p = self._proc
            should_restart = p is not None and p.poll() is None
            if should_restart:
                self._restart_requested.set()
        if should_restart and p is not None:
            log.info(
                "[dualmic] thresholds updated (thr=%.4f min_rms=%.5f); restarting detector",
                thr_num,
                rms_num,
            )
            try:
                p.terminate()
            except Exception:
                pass
        return True

    def set_suppressed(self, value: bool) -> None:
        if value:
            self._suppressed.set()
        else:
            self._suppressed.clear()

    def _is_suppressed(self) -> bool:
        if self._suppressed.is_set():
            return True
        if self._suppress_check is not None:
            try:
                return bool(self._suppress_check())
            except Exception:
                return False
        return False

    def drain(self) -> None:
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def poll(self) -> str | None:
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None

    def start(self) -> None:
        threading.Thread(target=self._loop, name="dualmic-watch", daemon=True).start()

    def stop(self) -> None:
        self._stop_ev.set()
        with self._lock:
            p = self._proc
            if p is not None and p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=2)
                except Exception:
                    p.kill()
            self._proc = None

    def _log_stderr(self, stream) -> None:
        try:
            for line in stream:
                line = line.strip()
                if line:
                    log.info("[dualmic] %s", line)
        except Exception:
            pass

    def _loop(self) -> None:
        backoff = 1.0
        while not self._stop_ev.is_set():
            with self._lock:
                thr = self._threshold
                min_rms = self._min_rms
                self._restart_requested.clear()
            cmd = self._build_cmd(threshold=thr, min_rms=min_rms)
            log.info("[init] launching dualmic wake detector: %s", " ".join(cmd))
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
            except Exception as exc:
                log.error("[dualmic] failed to spawn: %s", exc)
                time.sleep(min(5.0, backoff))
                backoff = min(5.0, backoff * 2.0)
                continue
            stale_thresholds = False
            with self._lock:
                self._proc = proc
                if (self._threshold, self._min_rms) != (thr, min_rms):
                    self._restart_requested.set()
                    stale_thresholds = True
            if stale_thresholds:
                log.info("[dualmic] thresholds changed during spawn; restarting detector")
                try:
                    proc.terminate()
                except Exception:
                    pass
            elif proc.stderr is not None:
                threading.Thread(target=self._log_stderr, args=(proc.stderr,), daemon=True).start()
            try:
                if not stale_thresholds:
                    assert proc.stdout is not None
                    for raw in proc.stdout:
                        if self._stop_ev.is_set():
                            break
                        line = raw.strip()
                        if not line.startswith("WAKE"):
                            continue
                        if self._is_suppressed():
                            log.info("[dualmic] ignored wake while suppressed/speaking: %s", line)
                            continue
                        backoff = 1.0
                        self._q.put(line)
            except Exception as exc:
                if not self._stop_ev.is_set():
                    log.warning("[dualmic] stdout read error: %s", exc)
            finally:
                with self._lock:
                    if proc.poll() is None:
                        try:
                            proc.terminate()
                            proc.wait(timeout=2)
                        except Exception:
                            proc.kill()
                    self._proc = None
            if not self._stop_ev.is_set():
                if self._restart_requested.is_set():
                    self._restart_requested.clear()
                    backoff = 1.0
                    continue
                log.warning("[dualmic] exited unexpectedly; restarting in %.1fs", backoff)
                time.sleep(backoff)
                backoff = min(5.0, backoff * 2.0)


# ---------------------------------------------------------------- turn loop
def capture_command(
    mic: Mic,
    events: DaemonEventPoster,
    ack_ev: threading.Event | None = None,
    onset_timeout_secs: float | None = None,
    finish_on_blip_timeout: bool = True,
    smart_turn: SmartTurnAnalyzer | None = None,
) -> tuple[np.ndarray | None, float | None]:
    """Capture command via Path A hysteresis VAD while slicing raw post-AEC audio from Path B."""
    vad_cfg = get_live_vad_config()
    onset_timeout = ONSET_TIMEOUT_SECS if onset_timeout_secs is None else float(onset_timeout_secs)
    speech_rms_threshold = float(vad_cfg["speech_rms_threshold"])
    ring_cap = max(3 * SAMPLE_RATE, int((MAX_UTTERANCE_SECS + 1.0) * SAMPLE_RATE))
    path_b = PathBRingBuffer(ring_cap)
    vad = VadHysteresisStateMachine(
        sample_rate=SAMPLE_RATE,
        frame_samples=CHUNK_SAMPLES,
        start_threshold=float(vad_cfg["start_threshold"]),
        keep_threshold=float(vad_cfg["keep_threshold"]),
        min_speech_ms=float(vad_cfg["min_speech_ms"]),
        hangover_ms=float(vad_cfg["hangover_ms"]),
        max_utterance_s=MAX_UTTERANCE_SECS,
        pre_roll_ms=PRE_ROLL_CHUNKS * CHUNK_SECS * 1000.0,
    )
    noise_floor = speech_rms_threshold * 0.25
    t0 = time.monotonic()
    utterance_range: tuple[int, int] | None = None
    vad_end: float | None = None
    emitted_start = False
    hold_started_at: float | None = None
    last_smart_turn_check: float | None = None
    vad_saw_voice_since_hold = False

    while True:
        arr = mic.read()
        if arr is None:
            return None, None
        chunk_start, chunk_end = path_b.push(arr)
        now = time.monotonic()
        if ack_ev is not None and ack_ev.is_set():
            continue
        prob, noise_floor = compute_path_a_score(
            arr,
            noise_floor,
            threshold_rms=speech_rms_threshold,
        )
        event, span = vad.step(prob, chunk_start, chunk_end)
        if event == "start":
            rms = float(np.sqrt(np.mean(arr * arr)))
            log.info("[vad] speech onset at +%.0fms (rms=%.4f, prob=%.2f)", (now - t0) * 1000, rms, prob)
            events.post("speech_start", source="vad")
            emitted_start = True
        elif event == "blip":
            log.info("[vad] ignored short blip -> continuing listen")
            if now - t0 >= onset_timeout:
                vad_end = time.monotonic()
                log.info("[vad] onset timeout (%.1fs)", onset_timeout)
                break
        elif event == "continue":
            if hold_started_at is not None and prob >= vad.keep_threshold:
                vad_saw_voice_since_hold = True
        elif event == "end" and span is not None:
            if (
                smart_turn is not None
                and smart_turn.available
                and SMART_TURN_MAX_HOLD_SECS > 0.0
                and (span[1] - span[0]) < vad.max_utterance_samples
            ):
                if vad_saw_voice_since_hold:
                    hold_started_at = None
                    last_smart_turn_check = None
                    vad_saw_voice_since_hold = False
                hold_elapsed = 0.0 if hold_started_at is None else now - hold_started_at
                if hold_started_at is not None and hold_elapsed >= SMART_TURN_MAX_HOLD_SECS:
                    log.info(
                        "[smart-turn] max hold (%.1fs) reached -> committing turn",
                        SMART_TURN_MAX_HOLD_SECS,
                    )
                elif last_smart_turn_check is None or (now - last_smart_turn_check) >= SMART_TURN_RECHECK_SECS:
                    result = smart_turn.predict(path_b.slice_range(span[0], span[1]), SAMPLE_RATE)
                    if result is not None:
                        is_complete, prob, elapsed_ms = result
                        if is_complete:
                            log.info(
                                "[smart-turn] complete (p=%.2f, %.0fms) -> committing turn",
                                prob,
                                elapsed_ms,
                            )
                        else:
                            post_now = time.monotonic()
                            if hold_started_at is None:
                                hold_started_at = post_now
                            last_smart_turn_check = post_now
                            hold_elapsed = post_now - hold_started_at
                            log.info(
                                "[smart-turn] incomplete (p=%.2f, %.0fms) -> holding turn (%.1f/%.1fs)",
                                prob,
                                elapsed_ms,
                                hold_elapsed,
                                SMART_TURN_MAX_HOLD_SECS,
                            )
                            vad.reopen_for_hold(span[0])
                            continue
                else:
                    vad.reopen_for_hold(span[0])
                    continue
            vad_end = time.monotonic()
            utterance_range = span
            log.info(
                "[vad] end of sentence (len=%.2fs)",
                (span[1] - span[0]) / SAMPLE_RATE,
            )
            break
        elif event == "idle":
            if now - t0 >= onset_timeout:
                vad_end = time.monotonic()
                log.info("[vad] onset timeout (%.1fs)", onset_timeout)
                break

    if utterance_range is None:
        if emitted_start and finish_on_blip_timeout:
            events.post("finish", source="vad_blip_timeout")
        return np.zeros(0, dtype=np.float32), vad_end
    return path_b.slice_range(utterance_range[0], utterance_range[1]), vad_end


def wait_with_barge_in(
    mic: Mic,
    kws,
    kstream,
    speaker: StreamingSpeaker,
    play_thread: threading.Thread,
    cancel: TurnStreamCancel | None = None,
    *,
    events: DaemonEventPoster | None = None,
    turn_id: str | None = None,
    suspect_chunks: int | None = None,
    confirm_window_secs: float | None = None,
) -> str | None:
    """Monitor mic while speaking with two-stage adaptive barge-in. Returns 'barge_in' if confirmed."""
    t0 = time.monotonic()
    loud_streak = 0
    suspect_since: float | None = None
    preroll: collections.deque[np.ndarray] = collections.deque(maxlen=32)

    def _confirm_barge_in() -> str:
        if preroll and hasattr(mic, "push_preroll"):
            mic.push_preroll(list(preroll))
        if suspect_since is None:
            speaker.pause()
        if cancel is not None:
            cancel.cancel()
        if events is not None:
            snap = speaker.cursor_snapshot()
            events.post_control("playback_cursor", **snap)
            events.post_control(
                "cancel_generation",
                timestamp=time.time(),
                reason="barge_in",
                turn_id=turn_id,
            )
        speaker.stop()
        log.info("[barge-in] confirmed -> stopping TTS")
        return "barge_in"

    while play_thread.is_alive():
        arr = mic.read()
        if arr is None:
            if cancel is not None:
                cancel.cancel()
            speaker.stop()
            speaker.resume()
            return None
        now = time.monotonic()
        if now - t0 < ACK_GUARD_SECS:
            if kws is not None and kstream is not None:
                kws.reset_stream(kstream)
            continue
        barge_cfg = get_live_audio_settings()["params"]["barge_in"]
        if not barge_cfg["enabled"]:
            loud_streak = 0
            preroll.clear()
            if suspect_since is not None:
                speaker.resume()
                suspect_since = None
            if kws is not None and kstream is not None:
                kws.reset_stream(kstream)
            continue
        preroll.append(arr)
        barge_rms = float(barge_cfg["barge_in_rms"])
        barge_chunks = max(1, int(barge_cfg["barge_in_chunks"]))
        eff_suspect = max(
            1,
            min(
                barge_chunks,
                BARGE_IN_SUSPECT_CHUNKS if suspect_chunks is None else int(suspect_chunks),
            ),
        )
        eff_confirm = (
            BARGE_IN_CONFIRM_WINDOW_SECS
            if confirm_window_secs is None
            else float(confirm_window_secs)
        )
        rms = float(np.sqrt(np.mean(arr * arr)))
        if rms >= barge_rms:
            loud_streak += 1
            if loud_streak >= eff_suspect and suspect_since is None:
                suspect_since = now
                speaker.pause()
                if events is not None:
                    events.post_control(
                        "barge_in_suspect",
                        timestamp=time.time(),
                        rms=round(rms, 5),
                        turn_id=turn_id,
                    )
                log.info("[barge-in] suspect (rms=%.4f) -> pausing TTS", rms)
            if loud_streak >= barge_chunks:
                return _confirm_barge_in()
        else:
            loud_streak = 0
            if suspect_since is not None and (now - suspect_since) >= eff_confirm:
                speaker.resume()
                suspect_since = None
                log.info("[barge-in] unconfirmed -> resuming TTS")
        if kws is not None and kstream is not None:
            kstream.accept_waveform(SAMPLE_RATE, arr)
            while kws.is_ready(kstream):
                kws.decode_stream(kstream)
                kw = kws.get_result(kstream)
                if kw:
                    kws.reset_stream(kstream)
                    log.info("[barge-in] wake word '%s' detected -> stopping TTS", kw)
                    return _confirm_barge_in()
    speaker.resume()
    return None


def run_turn(
    mic: Mic,
    kws,
    kstream,
    asr,
    speaker: StreamingSpeaker,
    events: DaemonEventPoster,
    source: str,
    *,
    onset_timeout_secs: float | None = None,
    is_follow_up: bool = False,
    smart_turn: SmartTurnAnalyzer | None = None,
) -> str:
    """Run one voice turn. Returns 'ok', 'barge_in', 'no_reply', 'silence', or 'mic_dead'."""
    t_wake = time.monotonic()
    log.info("[wake] ===== turn start (source=%s) =====", source)
    if not is_follow_up:
        events.post("wake", source=source, keyword=source.split(":", 1)[1] if ":" in source else source)

    is_wake_src = (not is_follow_up) and source.startswith(("kws:", "hybrid:", "dualmic:"))
    if is_wake_src:
        speaker.play_ack_async()

    audio, t_vad_end = capture_command(
        mic,
        events,
        ack_ev=speaker.ack_ev if is_wake_src else None,
        onset_timeout_secs=onset_timeout_secs,
        finish_on_blip_timeout=is_follow_up,
        smart_turn=smart_turn,
    )
    if audio is None or t_vad_end is None:
        return "mic_dead"
    if is_follow_up and audio.size == 0:
        log.info("[follow-up] window timed out quietly")
        return "silence"
    events.post("speech_end", source="vad")

    t_asr_start = time.monotonic()
    text = ""
    asr_src = "none"
    if audio.size:
        audio_proc = preprocess_for_asr(audio, SAMPLE_RATE) if ASR_PREPROCESS else audio
        text, asr_src = transcribe_utterance(asr, audio_proc)
    t_asr_end = time.monotonic()
    log.info(
        "[asr] src=%s %.0fms for %.2fs audio (pre=%d) -> %r",
        asr_src,
        (t_asr_end - t_asr_start) * 1000,
        audio.size / SAMPLE_RATE,
        int(ASR_PREPROCESS),
        text,
    )

    clause_q: queue.Queue[str | None] = queue.Queue()
    if not text or PUNCT_ONLY.match(text):
        if is_follow_up:
            log.info("[follow-up] empty transcript -> returning to idle")
            events.post("finish", source="follow_up_empty")
            return "silence"
        speaker.begin_turn_cursor()
        play_th = speaker.start_stream(clause_q)
        clause_q.put("没听清，请再说一次。")
        clause_q.put(None)
        barge = wait_with_barge_in(mic, kws, kstream, speaker, play_th, events=events)
        if barge == "barge_in":
            events.post("barge_in", source="barge_in", interrupted_text=speaker.interrupted_text())
            return "barge_in"
        events.post("finish", source="asr_empty")
        return "ok"

    cancel = TurnStreamCancel()
    speaker.begin_turn_cursor()
    play_th = speaker.start_stream(clause_q)
    outcome: dict[str, Any] = {"reply": "", "first_tok_ts": None, "err": None}

    def _run_sse() -> None:
        try:
            reply, first_tok_ts, err = stream_daemon_turn(text, clause_q, cancel, source="voice")
            outcome["reply"] = reply
            outcome["first_tok_ts"] = first_tok_ts
            outcome["err"] = err
            if not cancel.cancelled:
                if err:
                    log.error("[daemon] turn failed: %s", err)
                    msg = "抱歉，刚才没连上后台，请再试一次。"
                    events.post("error", source="turn", reason=err, text=msg)
                    clause_q.put(msg)
                elif not reply:
                    log.error("[daemon] turn returned empty reply")
                    msg = "刚才没收到回复，请再说一次。"
                    events.post("error", source="turn", reason="empty reply", text=msg)
                    clause_q.put(msg)
        finally:
            clause_q.put(None)

    sse_th = threading.Thread(target=_run_sse, name="daemon-sse", daemon=True)
    sse_th.start()

    barge = wait_with_barge_in(mic, kws, kstream, speaker, play_th, cancel=cancel, events=events)
    sse_th.join(timeout=1.0 if barge == "barge_in" else 3.0)

    t_tts_first = speaker.first_audio_ts or time.monotonic()
    t_tts_done = speaker.done_ts or time.monotonic()
    t_brain = outcome["first_tok_ts"] or t_tts_first
    log.info(
        "[timing] wake->vad=%.0fms | vad->asr=%.0fms | asr->tok=%.0fms | tok->tts=%.0fms | vad->tts=%.0fms | tts=%.0fms",
        (t_vad_end - t_wake) * 1000,
        (t_asr_end - t_vad_end) * 1000,
        (t_brain - t_asr_end) * 1000,
        (t_tts_first - t_brain) * 1000,
        (t_tts_first - t_vad_end) * 1000,
        (t_tts_done - t_tts_first) * 1000,
    )

    if barge == "barge_in":
        events.post("barge_in", source="barge_in", interrupted_text=speaker.interrupted_text())
        return "barge_in"
    if is_follow_up and is_no_reply(outcome["reply"]):
        log.info("[active-window] [NO_REPLY] -> suppressing TTS")
        events.post("finish", source="no_reply", no_reply=True)
        return "no_reply"
    events.post("finish", source="voice")
    return "ok"


# ---------------------------------------------------------------- main
def main() -> int:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    SPEAK_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d [%(levelname)s] speech: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(STATE_DIR / "pipeline.log")],
    )

    if WAKE_ENGINE not in ("sherpa", "dualmic", "hybrid"):
        log.error("[init] unknown DECK_WAKE_ENGINE=%r", WAKE_ENGINE)
        return 2
    if sherpa_onnx is None:
        log.error("[init] sherpa_onnx is not installed in this Python environment")
        return 2

    events = DaemonEventPoster(API_BASE)
    external_listen_ev = threading.Event()
    wake_watcher_ref: list[DualMicWakeWatcher | None] = [None]

    def _on_audio_settings(cfg: dict[str, Any]) -> None:
        watcher = wake_watcher_ref[0]
        if watcher is not None:
            wake_p = cfg["params"]["wake"]
            watcher.update_thresholds(float(wake_p["wake_threshold"]), float(wake_p["min_rms"]))

    ws_watcher = ExternalStateWsWatcher(
        DAEMON_WS_URL,
        external_listen_ev.set,
        on_audio_settings=_on_audio_settings,
    )
    ws_watcher.start()

    initial_wake = get_live_audio_settings()["params"]["wake"]
    kws = build_kws() if WAKE_ENGINE in ("sherpa", "hybrid") else None
    active_loose_params = (float(initial_wake["loose_score"]), float(initial_wake["loose_threshold"]))
    kws_loose = (
        build_kws_loose(loose_score=active_loose_params[0], loose_threshold=active_loose_params[1])
        if WAKE_ENGINE == "hybrid" and float(initial_wake["bias_prob"]) > 0.0
        else None
    )
    asr = build_asr()
    if TTS_ENGINE == "qwen":
        log.info(
            "[init] TTS engine=%s qwen_url=%s qwen_voice=%s asr_preprocess=%s api=%s",
            TTS_ENGINE,
            TTS_QWEN_URL,
            TTS_QWEN_VOICE,
            ASR_PREPROCESS,
            API_BASE,
        )
    else:
        log.info(
            "[init] TTS engine=%s edge_voice=%s asr_preprocess=%s api=%s",
            TTS_ENGINE,
            TTS_EDGE_VOICE,
            ASR_PREPROCESS,
            API_BASE,
        )
    tts = build_tts()
    ack_pcm = load_ack_pcm(tts)
    speaker = StreamingSpeaker(tts, ack_pcm, events)
    smart_turn = SmartTurnAnalyzer(
        SMART_TURN_MODEL,
        threshold=SMART_TURN_THRESHOLD,
        num_threads=SMART_TURN_THREADS,
        enabled=SMART_TURN_ENABLED,
    )
    log.info(
        "[init] smart-turn available=%s enabled=%s threshold=%.2f max_hold=%.1fs model=%s",
        smart_turn.available,
        SMART_TURN_ENABLED,
        SMART_TURN_THRESHOLD,
        SMART_TURN_MAX_HOLD_SECS,
        SMART_TURN_MODEL,
    )

    wake_watcher: DualMicWakeWatcher | None = None
    if WAKE_ENGINE in ("dualmic", "hybrid"):
        live_wake = get_live_audio_settings()["params"]["wake"]
        wake_watcher = DualMicWakeWatcher(
            suppress_check=lambda: speaker.speaking_ev.is_set() or speaker.ack_ev.is_set(),
            threshold=float(live_wake["wake_threshold"]),
            min_rms=float(live_wake["min_rms"]),
        )
        wake_watcher_ref[0] = wake_watcher
        latest_wake = get_live_audio_settings()["params"]["wake"]
        wake_watcher.update_thresholds(
            float(latest_wake["wake_threshold"]),
            float(latest_wake["min_rms"]),
        )
        wake_watcher.start()

    stereo_ring = (
        StereoRingBuffer(int(round(HYBRID_RING_SECS * SAMPLE_RATE)))
        if WAKE_ENGINE == "hybrid"
        else None
    )
    raw_stereo_th = (
        RawStereoCaptureThread(DUALMIC_SOURCE, stereo_ring)
        if stereo_ring is not None
        else None
    )
    if raw_stereo_th is not None:
        raw_stereo_th.start()

    last_hybrid_miss_log = 0.0
    suppressed_hybrid_misses = 0
    stop_requested = False
    active_mic: list[Mic | None] = [None]

    def _on_signal(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True
        ws_watcher.stop()
        if wake_watcher is not None:
            wake_watcher.stop()
        if raw_stereo_th is not None:
            raw_stereo_th.stop()
        speaker.stop()
        m = active_mic[0]
        if m is not None:
            m.close()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    last_wake = 0.0
    log.info(
        "[init] speech worker ready (wake_engine=%s playback_sink=%s asr_engine=%s)",
        WAKE_ENGINE,
        PLAYBACK_SINK or "default",
        ASR_ENGINE,
    )

    try:
        while not stop_requested:
            mic = Mic()
            mic.open()
            active_mic[0] = mic
            kstream = kws.create_stream() if kws is not None else None
            try:
                while not stop_requested:
                    samples = mic.read()
                    if samples is None:
                        if not stop_requested:
                            log.warning("[mic] pw-record stream ended; reconnecting")
                        break
                    trigger: str | None = None
                    if WAKE_ENGINE == "sherpa" and kws is not None and kstream is not None:
                        kstream.accept_waveform(SAMPLE_RATE, samples)
                        while kws.is_ready(kstream):
                            kws.decode_stream(kstream)
                            kw = kws.get_result(kstream)
                            if kw:
                                kws.reset_stream(kstream)
                                if time.monotonic() - last_wake >= WAKE_COOLDOWN_SECS:
                                    trigger = f"kws:{kw}"
                                    log.info("[wake] keyword detected: %s", kw)
                    elif wake_watcher is not None:
                        evt = wake_watcher.poll()
                        if evt is not None:
                            now_cand = time.monotonic()
                            if (
                                now_cand - last_wake >= WAKE_COOLDOWN_SECS
                                and not speaker.speaking_ev.is_set()
                                and not speaker.ack_ev.is_set()
                            ):
                                if WAKE_ENGINE == "hybrid" and kws is not None and stereo_ring is not None:
                                    wake_p = get_live_audio_settings()["params"]["wake"]
                                    want_loose = (float(wake_p["loose_score"]), float(wake_p["loose_threshold"]))
                                    if float(wake_p["bias_prob"]) > 0.0 and (
                                        kws_loose is None
                                        or abs(want_loose[0] - active_loose_params[0]) > 1e-3
                                        or abs(want_loose[1] - active_loose_params[1]) > 1e-4
                                    ):
                                        try:
                                            kws_loose = build_kws_loose(
                                                loose_score=want_loose[0],
                                                loose_threshold=want_loose[1],
                                            )
                                            active_loose_params = want_loose
                                        except Exception as exc:
                                            log.warning("[wake] failed to rebuild loose KWS tier: %s", exc)
                                            active_loose_params = want_loose
                                    prob = parse_dualmic_prob(evt)
                                    tier = select_hybrid_tier(
                                        prob,
                                        bias_prob=float(wake_p["bias_prob"]),
                                        auto_trigger_prob=DUALMIC_AUTO_TRIGGER_PROB,
                                        has_loose=kws_loose is not None,
                                    )
                                    if tier == "auto":
                                        suppressed_hybrid_misses = 0
                                        trigger = f"dualmic:{prob:.2f}"
                                        log.info(
                                            "[hybrid] candidate prob=%.3f tier=auto -> HIT (bypass sherpa)",
                                            prob,
                                        )
                                    else:
                                        verifier = kws_loose if tier == "loose" else kws
                                        kw, elapsed_ms = verify_hybrid_stereo_kws(
                                            verifier, stereo_ring.snapshot()
                                        )
                                        rechecked = False
                                        if not kw:
                                            deadline = time.monotonic() + HYBRID_RECHECK_DELAY_SECS
                                            while time.monotonic() < deadline:
                                                if mic.read() is None:
                                                    break
                                            kw2, ms2 = verify_hybrid_stereo_kws(
                                                verifier, stereo_ring.snapshot()
                                            )
                                            kw = kw2
                                            elapsed_ms += ms2
                                            rechecked = True
                                        tag = f"{kw!r}" if kw else "miss"
                                        rc_note = " recheck" if rechecked else ""
                                        if kw:
                                            suppressed_hybrid_misses = 0
                                            trigger = f"hybrid:{kw}"
                                            log.info(
                                                "[hybrid] candidate prob=%.3f tier=%s -> sherpa=%s (%.1fms%s) HIT",
                                                prob,
                                                tier,
                                                tag,
                                                elapsed_ms,
                                                rc_note,
                                            )
                                        elif now_cand - last_hybrid_miss_log >= HYBRID_MISS_LOG_MIN_INTERVAL:
                                            extra = (
                                                f" [+{suppressed_hybrid_misses} suppressed]"
                                                if suppressed_hybrid_misses
                                                else ""
                                            )
                                            suppressed_hybrid_misses = 0
                                            last_hybrid_miss_log = now_cand
                                            log.info(
                                                "[hybrid] candidate prob=%.3f tier=%s -> sherpa=%s (%.1fms%s)%s",
                                                prob,
                                                tier,
                                                tag,
                                                elapsed_ms,
                                                rc_note,
                                                extra,
                                            )
                                        else:
                                            suppressed_hybrid_misses += 1
                                else:
                                    trigger = "dualmic:花花"
                                    log.info("[wake] dualmic trigger: %s", evt)

                    if trigger is None and external_listen_ev.is_set():
                        external_listen_ev.clear()
                        trigger = "tap/api"

                    if trigger:
                        src = trigger
                        res = "ok"
                        ws_watcher.set_in_turn(True)
                        if wake_watcher is not None:
                            wake_watcher.set_suppressed(True)
                            wake_watcher.drain()
                        try:
                            is_follow_up = False
                            follow_up_timeout: float | None = None
                            follow_up_deadline: float | None = None
                            while not stop_requested:
                                res = run_turn(
                                    mic,
                                    kws,
                                    kstream,
                                    asr,
                                    speaker,
                                    events,
                                    src,
                                    onset_timeout_secs=follow_up_timeout,
                                    is_follow_up=is_follow_up,
                                    smart_turn=smart_turn,
                                )
                                if res == "barge_in":
                                    src = "barge_in"
                                    is_follow_up = False
                                    follow_up_timeout = None
                                    follow_up_deadline = None
                                    continue
                                if res == "ok":
                                    follow_up_secs = int(
                                        get_live_audio_settings()["params"]["follow_up_window_secs"]
                                    )
                                    if follow_up_secs > 0 and not stop_requested:
                                        log.info(
                                            "[follow-up] listening for %ds without wake word",
                                            follow_up_secs,
                                        )
                                        src = "follow_up"
                                        is_follow_up = True
                                        follow_up_timeout = float(follow_up_secs)
                                        follow_up_deadline = time.monotonic() + follow_up_timeout
                                        continue
                                if res == "no_reply" and is_follow_up and not stop_requested:
                                    remaining = (
                                        (follow_up_deadline - time.monotonic())
                                        if follow_up_deadline is not None
                                        else 0.0
                                    )
                                    if remaining > 0.0:
                                        follow_up_timeout = remaining
                                        continue
                                    events.post_control(
                                        "window_timeout",
                                        timestamp=time.time(),
                                        turn_id=None,
                                    )
                                    break
                                if res == "silence" and is_follow_up:
                                    events.post_control(
                                        "window_timeout",
                                        timestamp=time.time(),
                                        turn_id=None,
                                    )
                                break
                        finally:
                            external_listen_ev.clear()
                            ws_watcher.set_in_turn(False)
                            if wake_watcher is not None:
                                wake_watcher.drain()
                                wake_watcher.set_suppressed(False)
                        if res == "mic_dead":
                            events.post("finish", source="mic_dead")
                            break
                        last_wake = time.monotonic()
                        if kws is not None and kstream is not None:
                            kws.reset_stream(kstream)
            finally:
                active_mic[0] = None
                speaker.stop()
                mic.close()
            if not stop_requested:
                time.sleep(1.5)
    finally:
        ws_watcher.stop()
        if wake_watcher is not None:
            wake_watcher.stop()
        if raw_stereo_th is not None:
            raw_stereo_th.stop()
        speaker.stop()
        events.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
