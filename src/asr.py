# -*- coding: utf-8 -*-
"""Local speech-to-text with faster-whisper (CUDA), timestamped segments."""
import json
import os
from pathlib import Path

import config
from utils import log, read_json, atomic_write_json, speech_chars

_MODEL = None
_MODEL_KEY = None


def _cached_models():
    hub = Path(os.path.expanduser("~/.cache/huggingface/hub"))
    names = []
    if hub.is_dir():
        for p in hub.glob("models--Systran--faster-whisper-*"):
            names.append(p.name.replace("models--Systran--faster-whisper-", ""))
    return names


def resolve_model():
    want = (config.WHISPER_MODEL or "auto").strip()
    if want and want.lower() != "auto":
        return want
    cached = set(_cached_models())
    for cand in ("large-v3", "large-v2", "medium", "small", "base"):
        if cand in cached:
            return cand
    return "medium"


def _load_model():
    global _MODEL, _MODEL_KEY
    name = resolve_model()
    key = (name, config.WHISPER_DEVICE, config.WHISPER_COMPUTE)
    if _MODEL is not None and _MODEL_KEY == key:
        return _MODEL
    from faster_whisper import WhisperModel
    attempts = [
        (config.WHISPER_DEVICE, config.WHISPER_COMPUTE),
        ("cuda", "int8_float16"),
        ("cpu", "int8"),
    ]
    last = None
    for device, compute in attempts:
        try:
            log("loading whisper model=%s device=%s compute=%s" % (name, device, compute))
            _MODEL = WhisperModel(name, device=device, compute_type=compute)
            _MODEL_KEY = key
            return _MODEL
        except Exception as exc:
            last = exc
            log("whisper load failed on %s/%s: %s" % (device, compute, exc.__class__.__name__), "WARN")
    raise RuntimeError("cannot load faster-whisper model: %s" % last)


def unload_model():
    global _MODEL, _MODEL_KEY
    _MODEL = None
    _MODEL_KEY = None
    try:
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def transcribe(video_path, md5, duration):
    cache = config.TRANSCRIPT_DIR / ("%s.json" % md5)
    cached = read_json(cache, None)
    if cached and cached.get("text"):
        return cached
    model = _load_model()
    log("transcribing %s" % Path(video_path).name)
    segments, info = model.transcribe(
        str(video_path),
        language=config.WHISPER_LANG,
        beam_size=5,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=False,
    )
    rows = []
    parts = []
    for seg in segments:
        txt = (seg.text or "").strip()
        if not txt:
            continue
        rows.append({"start": round(float(seg.start), 2), "end": round(float(seg.end), 2), "text": txt})
        parts.append(txt)
    text = "".join(parts) if config.WHISPER_LANG == "zh" else " ".join(parts)
    chars = speech_chars(text)
    total = float(duration or getattr(info, "duration", 0) or 0)
    density = (chars / total) if total > 0 else 0.0
    data = {
        "language": getattr(info, "language", config.WHISPER_LANG),
        "duration": round(total, 3),
        "chars": chars,
        "density": round(density, 3),
        "text": text,
        "segments": rows,
    }
    atomic_write_json(cache, data)
    return data
