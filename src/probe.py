# -*- coding: utf-8 -*-
"""ffprobe metadata + streaming MD5."""
import hashlib
import json
import os
from pathlib import Path

from utils import run_cmd, log


def ffprobe_json(path):
    proc = run_cmd(["ffprobe", "-v", "error", "-print_format", "json",
                    "-show_format", "-show_streams", str(path)], timeout=120)
    return json.loads(proc.stdout or "{}")


def probe_video(path):
    path = Path(path)
    info = ffprobe_json(path)
    fmt = info.get("format", {}) or {}
    streams = info.get("streams", []) or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(fmt.get("duration") or (v or {}).get("duration") or 0)
    width = int((v or {}).get("width") or 0)
    height = int((v or {}).get("height") or 0)
    fps = 0.0
    try:
        num, _, den = ((v or {}).get("r_frame_rate") or "0/1").partition("/")
        fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    except Exception:
        fps = 0.0
    aspect = "0:0"
    if width and height:
        from math import gcd
        g = gcd(width, height) or 1
        aspect = "%d:%d" % (width // g, height // g)
    return {
        "duration": round(duration, 3),
        "width": width,
        "height": height,
        "resolution": "%dx%d" % (width, height) if width else "",
        "aspect": aspect,
        "fps": round(fps, 3),
        "has_audio": bool(a),
        "audio_codec": (a or {}).get("codec_name", ""),
        "audio_channels": int((a or {}).get("channels") or 0),
        "video_codec": (v or {}).get("codec_name", ""),
        "size_bytes": int(fmt.get("size") or path.stat().st_size),
        "bit_rate": int(fmt.get("bit_rate") or 0),
    }


def md5_file(path, chunk=4 * 1024 * 1024, fast_mb=0):
    """Full MD5; if fast_mb>0 use head+tail sampling for very large files."""
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.md5()
    if fast_mb and size > fast_mb * 1024 * 1024:
        step = max(1, int(fast_mb * 1024 * 1024))
        with open(path, "rb") as fh:
            h.update(fh.read(step))
            fh.seek(-step, os.SEEK_END)
            h.update(fh.read(step))
        return "fast-" + h.hexdigest(), size
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest(), size


def scan_videos(root):
    root = Path(root)
    found = []
    if not root.exists():
        return found
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".mkv"):
            found.append(p)
    return found


def folder_category(path, root):
    """Return category name if the file sits inside one of the 4 locked dirs."""
    try:
        rel = Path(path).relative_to(root)
    except Exception:
        return None
    if len(rel.parts) >= 2:
        from config import FOLDER_TO_CATEGORY
        return FOLDER_TO_CATEGORY.get(rel.parts[0])
    return None
