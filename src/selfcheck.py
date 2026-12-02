# -*- coding: utf-8 -*-
"""Phase-1 environment + API connectivity self check. Never prints secrets."""
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import config
from utils import atomic_write_json, log

try:
    from envload import load_env
except Exception:
    load_env = lambda verbose=False: []


def _first_line(cmd):
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=30, text=True, encoding="utf-8", errors="replace")
        out = (proc.stdout or "").strip().splitlines()
        return out[0] if out else ""
    except Exception as exc:
        return "ERROR: %s" % exc.__class__.__name__


def check_libs():
    result = {}
    result["python"] = platform.python_version() + " (" + platform.architecture()[0] + ")"
    result["ffmpeg"] = _first_line(["ffmpeg", "-version"])
    result["ffprobe"] = _first_line(["ffprobe", "-version"])
    try:
        import faster_whisper
        import importlib.metadata as md
        result["faster_whisper"] = md.version("faster-whisper")
    except Exception as exc:
        result["faster_whisper"] = "MISSING (%s)" % exc.__class__.__name__
    try:
        import ctranslate2
        result["ctranslate2"] = ctranslate2.__version__
        try:
            types = sorted(ctranslate2.get_supported_compute_types("cuda"))
            result["cuda_compute_types"] = types
        except Exception as exc:
            result["cuda_compute_types"] = "unavailable (%s)" % exc.__class__.__name__
    except Exception as exc:
        result["ctranslate2"] = "MISSING (%s)" % exc.__class__.__name__
    try:
        import PIL
        result["pillow"] = PIL.__version__
    except Exception as exc:
        result["pillow"] = "MISSING"
    try:
        import torch
        result["torch"] = torch.__version__
        result["torch_cuda"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            result["gpu"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        result["torch"] = "MISSING (%s)" % exc.__class__.__name__
    return result


def check_keys():
    import llm
    report = {
        "DEEPSEEK_API_KEY": "YES" if llm.deepseek_key() else "NO",
        "GEMINI_API_KEY / GOOGLE_API_KEY": "YES" if llm.gemini_key() else "NO",
        "ARK_API_KEY": "YES" if llm.ark_key() else "NO",
        "ARK_VISION_MODEL": "YES" if os.environ.get("ARK_VISION_MODEL", "").strip() else "NO",
    }
    report["text_provider_ready"] = "YES" if llm.text_available() else "NO"
    report["vision_provider_ready"] = "YES" if llm.vision_available() else "NO"
    return report



def check_endpoints():
    """Credential-free reachability check: 401/403 proves the endpoint is live."""
    import json as _json
    import urllib.error
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    targets = {
        "deepseek": ("https://api.deepseek.com/chat/completions",
                     {"model": "deepseek-chat", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}),
        "gemini": ("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                   {"contents": [{"parts": [{"text": "ping"}]}]}),
        "ark": ("https://ark.cn-beijing.volces.com/api/v3/chat/completions",
                {"model": "ping", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}),
    }
    out = {}
    for name, (url, payload) in targets.items():
        try:
            req = urllib.request.Request(url, data=_json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with opener.open(req, timeout=20) as resp:
                out[name] = "HTTP %d (reachable)" % resp.status
        except urllib.error.HTTPError as exc:
            out[name] = "HTTP %d (reachable, needs credential)" % exc.code
        except Exception as exc:
            out[name] = "UNREACHABLE (%s)" % exc.__class__.__name__
    return out


def check_paths():
    out_root, mode = config.output_root()
    dirs = {
        "video_root": config.VIDEO_ROOT.exists(),
        "output_root": out_root.exists(),
        "output_mode": mode,
    }
    for key, name in config.CATEGORY_DIRS.items():
        dirs["category_" + key] = (config.VIDEO_ROOT / name).exists()
    probe = out_root / "video_breakdowns" / ("_write_test_%d.tmp" % os.getpid())
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        dirs["write_test"] = True
    except Exception:
        dirs["write_test"] = False
    # empty .env notice (existence only)
    dirs["env_file"] = [str(p) for p in config.ENV_FILES if Path(p).exists()]
    return dirs


def ensure_category_dirs():
    created = []
    for name in config.CATEGORY_DIRS.values():
        target = config.VIDEO_ROOT / name
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            created.append(str(target))
    return created


def run(probe_api=True, quiet=False):
    load_env(verbose=False)
    config.ensure_dirs()
    report = {
        "checked_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "libs": check_libs(),
        "keys": check_keys(),
        "paths": check_paths(),
        "api": {},
        "endpoints": check_endpoints(),
    }
    if probe_api:
        try:
            import llm
            if llm.text_available():
                report["api"]["text"] = llm.ping_text()
            else:
                report["api"]["text"] = "SKIPPED (no text key)"
            if llm.vision_available():
                report["api"]["vision"] = llm.ping_vision()
            else:
                report["api"]["vision"] = "SKIPPED (no vision key)"
        except Exception as exc:
            report["api"]["error"] = "%s: %s" % (exc.__class__.__name__, str(exc)[:200])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = config.REPORT_DIR / ("selfcheck_%s.json" % stamp)
    atomic_write_json(out, report)
    if not quiet:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print("\n[report] %s" % out)
    return report, out


if __name__ == "__main__":
    run(probe_api=("--no-api" not in sys.argv))
