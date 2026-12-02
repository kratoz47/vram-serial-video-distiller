# -*- coding: utf-8 -*-
"""Shared helpers: logging, subprocess, atomic json, text metrics."""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

SUBFLAGS = 0
if os.name == "nt":
    SUBFLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def now_iso():
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log(msg, level="INFO"):
    line = "[%s] %s %s" % (datetime.now().strftime("%H:%M:%S"), level, msg)
    try:
        print(line)
    except UnicodeEncodeError:
        print(line.encode("ascii", "replace").decode("ascii"))
    sys.stdout.flush()


def run_cmd(args, timeout=300, check=True, text_mode=True):
    kwargs = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
                  creationflags=SUBFLAGS)
    if text_mode:
        kwargs.update(text=True, encoding="utf-8", errors="replace")
    proc = subprocess.run(args, **kwargs)
    if check and proc.returncode != 0:
        err = (proc.stderr or "")[-800:]
        raise RuntimeError("command failed (%s): %s" % (proc.returncode, err))
    return proc


def atomic_write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, str(path))
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default if default is not None else {}


def speech_chars(text):
    """Meaningful Chinese characters + English words."""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text or ""))
    latin = len(re.findall(r"[A-Za-z]+", text or ""))
    return cjk + latin


def human_duration(sec):
    sec = float(sec or 0)
    return "%d:%02d" % (int(sec // 60), int(sec % 60))


def safe_name(name, limit=60):
    name = re.sub(r'[\\/:*?"<>|\r\n]+', "_", name).strip(" .")
    return name[:limit] or "untitled"


def retry(func, attempts=3, base_delay=2.0, label=""):
    last = None
    for i in range(attempts):
        try:
            return func()
        except Exception as exc:
            last = exc
            log("retry %d/%d %s: %s" % (i + 1, attempts, label, exc.__class__.__name__), "WARN")
            time.sleep(base_delay * (2 ** i))
    raise last
