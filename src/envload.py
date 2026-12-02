# -*- coding: utf-8 -*-
"""Minimal .env loader (no external dependency). Values are never printed."""
import os
from pathlib import Path

from config import ENV_FILES


def load_env(verbose=False):
    loaded = []
    for path in ENV_FILES:
        try:
            if not Path(path).exists():
                continue
        except OSError:
            continue
        try:
            with open(path, "r", encoding="utf-8-sig") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, val = line.partition("=")
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    if not key:
                        continue
                    if key not in os.environ:
                        os.environ[key] = val
                        loaded.append(key)
        except Exception:
            continue
    if verbose and loaded:
        print("[env] loaded %d vars from %s" % (len(loaded), ", ".join(str(p) for p in ENV_FILES)))
    return loaded


def has_key(name):
    v = os.environ.get(name, "")
    return bool(v and len(v.strip()) > 10)
