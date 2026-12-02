# -*- coding: utf-8 -*-
"""Central configuration for VRAM-Serial Video Distiller.

Loads settings with precedence: environment variables > .env > config.yaml > defaults.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROMPT_DIR = BASE_DIR / "prompts"
STATE_DIR = BASE_DIR / "state"
REPORT_DIR = BASE_DIR / "reports"
LOG_DIR = BASE_DIR / "logs"
TRANSCRIPT_DIR = STATE_DIR / "transcripts"
FRAME_DIR = STATE_DIR / "frames"
INDEX_FILE = STATE_DIR / "processed_index.json"

ENV_FILES = [BASE_DIR / ".env"]
CONFIG_YAML = Path(os.environ.get("DISTILLER_CONFIG", str(BASE_DIR / "config.yaml")))


def _load_env_files():
    """Populate os.environ from .env BEFORE any constant below is evaluated."""
    for path in ENV_FILES:
        try:
            if not path.exists():
                continue
            with open(path, "r", encoding="utf-8-sig") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, val = line.partition("=")
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = val
        except Exception:
            continue


def _load_yaml_config():
    """Optionally load config.yaml if PyYAML is installed."""
    if not CONFIG_YAML.exists():
        return {}
    try:
        import yaml  # type: ignore
        with open(CONFIG_YAML, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


_load_env_files()
_YAML = _load_yaml_config()
_PATHS_CFG = _YAML.get("paths", {}) if isinstance(_YAML.get("paths"), dict) else {}
_MODELS_CFG = _YAML.get("models", {}) if isinstance(_YAML.get("models"), dict) else {}
_ROUTING_CFG = _YAML.get("routing", {}) if isinstance(_YAML.get("routing"), dict) else {}

VIDEO_ROOT = Path(os.environ.get(
    "DISTILLER_VIDEO_ROOT",
    str(_PATHS_CFG.get("video_root", BASE_DIR / "input_videos")),
))

CATEGORY_DIRS = {
    "knowledge": "01_knowledge",
    "psychology": "02_psychology",
    "growth": "03_growth",
    "visual": "04_visual_art",
}
FOLDER_TO_CATEGORY = {v: k for k, v in CATEGORY_DIRS.items()}
CONTENT_CATEGORIES = ("knowledge", "psychology", "growth")

VIDEO_EXTS = {".mp4", ".mov", ".mkv"}

DRIVE_KB = Path(os.environ.get(
    "DISTILLER_OUTPUT_DIR",
    str(_PATHS_CFG.get("output_dir", BASE_DIR / "output")),
))
SYNC_FALLBACK = Path(os.environ.get(
    "DISTILLER_SYNC_DIR",
    str(_PATHS_CFG.get("sync_mirror_dir", BASE_DIR / "output_sync")),
))

OWNER_NAME = os.environ.get("DISTILLER_OWNER", str(_YAML.get("owner", "creator")))
SOURCE_TAG = os.environ.get("DISTILLER_SOURCE", str(_YAML.get("source", "local-gpu")))

# Routing thresholds (chars per second of meaningful speech)
DENSITY_CONTENT = float(os.environ.get("DENSITY_CONTENT", str(_ROUTING_CFG.get("density_content", "1.5"))))
DENSITY_VISUAL = float(os.environ.get("DENSITY_VISUAL", str(_ROUTING_CFG.get("density_visual", "0.5"))))
MIN_SPEECH_CHARS = int(os.environ.get("MIN_SPEECH_CHARS", str(_ROUTING_CFG.get("min_speech_chars", "30"))))

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", str(_MODELS_CFG.get("whisper_model", "auto")))
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", str(_MODELS_CFG.get("whisper_device", "cuda")))
WHISPER_COMPUTE = os.environ.get("WHISPER_COMPUTE", str(_MODELS_CFG.get("whisper_compute", "float16")))
WHISPER_LANG = os.environ.get("WHISPER_LANG", str(_MODELS_CFG.get("whisper_lang", "zh")))

VISION_TIMEOUT = int(os.environ.get("VISION_TIMEOUT", "180"))
TEXT_TIMEOUT = int(os.environ.get("TEXT_TIMEOUT", "120"))
MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "3"))


def output_root():
    """Return (path, mode). Prefer primary output dir; fall back to sync mirror."""
    try:
        if DRIVE_KB.exists():
            return DRIVE_KB, "primary"
    except OSError:
        pass
    DRIVE_KB.mkdir(parents=True, exist_ok=True)
    return DRIVE_KB, "primary"


def ensure_dirs():
    for d in (PROMPT_DIR, STATE_DIR, REPORT_DIR, LOG_DIR, TRANSCRIPT_DIR, FRAME_DIR):
        d.mkdir(parents=True, exist_ok=True)
    root, _ = output_root()
    for sub in ("video_breakdowns", "copywriting_snippets", "prompts_and_genes"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root
