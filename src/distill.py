# -*- coding: utf-8 -*-
"""Prompt assembly, strict schema validation, anti-fluff post-processing."""
import re
from pathlib import Path

import config
import llm
from utils import log, speech_chars

CATEGORIES = ("knowledge", "psychology", "growth")
TAXONOMY = ("cyber-realism", "eastern-wuxia", "minimalist-editorial", "dark-scifi",
            "cinematic-landscape", "motion-graphics", "other")
FORMS = ("口播", "动画", "录屏", "其他")
BAD_PREFIX = re.compile(r"^(作者认为|作者指出|视频讲述了?|视频讲到|告诉我们要?|本视频|这个视频|该视频)[，,：:\s]*")


def prompt(name):
    return (config.PROMPT_DIR / name).read_text(encoding="utf-8")


def _clamp_score(v):
    try:
        s = int(round(float(v)))
    except Exception:
        return 0
    return max(1, min(5, s))


def _clean_thesis(v):
    v = (v or "").strip()
    v = BAD_PREFIX.sub("", v)
    v = v.strip(' 　"“”\'')
    if len(v) > 40:
        v = v[:40].rstrip("，,。；; ")
    return v


def _clean_text(v, limit=200):
    v = re.sub(r"\s+", " ", (v or "")).strip()
    return v[:limit]


def _norm_category(v, fallback):
    v = (v or "").strip().lower()
    return v if v in CATEGORIES else fallback


def distill_text(transcript, meta, folder_cat):
    system = prompt("track_a_system.md")
    user = (
        "视频时长：%.1f 秒；有效字数：%d；所属分类线索：%s。\n"
        "逐字稿（带时间戳分段，仅用于理解，不要复述）：\n%s"
        % (meta.get("duration", 0), transcript.get("chars", 0),
           folder_cat or "未知",
           "\n".join("[%.1fs] %s" % (s["start"], s["text"]) for s in transcript.get("segments", [])[:400]))
    )
    data, provider = llm.complete_json(system, user, max_tokens=1200)
    fallback = folder_cat if folder_cat in CATEGORIES else "knowledge"
    out = {
        "category": _norm_category(data.get("category"), fallback),
        "hook_verbatim": _clean_text(data.get("hook_verbatim"), 120),
        "named_framework": _clean_text(data.get("named_framework"), 60) or "None",
        "core_thesis": _clean_thesis(data.get("core_thesis")),
        "transferable_angle": _clean_text(data.get("transferable_angle"), 160),
        "quality_score": _clamp_score(data.get("quality_score")),
    }
    if out["named_framework"].lower() in ("null", "none", "无", "n/a"):
        out["named_framework"] = "None"
    return out, provider


def tag_presentation(video_path, duration, md5):
    if not llm.vision_available():
        return {"presentation_form": "未知", "form_confidence": 0.0, "form_provider": "none"}
    from frames import build_first_last
    out_path = config.FRAME_DIR / ("%s_ends.jpg" % md5)
    if not out_path.exists():
        build_first_last(video_path, duration, out_path)
    if not out_path.exists():
        return {"presentation_form": "未知", "form_confidence": 0.0, "form_provider": "none"}
    try:
        data, provider = llm.vision_json(prompt("track_a_frames_system.md"),
                                         "判断这条视频的画面呈现形式。", out_path, max_tokens=128)
        form = data.get("presentation_form", "其他")
        if form not in FORMS:
            form = "其他"
        conf = data.get("confidence", 0.0)
        try:
            conf = max(0.0, min(1.0, float(conf)))
        except Exception:
            conf = 0.0
        return {"presentation_form": form, "form_confidence": round(conf, 2), "form_provider": provider}
    except Exception as exc:
        log("presentation tagging failed: %s" % exc, "WARN")
        return {"presentation_form": "未知", "form_confidence": 0.0, "form_provider": "failed"}


def distill_visual(video_path, duration, md5, meta):
    if not llm.vision_available():
        raise RuntimeError("no vision provider configured")
    from frames import build_sheet
    sheet = config.FRAME_DIR / ("%s_sheet.jpg" % md5)
    if not sheet.exists():
        count = 9 if duration >= 15 else (6 if duration >= 6 else 6)
        build_sheet(video_path, duration, sheet, count=count)
    if not sheet.exists():
        raise RuntimeError("contact sheet build failed")
    user = ("视频时长 %.1f 秒，分辨率 %s。按提示词做视觉逆向。"
            % (duration, meta.get("resolution", "")))
    data, provider = llm.vision_json(prompt("track_b_vision_system.md"), user, sheet, max_tokens=900)
    tax = (data.get("visual_taxonomy") or "other").strip().lower()
    if tax not in TAXONOMY:
        tax = "other"
    out = {
        "visual_taxonomy": tax,
        "lighting_and_palette": _clean_text(data.get("lighting_and_palette"), 60),
        "camera_motion": _clean_text(data.get("camera_motion"), 60),
        "reusable_prompt": _clean_text(data.get("reusable_prompt"), 900),
        "visual_score": _clamp_score(data.get("quality_score")),
    }
    return out, provider
