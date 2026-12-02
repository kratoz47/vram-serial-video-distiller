# -*- coding: utf-8 -*-
"""Douyin distiller: two-stage pipeline (ASR -> local VLM), Windows native.

Stage 1 (asr): probe + md5 + faster-whisper transcription, cache to disk, free VRAM.
Stage 2 (vl) : text distillation (DeepSeek) + local Qwen2.5-VL for B/hybrid frames.

Usage:
  python pipeline.py --stage asr --all
  python pipeline.py --stage vl --all
  python pipeline.py --all            # both stages, serial
  python pipeline.py --pilot 10       # limit each stage
"""
import argparse
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import config
import ledger
from envload import load_env
from utils import atomic_write_json, log, read_json

SKIP_STATUSES = ("done", "skipped", "duplicate", "asr_ready")


def load_index():
    idx = read_json(config.INDEX_FILE, {})
    if not isinstance(idx, dict) or idx.get("version") != 1:
        idx = {"version": 1, "items": {}, "md5": {}}
    idx.setdefault("items", {})
    idx.setdefault("md5", {})
    return idx


def save_index(idx):
    atomic_write_json(config.INDEX_FILE, idx)


def win_pointer(path):
    return "win://" + str(Path(path)).replace("\\", "/")


def transcript_cache(md5):
    p = config.TRANSCRIPT_DIR / ("%s.json" % md5)
    return read_json(p, None)


def route(file_path, folder_cat, meta, transcript):
    if folder_cat in config.CONTENT_CATEGORIES:
        if not meta["has_audio"]:
            return "needs_manual_check", "content folder but no audio stream"
        return "A", "locked by folder:%s" % folder_cat
    if folder_cat == "visual":
        return "B", "locked by folder:visual"
    if not meta["has_audio"]:
        return "B", "root + no audio"
    density = transcript.get("density", 0.0)
    chars = transcript.get("chars", 0)
    if density >= config.DENSITY_CONTENT and chars >= config.MIN_SPEECH_CHARS:
        return "A", "density %.2f >= %.2f" % (density, config.DENSITY_CONTENT)
    if density < config.DENSITY_VISUAL:
        return "B", "density %.2f < %.2f" % (density, config.DENSITY_VISUAL)
    return "hybrid", "density %.2f in hybrid band" % density


def base_item(path, meta, md5):
    return {
        "export_date": ledger.today(),
        "file_name": Path(path).name,
        "win_path": win_pointer(path),
        "status": "",
        "track": "",
        "folder_category": "",
        "category": "",
        "duration_sec": "%.2f" % meta["duration"],
        "resolution": meta["resolution"],
        "aspect_ratio": meta["aspect"],
        "has_audio": "YES" if meta["has_audio"] else "NO",
        "md5": md5,
        "speech_chars": "",
        "speech_density": "",
        "presentation_form": "",
        "hook_verbatim": "",
        "named_framework": "",
        "core_thesis": "",
        "transferable_angle": "",
        "visual_taxonomy": "",
        "lighting_and_palette": "",
        "camera_motion": "",
        "reusable_prompt": "",
        "text_from_vision": "",
        "quality_score": "",
        "text_model": "",
        "vision_model": "",
        "note": "",
        "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "abs_path": str(path),
    }


def _state_meta(it):
    return {
        "duration": float(it.get("duration") or 0),
        "resolution": it.get("resolution", ""),
        "aspect": it.get("aspect", ""),
        "has_audio": it.get("has_audio") == "YES",
    }


def stage_asr(limit=0, force=False, fast_hash=False):
    from probe import scan_videos, probe_video, md5_file, folder_category
    from asr import transcribe
    idx = load_index()
    videos = scan_videos(config.VIDEO_ROOT)
    log("[asr] scan %d files" % len(videos))
    done = 0
    for path in videos:
        if limit and done >= limit:
            break
        key = str(path).lower()
        prev = idx["items"].get(key)
        if not force and prev and prev.get("status") in SKIP_STATUSES:
            continue
        try:
            meta = probe_video(path)
            md5, size = md5_file(path, fast_mb=(8 if fast_hash else 0))
            owner = idx["md5"].get(md5)
            if owner and Path(owner).resolve() != path.resolve():
                log("[asr] duplicate: %s" % path.name, "WARN")
                idx["items"][key] = {"md5": md5, "status": "duplicate", "track": "-",
                                     "note": "same md5 as " + win_pointer(owner),
                                     "abs_path": str(path), "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
                save_index(idx)
                continue
            transcript = transcribe(path, md5, meta["duration"]) if meta["has_audio"] else {}
            folder_cat = folder_category(path, config.VIDEO_ROOT)
            track, reason = route(path, folder_cat, meta, transcript)
            status = "needs_manual_check" if track == "needs_manual_check" else "asr_ready"
            idx["items"][key] = {
                "md5": md5, "status": status, "track": track, "category": "",
                "quality_score": "", "processed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "abs_path": str(path), "size": size, "folder_category": folder_cat or "",
                "duration": meta["duration"], "resolution": meta["resolution"], "aspect": meta["aspect"],
                "has_audio": "YES" if meta["has_audio"] else "NO",
                "chars": transcript.get("chars", 0), "density": round(transcript.get("density", 0.0), 3),
                "note": reason,
            }
            idx["md5"].setdefault(md5, str(path))
            save_index(idx)
            done += 1
            log("[asr] %s -> %s (%s, %d chars, %.2f c/s)" % (path.name, status, track,
                                                              transcript.get("chars", 0), transcript.get("density", 0.0)))
        except Exception as exc:
            log("[asr] failed %s: %s" % (path.name, exc.__class__.__name__), "ERROR")
    try:
        from asr import unload_model
        unload_model()
    except Exception:
        pass
    log("[asr] stage done, processed=%d" % done)


def stage_vl(limit=0, force=False):
    import distill
    import local_vlm
    idx = load_index()
    todo = []
    for key, it in idx["items"].items():
        st = it.get("status")
        if st == "asr_ready":
            todo.append((key, it))
        elif st == "needs_manual_check" and it.get("track") in ("B", "hybrid"):
            todo.append((key, it))
        elif force and st == "done" and it.get("track") in ("B", "hybrid"):
            todo.append((key, it))
    log("[vl] candidates=%d | local_vlm_available=%s" % (len(todo), local_vlm.available()))
    if not todo:
        return
    if not local_vlm.available():
        log("[vl] model missing, abort", "ERROR")
        return
    done = 0
    for key, it in todo:
        if limit and done >= limit:
            break
        path = Path(it.get("abs_path", ""))
        if not path.exists():
            log("[vl] missing file: %s" % path, "WARN")
            continue
        try:
            meta = _state_meta(it) if it.get("duration") else __import__("probe").probe_video(path)
            md5 = it.get("md5", "")
            transcript = transcript_cache(md5) or {}
            track = it.get("track") or "B"
            folder_cat = it.get("folder_category") or __import__("probe").folder_category(path, config.VIDEO_ROOT)
            item = base_item(path, meta, md5)
            item["folder_category"] = folder_cat or ""
            item["track"] = track
            item["speech_chars"] = str(transcript.get("chars", "")) if transcript else ""
            item["speech_density"] = "%.3f" % transcript.get("density", 0.0) if transcript else ""
            item["note"] = it.get("note", "")
            scores = []

            if track in ("A", "hybrid") and transcript.get("text"):
                data, provider = distill.distill_text(transcript, meta, folder_cat)
                item.update({
                    "category": data["category"], "hook_verbatim": data["hook_verbatim"],
                    "named_framework": data["named_framework"], "core_thesis": data["core_thesis"],
                    "transferable_angle": data["transferable_angle"],
                    "quality_score": str(data["quality_score"]), "text_model": provider,
                })
                scores.append(data["quality_score"])

            if track in ("B", "hybrid") and local_vlm.available():
                from frames import build_key_frames
                frame_paths = build_key_frames(path, meta["duration"], md5, count=2, width=1080)
                if not frame_paths:
                    raise RuntimeError("key frame extraction failed")
                system = distill.prompt("track_b_local_vlm.md")
                user = "视频时长 %.1f 秒，分辨率 %s。请按提示词对这几帧做双栖提取。" % (meta["duration"], meta["resolution"])
                try:
                    raw = local_vlm.describe_images(frame_paths[:1], system, user, max_new_tokens=int(__import__("os").environ.get("VLM_MAX_NEW_TOKENS", "800")))
                except Exception:
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    raw = local_vlm.describe_images(frame_paths[:1], system, user, max_new_tokens=int(__import__("os").environ.get("VLM_MAX_NEW_TOKENS", "800")))
                data = __import__("llm").parse_json_block(raw)
                item["vision_model"] = "qwen2.5-vl-7b-4bit"
                vis = data.get("visual") or {}
                tax = (vis.get("visual_taxonomy") or "other").strip().lower()
                from distill import TAXONOMY
                if tax not in TAXONOMY:
                    tax = "other"
                item["visual_taxonomy"] = tax
                item["lighting_and_palette"] = (vis.get("lighting_and_palette") or "")[:60]
                item["camera_motion"] = (vis.get("camera_motion") or "")[:60]
                prompt_text = (vis.get("reusable_prompt") or "")[:900]
                if prompt_text and any("\u4e00" <= ch <= "\u9fff" for ch in prompt_text):
                    try:
                        tr, _ = __import__("llm").complete_json(
                            "You translate Chinese visual descriptions into English FLUX/Seedance prompts.",
                            'Translate into one English prompt of 60-90 words, no brand names. JSON: {"prompt_en": "..."}\n\n' + prompt_text,
                            max_tokens=300)
                        if tr.get("prompt_en"):
                            prompt_text = tr["prompt_en"][:900]
                    except Exception:
                        pass
                item["reusable_prompt"] = prompt_text
                vs = int(vis.get("quality_score") or 0)
                if data.get("has_dense_text"):
                    kn = data.get("knowledge") or {}
                    if kn.get("core_thesis"):
                        item["category"] = kn.get("category") if kn.get("category") in ("knowledge", "psychology", "growth") else "knowledge"
                        item["hook_verbatim"] = (kn.get("hook_verbatim") or "")[:120]
                        item["named_framework"] = (kn.get("named_framework") or "None")[:60]
                        item["core_thesis"] = __import__("distill")._clean_thesis(kn.get("core_thesis") or "")
                        item["transferable_angle"] = (kn.get("transferable_angle") or "")[:160]
                        item["text_from_vision"] = "YES"
                        if len(item.get("hook_verbatim", "")) < 4 and len(frame_paths) > 1:
                            try:
                                raw2 = local_vlm.describe_images(
                                    [frame_paths[1]],
                                    "你是画面字幕OCR。只输出合法JSON。",
                                    '提取这张画面里最主要的一行中文字幕。只输出 {"subtitle": "..."}',
                                    max_new_tokens=120)
                                sub = __import__("llm").parse_json_block(raw2).get("subtitle", "")
                                if sub:
                                    item["hook_verbatim"] = (item["hook_verbatim"] + " " + sub).strip()[:120]
                            except Exception:
                                pass
                        ks = int(kn.get("quality_score") or 0)
                        scores.append(max(ks, vs))
                    else:
                        scores.append(vs)
                else:
                    scores.append(vs)
                if track == "B":
                    item["category"] = item["category"] or "visual"

            item["quality_score"] = str(max(scores) if scores else 0)
            score = int(item["quality_score"] or 0)
            if score <= 2:
                item["status"] = "skipped"
                item["note"] = (item["note"] + " | low score %d" % score).strip(" |")
            elif score == 0:
                item["status"] = "needs_manual_check"
            else:
                item["status"] = "done"
            try:
                import masters
                if item["status"] == "done" and score >= 4 and transcript.get("text") and item.get("category") in ("knowledge", "psychology", "growth"):
                    masters.make_brick(transcript["text"], item)
                if item.get("reusable_prompt"):
                    masters.append_shot({
                        "file_name": item.get("file_name", ""),
                        "aspect_ratio": item.get("aspect_ratio", ""),
                        "motion": masters.infer_motion(item.get("camera_motion", "")),
                        "reusable_prompt": item.get("reusable_prompt", ""),
                        "visual_taxonomy": item.get("visual_taxonomy", "other"),
                        "md5": item.get("md5", ""),
                    })
            except Exception as exc:
                log("[master] append failed: %s" % exc.__class__.__name__, "WARN")
            idx["items"][key].update({
                "status": item["status"], "track": item["track"], "category": item["category"],
                "quality_score": item["quality_score"], "processed_at": item["processed_at"],
                "text_from_vision": item.get("text_from_vision", ""),
            })
            save_index(idx)
            ledger.upsert_row(item)
            done += 1
            log("[vl] %s -> %s | track=%s | score=%s | %s" % (path.name, item["status"], item["track"],
                                                              item["quality_score"], item["category"]))
        except Exception as exc:
            log("[vl] failed %s: %s" % (path.name, exc.__class__.__name__), "ERROR")
            traceback.print_exc()
    local_vlm.unload()
    log("[vl] stage done, processed=%d" % done)


def cmd_status():
    idx = load_index()
    from probe import scan_videos
    vids = scan_videos(config.VIDEO_ROOT)
    from collections import Counter
    c = Counter(i.get("status") for i in idx["items"].values())
    print("视频根目录: %s" % config.VIDEO_ROOT)
    print("磁盘视频数: %d" % len(vids))
    print("状态:", dict(c))
    p = ledger.paths()
    print("输出模式: %s" % p["mode"])
    print("CSV: %s" % p["csv"])
    return vids


def main(argv=None):
    parser = argparse.ArgumentParser(description="Douyin distiller (two-stage, local VLM)")
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--selfcheck", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--stage", choices=["asr", "vl", "all"], default=None)
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--fast-hash", action="store_true")
    parser.add_argument("--rebuild-md", action="store_true")
    parser.add_argument("--no-api-probe", action="store_true")
    args = parser.parse_args(argv)

    load_env(verbose=True)
    config.ensure_dirs()

    if args.selfcheck:
        import selfcheck
        selfcheck.run(probe_api=not args.no_api_probe)
        return 0
    if args.init:
        for name in config.CATEGORY_DIRS.values():
            (config.VIDEO_ROOT / name).mkdir(parents=True, exist_ok=True)
        print("[init] ok")
        return 0
    if args.status:
        cmd_status()
        return 0
    if args.rebuild_md:
        print(ledger.rebuild_all())
        return 0

    stage = args.stage or ("all" if args.all else None)
    if not stage:
        parser.print_help()
        return 0

    limit = args.pilot or args.limit or 0
    started = time.time()
    if stage in ("asr", "all"):
        stage_asr(limit=limit, force=args.force, fast_hash=args.fast_hash)
    if stage in ("vl", "all"):
        stage_vl(limit=limit, force=args.force)
    if stage in ("vl", "all"):
        print(ledger.rebuild_all())
    log("run finished in %.1fs" % (time.time() - started))
    return 0


if __name__ == "__main__":
    sys.exit(main())
