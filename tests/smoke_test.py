# -*- coding: utf-8 -*-
"""Offline smoke test: metadata, hashing, frames, routing, ledger writers.
No network, no whisper model loading, no writes to the real ledger."""
import sys
import tempfile
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

import config
import ledger
import probe
import frames
import pipeline as pl
from utils import run_cmd

results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + ((" | " + str(detail)) if detail else ""))


def main():
    tmp = Path(tempfile.mkdtemp(prefix="dy_smoke_"))
    try:
        video = tmp / "test_9x16.mp4"
        run_cmd(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                 "-f", "lavfi", "-i", "testsrc=size=540x960:rate=25",
                 "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
                 "-t", "6", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-shortest", str(video)], timeout=120)
        check("ffmpeg test clip", video.exists() and video.stat().st_size > 1000, video.stat().st_size)

        meta = probe.probe_video(video)
        check("probe duration", 5.5 <= meta["duration"] <= 6.5, meta["duration"])
        check("probe portrait 9:16", meta["aspect"] == "9:16", meta["aspect"])
        check("probe audio detected", meta["has_audio"] is True, meta["audio_codec"])

        md5, size = probe.md5_file(video)
        check("md5 32 hex", len(md5) == 32 and all(c in "0123456789abcdef" for c in md5), md5[:8] + "...")
        check("md5 stable", probe.md5_file(video)[0] == md5)

        sheet = frames.build_sheet(video, meta["duration"], tmp / "sheet.jpg", count=9)
        from PIL import Image
        ok = bool(sheet) and Path(sheet).exists()
        size_ok = False
        if ok:
            with Image.open(sheet) as im:
                size_ok = im.size == (1920, 1080)
        check("contact sheet 1920x1080", ok and size_ok, Image.open(sheet).size if ok else "missing")

        ends = frames.build_first_last(video, meta["duration"], tmp / "ends.jpg")
        check("first/last sheet", bool(ends) and Path(ends).exists())

        # routing matrix
        t_high = {"chars": 300, "density": 2.5}
        t_low = {"chars": 20, "density": 0.2}
        t_mid = {"chars": 60, "density": 1.0}
        check("route root high -> A", pl.route(video, None, meta, t_high)[0] == "A")
        check("route root low -> B", pl.route(video, None, meta, t_low)[0] == "B")
        check("route root mid -> hybrid", pl.route(video, None, meta, t_mid)[0] == "hybrid")
        check("route folder knowledge -> A", pl.route(video, "knowledge", meta, t_low)[0] == "A")
        check("route folder visual -> B", pl.route(video, "visual", meta, t_high)[0] == "B")
        silent = dict(meta); silent["has_audio"] = False
        check("route content folder silent -> manual", pl.route(video, "growth", silent, {})[0] == "needs_manual_check")
        check("route root silent -> B", pl.route(video, None, silent, {})[0] == "B")

        # folder category detection
        cfgdir = tmp / "root" / config.CATEGORY_DIRS["psychology"]
        cfgdir.mkdir(parents=True)
        fake = cfgdir / "x.mp4"; fake.write_bytes(b"0")
        check("folder_category detect", probe.folder_category(fake, tmp / "root") == "psychology")
        check("folder_category root file", probe.folder_category(tmp / "root" / "y.mp4", tmp / "root") is None)

        # ledger writers against a temp output root
        kb = tmp / "kb"
        (kb / "video_breakdowns").mkdir(parents=True)
        (kb / "copywriting_snippets").mkdir(parents=True)
        (kb / "prompts_and_genes").mkdir(parents=True)
        config.DRIVE_KB = kb
        config.SYNC_FALLBACK = tmp / "sync"

        row_a = {k: "" for k in ledger.CSV_FIELDS}
        row_a.update({"export_date": ledger.today(), "file_name": "a.mp4",
                      "win_path": "file:///data/videos/x/a.mp4", "status": "done",
                      "track": "A", "category": "psychology", "duration_sec": "30", "quality_score": "4",
                      "hook_verbatim": "你以为的自律其实是恐惧", "named_framework": "损失厌恶",
                      "core_thesis": "自律不是意志力而是恐惧管理", "transferable_angle": "把损失厌恶套到旅行决策，拍退订瞬间",
                      "speech_density": "2.1", "presentation_form": "口播"})
        row_b = {k: "" for k in ledger.CSV_FIELDS}
        row_b.update({"export_date": ledger.today(), "file_name": "b.mp4",
                      "win_path": "file:///data/videos/x/b.mp4", "status": "done",
                      "track": "B", "category": "visual", "duration_sec": "12", "quality_score": "5",
                      "visual_taxonomy": "eastern-wuxia", "lighting_and_palette": "低饱和青绿，硬侧逆光",
                      "camera_motion": "缓慢推镜，2 秒硬切", "reusable_prompt": "A lone swordsman in misty bamboo forest, ..."})
        p = ledger.paths()
        ledger.write_rows(p["csv"], [row_a, row_b])
        check("csv written", Path(p["csv"]).exists() and Path(p["csv"]).stat().st_size > 100)
        import csv as _csv
        with open(p["csv"], encoding="utf-8-sig", newline="") as fh:
            rows = list(_csv.DictReader(fh))
        check("csv roundtrip rows", len(rows) == 2 and rows[0]["hook_verbatim"] == "你以为的自律其实是恐惧")
        kpath, kn = ledger.write_knowledge_md(rows)
        apath, an = ledger.write_art_md(rows)
        ktxt = Path(kpath).read_text(encoding="utf-8")
        atxt = Path(apath).read_text(encoding="utf-8")
        check("knowledge md yaml+item", kn == 1 and ktxt.startswith("---") and "损失厌恶" in ktxt)
        check("art md yaml+item", an == 1 and atxt.startswith("---") and "eastern-wuxia" in atxt)
        check("md sorted by score desc", ktxt.find("## [4") >= 0)

        # low score must stay out of markdown
        row_low = dict(row_a); row_low["quality_score"] = "2"; row_low["status"] = "skipped"
        rows_low = rows + [row_low]
        kpath2, kn2 = ledger.write_knowledge_md(rows_low)
        check("low score excluded from md", kn2 == 1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    failed = [r for r in results if not r[1]]
    print("\n%d/%d checks passed" % (len(results) - len(failed), len(results)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
