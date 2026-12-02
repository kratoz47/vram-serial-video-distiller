# -*- coding: utf-8 -*-
"""One-off: rebuild knowledge bricks (with length enforcement) + visual bible."""
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import envload
envload.load_env()
import config
import ledger
import llm
import masters
from utils import log, read_json

CSV = Path(os.environ.get("DISTILLER_LEDGER_CSV", str(ledger.paths()["csv"])))
TR = config.TRANSCRIPT_DIR
FIELDS = ("title", "framework", "causal_chain", "evidence", "hook", "cross_domain")


def load_rows():
    return list(csv.DictReader(open(CSV, encoding="utf-8-sig")))


def transcript(md5):
    p = TR / (md5 + ".json")
    if not p.exists():
        return ""
    d = read_json(p, {}) or {}
    return d.get("text", "")


def cn_len(s):
    return len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", s or ""))


def brick_len(d):
    return sum(cn_len(d.get(k, "")) for k in FIELDS)


def reset_kb():
    paths = masters.roots()
    try:
        if paths["kb"].exists():
            paths["kb"].unlink()
    except Exception:
        pass
    idx = masters._index()
    idx["bricks"] = {}
    idx["seq"] = 0
    masters._save_index(idx)


def adjust_once(system, base_user, data, total):
    if total < 250:
        instr = ("上一版只有 %d 字，不合格。请在保持事实不变的前提下扩写："
                 "causal_chain 补到 180-240 字，evidence 补到 70-110 字，总字数 250-500，禁止编造。" % total)
    else:
        instr = ("上一版 %d 字，超过 500 字上限。请压缩到 350-480 字：保留全部关键数据、因果步骤与案例，"
                 "删掉重复表述和修饰，禁止丢事实。" % total)
    prompt = (base_user + "\n\n" + instr + "\n上一版 JSON：\n%s" % json.dumps(data, ensure_ascii=False))
    d2, _ = llm.complete_json(system, prompt, max_tokens=1800)
    return d2


def build_knowledge():
    rows = load_rows()
    hi = [r for r in rows if r["status"] == "done" and int(r["quality_score"] or 0) >= 4]
    system = (config.PROMPT_DIR / "brick_system.md").read_text(encoding="utf-8")
    made, short, skipped = 0, 0, []
    lengths = []
    for r in hi:
        txt = transcript(r["md5"])
        if not txt or len(txt) < 80:
            skipped.append(r["file_name"][:40]); continue
        user = ("标题：%s\n时长：%s 秒\n分类：%s\n\n完整逐字稿：\n%s"
                % (r["file_name"], r["duration_sec"], r["category"], txt[:9000]))
        try:
            data, _ = llm.complete_json(system, user, max_tokens=1600)
            total = brick_len(data)
            tries = 0
            while (total < 250 or total > 500) and tries < 2:
                tries += 1
                data = adjust_once(system, user, data, total)
                total = brick_len(data)
            if not data.get("causal_chain"):
                skipped.append(r["file_name"][:40]); continue
            if total < 250:
                short += 1
            bid = masters.append_brick(data, r["file_name"], r["duration_sec"], r["md5"])
            if bid:
                made += 1
                lengths.append(total)
                log("[brick] %s %s (%d chars, tries=%d)" % (bid, data.get("title", "")[:28], total, tries))
        except Exception as exc:
            log("[brick] FAIL %s: %s" % (r["file_name"][:30], exc.__class__.__name__), "WARN")
            skipped.append(r["file_name"][:40])
    if lengths:
        log("[brick] done made=%d short=%d min=%d max=%d avg=%d" % (
            made, short, min(lengths), max(lengths), sum(lengths) // len(lengths)))
    for s in skipped:
        log("[brick] skipped: %s" % s)


def build_visual():
    rows = load_rows()
    vis = [r for r in rows if r["status"] == "done" and (r.get("reusable_prompt") or "").strip()]
    groups = defaultdict(list)
    for r in vis:
        groups[r.get("visual_taxonomy") or "other"].append(r)
    system = (config.PROMPT_DIR / "visual_bible_system.md").read_text(encoding="utf-8")
    bibles = {}
    for tax, items in groups.items():
        lines = []
        for r in items[:8]:
            lines.append("- taxonomy=%s; 光影=%s; 运镜=%s; 提示词=%s"
                         % (tax, r.get("lighting_and_palette", "")[:60],
                            r.get("camera_motion", "")[:50], (r.get("reusable_prompt") or "")[:180]))
        try:
            data, _ = llm.complete_json(system, "审美大类：%s\n样本：\n%s" % (tax, "\n".join(lines)), max_tokens=900)
            bibles[tax] = data
        except Exception as exc:
            log("[bible] FAIL %s: %s" % (tax, exc.__class__.__name__), "WARN")

    parts = [masters._header("视觉审美母版库", "visual",
                             ["visual", "style-bible", "prompts", "shot-bank"], len(vis))]
    parts.append("# 视觉审美母版库\n\n")
    parts.append("> 第一层为可复用的审美方向母版；第二层为已蒸馏的原子镜头提示词，可直接导入 FLUX / Seedream / Seedance。\n\n")
    parts.append("## 第一层：审美方向母版（Style Bibles）\n\n")
    order = ["eastern-wuxia", "cyber-realism", "dark-scifi", "cinematic-landscape",
             "minimalist-editorial", "motion-graphics", "other"]
    for i, tax in enumerate([t for t in order if t in groups] + [t for t in groups if t not in order], 1):
        b = bibles.get(tax, {})
        zh = b.get("name_zh") or masters.TAXONOMY_ZH.get(tax, tax)
        parts.append("### %d. %s（%s）\n\n" % (i, zh, tax))
        if b:
            parts.append("- **核心识别**：%s\n" % b.get("core_identity", ""))
            parts.append("- **光影与色板公式**：%s\n" % b.get("lighting_palette", ""))
            parts.append("- **典型运镜参数**：%s\n" % b.get("camera_params", ""))
            parts.append("- **英文全局风格后缀**：%s\n" % b.get("english_style_suffix", ""))
            parts.append("- **负向约束**：%s\n" % b.get("negative_constraints", ""))
            parts.append("- **适用场景**：%s\n\n" % b.get("use_case", ""))
        parts.append("#### 原子镜头（%s）\n\n" % zh)
        parts.append("| 源片 | 画幅 | 动态强度 | 英文提示词 |\n|---|---|---|---|\n")
        for r in groups[tax]:
            parts.append("| %s | %s | %s | %s |\n" % (
                r["file_name"][:34], r.get("aspect_ratio", ""),
                masters.infer_motion(r.get("camera_motion", "")),
                (r.get("reusable_prompt") or "").replace("|", "/")[:200]))
        parts.append("\n")
    parts.append("## 第二层：原子镜头提示词库（Shot Prompt Bank）\n\n")
    parts.append("> 按审美大类归档，动态强度由运镜描述推断；新视频蒸馏后自动追加。\n\n")
    paths = masters.roots()
    paths["vb"].parent.mkdir(parents=True, exist_ok=True)
    paths["vb"].write_text("".join(parts), encoding="utf-8")
    masters._sync(paths, "vb")
    idx = masters._index()
    for r in vis:
        idx["shots"][r["md5"]] = {"taxonomy": r.get("visual_taxonomy") or "other", "at": date.today().isoformat()}
    masters._save_index(idx)
    log("[bible] visual master written: %d shots, %d bibles" % (len(vis), len(bibles)))


if __name__ == "__main__":
    t0 = time.time()
    if "--bricks-only" in sys.argv:
        reset_kb()
        build_knowledge()
    else:
        build_knowledge()
        build_visual()
    log("rewrite done in %.0fs" % (time.time() - t0))
