# -*- coding: utf-8 -*-
"""Long-term master libraries: knowledge bricks + visual aesthetic bible.

Both are append-only, de-duplicated by source key, and mirrored to the
Syncthing bridge so the Mac mini can read increments.
"""
import json
import os
import re
import shutil
from datetime import date, datetime
from pathlib import Path

import config
from utils import log, read_json, atomic_write_json

KB_NAME = "creator_knowledge_bricks_master.md"
VB_NAME = "visual_aesthetic_bible_master.md"
INDEX_NAME = "masters_index.json"

TAXONOMY_ZH = {
    "cyber-realism": "赛博写实",
    "eastern-wuxia": "东方武侠",
    "minimalist-editorial": "极简编辑",
    "dark-scifi": "暗黑科幻",
    "cinematic-landscape": "电影风光",
    "motion-graphics": "动态图形",
    "other": "其他",
}


def roots():
    root, _mode = config.output_root()
    sync = config.SYNC_FALLBACK
    return {
        "kb": root / "copywriting_snippets" / KB_NAME,
        "vb": root / "prompts_and_genes" / VB_NAME,
        "index": config.STATE_DIR / INDEX_NAME,
        "sync_kb": sync / "copywriting_snippets" / KB_NAME,
        "sync_vb": sync / "prompts_and_genes" / VB_NAME,
    }


def _index():
    idx = read_json(roots()["index"], {})
    if not isinstance(idx, dict):
        idx = {}
    idx.setdefault("bricks", {})
    idx.setdefault("shots", {})
    idx.setdefault("seq", 0)
    return idx


def _save_index(idx):
    atomic_write_json(roots()["index"], idx)


def _header(title, domain, tags, count):
    return (
        "---\n"
        "title: %s\n"
        "updated: %s\n"
        "owner: %s\n"
        "domain: %s\n"
        "source: %s\n"
        "status: active\n"
        "tags: [%s]\n"
        "item_count: %d\n"
        "---\n\n" % (title, date.today().isoformat(), config.OWNER_NAME, domain, config.SOURCE_TAG, ", ".join(tags), count)
    )


def _sync(paths, key):
    src = paths.get(key)
    dst = paths.get("sync_" + key)
    if not src or not dst:
        return
    try:
        if Path(src).exists():
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    except Exception as exc:
        log("sync copy failed: %s" % exc, "WARN")


def render_brick(brick_id, data, source, duration, md5):
    tags = " ".join(data.get("domain_tags") or ["#未分类"])
    return (
        "### [积木ID: %s] %s\n"
        "- **领域标签**：%s\n"
        "- **底层模型/框架**：%s\n"
        "- **完整因果推演链**：%s\n"
        "- **高价值论据/案例/金句**：%s\n"
        "- **高转化开场钩子**：%s\n"
        "- **跨界拼装适用场景**：%s\n"
        "- **源片溯源**：%s（%ss）\n\n"
        % (brick_id, data.get("title", ""), tags, data.get("framework", "None"),
           data.get("causal_chain", ""), data.get("evidence", ""), data.get("hook", ""),
           data.get("cross_domain", ""), source, duration)
    )


def append_brick(data, source, duration, md5, force=False):
    paths = roots()
    idx = _index()
    if md5 in idx["bricks"] and not force:
        return None
    idx["seq"] += 1
    brick_id = "KB-%s-%03d" % (date.today().strftime("%Y%m%d"), idx["seq"])
    idx["bricks"][md5] = {"id": brick_id, "source": source, "at": datetime.now().isoformat(timespec="seconds")}
    # read existing body (strip header)
    body = ""
    p = paths["kb"]
    if p.exists():
        txt = p.read_text(encoding="utf-8")
        if txt.startswith("---"):
            parts = txt.split("---", 2)
            body = parts[2] if len(parts) >= 3 else txt
    body = body.strip("\n")
    if body:
        body += "\n\n"
    body += render_brick(brick_id, data, source, duration, md5)
    count = len(idx["bricks"])
    p.write_text(_header("创作者知识积木母库", "knowledge",
                         ["knowledge", "bricks", "creator", "longform"], count) + body, encoding="utf-8")
    _sync(paths, "kb")
    _save_index(idx)
    return brick_id


def append_shot(data, md5=None):
    """Append one atomic shot row under its taxonomy table (full prompt, no truncation)."""
    md5 = md5 or data.get("md5", "")
    paths = roots()
    idx = _index()
    if md5 in idx["shots"]:
        return None
    tax = data.get("visual_taxonomy") or "other"
    entry = "| %s | %s | %s | %s |" % (
        (data.get("file_name", "") or "").replace("|", "/").replace("\n", " "),
        (data.get("aspect_ratio", "") or "").replace("|", "/"),
        data.get("motion", "Static"),
        (data.get("reusable_prompt") or "").replace("|", "/").replace("\n", " "))
    p = paths["vb"]
    txt = p.read_text(encoding="utf-8") if p.exists() else _header("视觉审美母版库", "visual", ["visual", "style-bible", "prompts"], 0)
    lines = txt.splitlines()
    head_idx = None
    for i, line in enumerate(lines):
        if line.startswith("### ") and line.rstrip().endswith("（%s）" % tax):
            head_idx = i
            break
    if head_idx is None:
        # new taxonomy: append a minimal section; Style Bible can be filled later
        zh = TAXONOMY_ZH.get(tax, tax)
        txt = txt.rstrip() + "\n\n### %d. %s（%s）\n\n#### 原子镜头（%s）\n\n| 源片 | 画幅 | 动态强度 | 英文提示词 |\n|---|---|---|---|\n%s\n" % (
            len(re.findall(r"^### ", txt, flags=re.M)) + 1, zh, tax, zh, entry)
    else:
        # find table start after this heading
        start = None
        for j in range(head_idx + 1, len(lines)):
            if lines[j].startswith("#### 原子镜头"):
                start = j
                break
        if start is None:
            lines.insert(head_idx + 1, "")
            lines.insert(head_idx + 2, "#### 原子镜头（%s）" % TAXONOMY_ZH.get(tax, tax))
            lines.insert(head_idx + 3, "")
            lines.insert(head_idx + 4, "| 源片 | 画幅 | 动态强度 | 英文提示词 |")
            lines.insert(head_idx + 5, "|---|---|---|---|")
            insert_at = head_idx + 6
        else:
            # last table row before next heading
            end = len(lines)
            for j in range(start + 1, len(lines)):
                if lines[j].startswith("### ") or lines[j].startswith("## "):
                    end = j
                    break
            insert_at = end
            while insert_at > start and not lines[insert_at - 1].startswith("|"):
                insert_at -= 1
        lines.insert(insert_at, entry)
        txt = "\n".join(lines) + "\n"
    txt = re.sub(r"item_count: \d+", "item_count: %d" % (len(idx["shots"]) + 1), txt, count=1)
    p.write_text(txt, encoding="utf-8")
    idx["shots"][md5] = {"taxonomy": tax, "at": datetime.now().isoformat(timespec="seconds")}
    _sync(paths, "vb")
    _save_index(idx)
    return tax


def infer_motion(camera_motion):
    t = camera_motion or ""
    if any(k in t for k in ("快切", "快速", "动感", "抖动", "甩")):
        return "Dynamic"
    if any(k in t for k in ("推", "移", "跟", "摇", "升", "降", "缓")):
        return "Slow Push"
    return "Static"


def _brick_len(data):
    import re
    fields = ("title", "framework", "causal_chain", "evidence", "hook", "cross_domain")
    return sum(len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", str(data.get(k, "")))) for k in fields)


def make_brick(transcript_text, item):
    """Distill one item into a long-form knowledge brick (enforces >=250 chars)."""
    import llm
    if not transcript_text or len(transcript_text) < 80:
        return None
    system = (config.PROMPT_DIR / "brick_system.md").read_text(encoding="utf-8")
    user = ("标题：%s\n时长：%s 秒\n分类：%s\n\n完整逐字稿：\n%s"
            % (item.get("file_name", ""), item.get("duration_sec", ""),
               item.get("category", ""), transcript_text[:9000]))
    data, _provider = llm.complete_json(system, user, max_tokens=1600)
    total = _brick_len(data)
    tries = 0
    while (total < 250 or total > 500) and tries < 2 and data.get("causal_chain"):
        tries += 1
        if total < 250:
            instr = ("上一版仅 %d 字，不合格。请扩写 causal_chain 到 180-240 字、evidence 到 70-110 字，"
                     "总字数 250-500，事实不得改动。" % total)
        else:
            instr = ("上一版 %d 字，超过 500 字上限。请压缩到 350-480 字：保留全部关键数据、因果步骤与案例，"
                     "删掉重复表述和修饰，禁止丢事实。" % total)
        data, _ = llm.complete_json(
            system,
            user + "\n\n" + instr + "\n上一版 JSON：\n" + __import__("json").dumps(data, ensure_ascii=False),
            max_tokens=1800)
        total = _brick_len(data)
    if not data.get("causal_chain"):
        return None
    return append_brick(data, item.get("file_name", ""), item.get("duration_sec", ""), item.get("md5", ""))
