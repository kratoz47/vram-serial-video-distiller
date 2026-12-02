# -*- coding: utf-8 -*-
"""CSV ledger + Markdown knowledge libraries (Drive link or Syncthing fallback)."""
import csv
import os
from datetime import date, datetime
from pathlib import Path

import config
from utils import log, atomic_write_json, read_json

CSV_FIELDS = [
    "export_date", "file_name", "win_path", "status", "track", "folder_category", "category",
    "duration_sec", "resolution", "aspect_ratio", "has_audio", "md5", "speech_chars", "speech_density",
    "presentation_form", "hook_verbatim", "named_framework", "core_thesis", "transferable_angle",
    "visual_taxonomy", "lighting_and_palette", "camera_motion", "reusable_prompt", "text_from_vision",
    "quality_score", "text_model", "vision_model", "note", "processed_at",
]


def today():
    return date.today().strftime("%Y%m%d")


def paths():
    root, mode = config.output_root()
    return {
        "root": root,
        "mode": mode,
        "csv": root / "video_breakdowns" / ("%s_video_distiller_ledger_v1.csv" % today()),
    }


def read_rows(csv_path):
    if not Path(csv_path).exists():
        return []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_rows(csv_path, rows):
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(csv_path) + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
    os.replace(tmp, str(csv_path))


def upsert_row(item):
    p = paths()
    rows = read_rows(p["csv"])
    key = item.get("win_path")
    for i, r in enumerate(rows):
        if r.get("win_path") == key:
            rows[i] = item
            break
    else:
        rows.append(item)
    rows.sort(key=lambda r: (r.get("export_date", ""), r.get("file_name", "")))
    write_rows(p["csv"], rows)
    return p["csv"]


def _yaml_header(kind, title, tags, count):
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
        "---\n\n" % (title, datetime.now().strftime("%Y-%m-%d"), config.OWNER_NAME, kind, config.SOURCE_TAG, ", ".join(tags), count)
    )


def _md_escape(v):
    return (v or "").replace("|", "／").replace("\n", " ").strip()


def write_knowledge_md(rows):
    """Deprecated: flat v1 exports are disabled. Knowledge goes to the bricks master."""
    log("deprecated write_knowledge_md skipped (masters only)", "WARN")
    return None, 0


def write_art_md(rows):
    """Deprecated: flat v1 exports are disabled. Visual goes to the bible master."""
    log("deprecated write_art_md skipped (masters only)", "WARN")
    return None, 0


def _count_bricks(path):
    try:
        return Path(path).read_text(encoding="utf-8").count("### [积木ID:")
    except Exception:
        return 0


def _count_shots(path):
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except Exception:
        return 0
    return sum(1 for l in lines if l.startswith("| ") and not l.startswith("|---") and not l.startswith("| 源片"))


def rebuild_all():
    """No flat *_v1.md writes. Returns current master counts for logging."""
    p = paths()
    rows = read_rows(p["csv"])
    import masters
    roots = masters.roots()
    return {
        "csv": str(p["csv"]),
        "bricks_master": str(roots["kb"]),
        "bricks": _count_bricks(roots["kb"]),
        "visual_master": str(roots["vb"]),
        "shots": _count_shots(roots["vb"]),
        "note": "flat *_v1.md exports disabled; masters only",
    }
