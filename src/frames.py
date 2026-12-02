# -*- coding: utf-8 -*-
"""FFmpeg frame extraction + Pillow contact sheets (1920x1080)."""
import math
import os
import shutil
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import config
from utils import run_cmd, log

SHEET_W, SHEET_H = 1920, 1080
TILE_W, TILE_H = 640, 360


def _font(size=20):
    for name in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "arial.ttf"):
        p = Path("C:/Windows/Fonts") / name
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size)
    except Exception:
        return ImageFont.load_default()


def extract_frame(video, ts, out_path, width=1280):
    args = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", "%.2f" % max(0.0, ts), "-i", str(video),
            "-frames:v", "1",
            "-vf", "scale=%d:-2" % width,
            "-q:v", "2", str(out_path)]
    run_cmd(args, timeout=90, check=True)
    return out_path if Path(out_path).exists() else None


def _fit_tile(img):
    img = img.convert("RGB")
    ratio = max(TILE_W / img.width, TILE_H / img.height)
    new = (max(1, int(img.width * ratio + 0.5)), max(1, int(img.height * ratio + 0.5)))
    img = img.resize(new, Image.LANCZOS)
    left = (img.width - TILE_W) // 2
    top = (img.height - TILE_H) // 2
    return img.crop((left, top, left + TILE_W, top + TILE_H))


def build_sheet(video, duration, out_path, count=9, cols=3):
    video = Path(video)
    tmpdir = Path(tempfile.mkdtemp(prefix="dyframes_"))
    try:
        count = max(6, min(9, int(count)))
        cols = 3 if count > 4 else 2
        rows = int(math.ceil(count / cols))
        usable = max(0.5, float(duration) - 0.4)
        canvas = Image.new("RGB", (SHEET_W, SHEET_H), (10, 10, 12))
        draw = ImageDraw.Draw(canvas)
        font = _font(22)
        imgs = []
        for i in range(count):
            ts = (usable * (i + 0.5) / count) if count > 1 else 0.2
            fp = tmpdir / ("f%02d.jpg" % i)
            try:
                if extract_frame(video, ts, fp):
                    imgs.append((ts, Image.open(fp).copy()))
            except Exception as exc:
                log("frame extract failed at %.1fs: %s" % (ts, exc.__class__.__name__), "WARN")
        if not imgs:
            return None
        # layout: fit the actual tile grid into the 1920x1080 canvas
        grid_w = cols * TILE_W
        grid_h = rows * TILE_H
        ox = (SHEET_W - grid_w) // 2
        oy = (SHEET_H - grid_h) // 2
        for idx, (ts, img) in enumerate(imgs):
            r, c = divmod(idx, cols)
            tile = _fit_tile(img)
            x, y = ox + c * TILE_W, oy + r * TILE_H
            canvas.paste(tile, (x, y))
            label = "%d:%05.2f" % (int(ts // 60), ts % 60)
            tw = draw.textlength(label, font=font)
            draw.rectangle([x + 8, y + TILE_H - 34, x + 16 + tw, y + TILE_H - 6], fill=(0, 0, 0))
            draw.text((x + 12, y + TILE_H - 32), label, fill=(255, 235, 120), font=font)
            if c < cols - 1:
                draw.line([x + TILE_W - 1, y, x + TILE_W - 1, y + TILE_H], fill=(40, 40, 40), width=1)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        canvas.save(str(out_path), "JPEG", quality=88)
        return str(out_path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)




def build_key_frames(video, duration, md5, count=3, width=1080):
    """Extract full-resolution key frames (for OCR of on-screen subtitles)."""
    video = Path(video)
    out_dir = config.FRAME_DIR / ("%s_frames" % md5)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = float(duration or 0)
    if d <= 0:
        stamps = [0.2]
    elif count <= 1:
        stamps = [d * 0.5]
    else:
        stamps = [max(0.2, d * (i + 1) / (count + 1)) for i in range(count)]
    paths = []
    for i, ts in enumerate(stamps):
        fp = out_dir / ("f%02d.jpg" % i)
        try:
            if not fp.exists():
                extract_frame(video, ts, fp, width=width)
            if fp.exists():
                paths.append(str(fp))
        except Exception as exc:
            log("key frame failed at %.1fs: %s" % (ts, exc.__class__.__name__), "WARN")
    return paths

def build_first_last(video, duration, out_path):
    """2x2 sheet: first two + last two frames, for presentation-form tagging."""
    video = Path(video)
    tmpdir = Path(tempfile.mkdtemp(prefix="dyends_"))
    try:
        d = float(duration or 0)
        stamps = [0.2, min(1.2, max(0.3, d * 0.05)),
                  max(0.0, d - 1.2), max(0.0, d - 0.3)]
        imgs = []
        for i, ts in enumerate(stamps):
            fp = tmpdir / ("e%02d.jpg" % i)
            try:
                if extract_frame(video, ts, fp):
                    imgs.append(Image.open(fp).copy())
            except Exception:
                pass
        if not imgs:
            return None
        canvas = Image.new("RGB", (1280, 720), (10, 10, 12))
        for i, img in enumerate(imgs[:4]):
            r, c = divmod(i, 2)
            tile = img.convert("RGB")
            tile.thumbnail((640, 360), Image.LANCZOS)
            x = c * 640 + (640 - tile.width) // 2
            y = r * 360 + (360 - tile.height) // 2
            canvas.paste(tile, (x, y))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        canvas.save(str(out_path), "JPEG", quality=88)
        return str(out_path)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
