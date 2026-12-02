# -*- coding: utf-8 -*-
"""Cloud text/vision clients (DeepSeek / Gemini / Volcengine Ark).

Rules:
- Keys are read from the local .env only; never printed.
- All HTTP goes through a proxy-free opener (trust_env=False equivalent).
"""
import base64
import json
import os
import re
import time
import urllib.error
import urllib.request

import config
from utils import log

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FENCE = chr(96) * 3


def _post(url, payload, headers=None, timeout=None, retries=None):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    timeout = timeout or config.TEXT_TIMEOUT
    retries = retries if retries is not None else config.MAX_RETRIES
    last = None
    for attempt in range(int(retries) + 1):
        try:
            req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
            with _OPENER.open(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:400]
            except Exception:
                pass
            last = RuntimeError("HTTP %s: %s" % (exc.code, _scrub(detail)))
            if exc.code in (400, 401, 403, 404):
                break
        except Exception as exc:
            last = RuntimeError("%s: %s" % (exc.__class__.__name__, _scrub(str(exc))))
        if attempt < retries:
            time.sleep(1.8 * (2 ** attempt))
    raise last or RuntimeError("request failed")


def _scrub(text):
    text = re.sub(r"(?i)(key|token|authorization)([=:]\s*)[A-Za-z0-9_\-\.]{8,}", r"\1\2***", text)
    return text[:400]


def deepseek_key():
    return os.environ.get("DEEPSEEK_API_KEY", "").strip()


def gemini_key():
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


def ark_key():
    return (os.environ.get("ARK_API_KEY") or os.environ.get("VOLC_ARK_API_KEY") or "").strip()


def text_available():
    return bool(deepseek_key() or gemini_key() or ark_key())


def vision_available():
    return bool(gemini_key() or (ark_key() and os.environ.get("ARK_VISION_MODEL")))


def parse_json_block(text):
    if not text:
        raise ValueError("empty model output")
    text = text.strip()
    if text.startswith(FENCE):
        text = text[len(FENCE):]
        if text[:4].lower() == "json":
            text = text[4:]
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            obj, _end = decoder.raw_decode(text[start:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        start = text.find("{", start + 1)
    raise ValueError("no JSON object in output")


def deepseek_json(system, user, max_tokens=1600, temperature=0.3):
    url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"
    payload = {
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "response_format": {"type": "json_object"},
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    data = _post(url, payload, {"Authorization": "Bearer " + deepseek_key()})
    return data["choices"][0]["message"]["content"]


def gemini_parts(user, images=None):
    parts = [{"text": user}]
    for img in images or []:
        b64 = base64.b64encode(img).decode("ascii")
        parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})
    return parts


def gemini_json(system, user, images=None, max_tokens=2048, temperature=0.2):
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    url = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent" % model
    payload = {
        "contents": [{"role": "user", "parts": gemini_parts(user, images)}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    data = _post(url, payload, {"x-goog-api-key": gemini_key()}, timeout=config.VISION_TIMEOUT)
    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError("gemini returned no candidates (likely safety block)")
    parts = (cands[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts)


def ark_json(system, user, images=None, model=None, max_tokens=2048, temperature=0.2):
    url = os.environ.get("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/") + "/chat/completions"
    content = [{"type": "text", "text": user}]
    for img in images or []:
        b64 = base64.b64encode(img).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}})
    payload = {
        "model": model or os.environ.get("ARK_MODEL", ""),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = _post(url, payload, {"Authorization": "Bearer " + ark_key()}, timeout=config.VISION_TIMEOUT)
    return data["choices"][0]["message"]["content"]


def complete_json(system, user, max_tokens=1600):
    errors = []
    if deepseek_key():
        try:
            return parse_json_block(deepseek_json(system, user, max_tokens=max_tokens)), "deepseek"
        except Exception as exc:
            errors.append("deepseek:%s" % _scrub(str(exc)))
    if gemini_key():
        try:
            return parse_json_block(gemini_json(system, user, max_tokens=max_tokens)), "gemini"
        except Exception as exc:
            errors.append("gemini:%s" % _scrub(str(exc)))
    if ark_key() and os.environ.get("ARK_MODEL"):
        try:
            return parse_json_block(ark_json(system, user, max_tokens=max_tokens)), "ark"
        except Exception as exc:
            errors.append("ark:%s" % _scrub(str(exc)))
    raise RuntimeError("no text provider succeeded: " + " | ".join(errors))


def vision_json(system, user, image_path, max_tokens=1600):
    with open(image_path, "rb") as fh:
        img = fh.read()
    errors = []
    if gemini_key():
        try:
            return parse_json_block(gemini_json(system, user, images=[img], max_tokens=max_tokens)), "gemini"
        except Exception as exc:
            errors.append("gemini:%s" % _scrub(str(exc)))
    if ark_key() and os.environ.get("ARK_VISION_MODEL"):
        try:
            out = ark_json(system, user, images=[img], model=os.environ["ARK_VISION_MODEL"], max_tokens=max_tokens)
            return parse_json_block(out), "ark"
        except Exception as exc:
            errors.append("ark:%s" % _scrub(str(exc)))
    raise RuntimeError("no vision provider succeeded: " + " | ".join(errors))


def _ping_ok(text):
    """A provider is healthy if it returns non-empty content; JSON is not required."""
    return bool((text or "").strip())


def ping_text():
    result = {}
    if deepseek_key():
        try:
            out = deepseek_json("You are a health probe.", "Return JSON only: {\"pong\": true}", max_tokens=24)
            result["deepseek"] = "OK" if _ping_ok(out) else "FAIL(empty)"
        except Exception as exc:
            result["deepseek"] = "FAIL(%s)" % _scrub(str(exc))[:120]
    if gemini_key():
        try:
            out = gemini_json("You are a health probe.", "Reply with the single word: pong", max_tokens=24)
            result["gemini"] = "OK" if _ping_ok(out) else "FAIL(empty)"
        except Exception as exc:
            result["gemini"] = "FAIL(%s)" % _scrub(str(exc))[:120]
    if ark_key() and os.environ.get("ARK_MODEL"):
        try:
            out = ark_json("You are a health probe.", "Reply with the single word: pong", max_tokens=24)
            result["ark"] = "OK" if _ping_ok(out) else "FAIL(empty)"
        except Exception as exc:
            result["ark"] = "FAIL(%s)" % _scrub(str(exc))[:120]
    return result


def ping_vision():
    from PIL import Image, ImageDraw
    import io
    img = Image.new("RGB", (96, 96), (200, 30, 30))
    ImageDraw.Draw(img).rectangle([20, 20, 76, 76], fill=(30, 200, 60))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    tmp = config.STATE_DIR / "_ping.jpg"
    with open(tmp, "wb") as fh:
        fh.write(buf.getvalue())
    result = {}
    try:
        payload, provider = vision_json("You are a health probe.", "Name the dominant color in one short phrase.", tmp, max_tokens=48)
        result[provider] = "OK" if _ping_ok(str(payload)) else "FAIL(empty)"
    except Exception as exc:
        result["vision"] = "FAIL(%s)" % _scrub(str(exc))[:140]
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    return result
