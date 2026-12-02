# -*- coding: utf-8 -*-
"""Local Qwen2.5-VL-7B-Instruct (NF4 4-bit) engine.

Windows native, no Ollama, no Docker, single-GPU serial use only.
Always call unload() before any ASR/ComfyUI work to free VRAM.
"""
import gc
import os
from pathlib import Path

import config
from utils import log

_MODEL = None
_PROC = None

MODEL_DIR = Path(os.environ.get("LOCAL_VLM_DIR",
                                str(config.BASE_DIR / "models" / "Qwen2.5-VL-7B-Instruct")))


def available():
    try:
        return (MODEL_DIR / "config.json").exists() and any(MODEL_DIR.glob("*.safetensors"))
    except OSError:
        return False


def _load():
    global _MODEL, _PROC
    if _MODEL is not None:
        return
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
    log("loading local Qwen2.5-VL-7B (NF4 4bit) from %s" % MODEL_DIR)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    max_pixels = int(os.environ.get("VLM_MAX_PIXELS", str(1024 * 1024)))
    _PROC = AutoProcessor.from_pretrained(str(MODEL_DIR), min_pixels=224 * 224, max_pixels=max_pixels)
    _MODEL = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(MODEL_DIR),
        quantization_config=bnb,
        device_map={"": 0},
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    _MODEL.eval()
    log("local VLM ready")


def describe(image_path, system, user, max_new_tokens=None):
    _load()
    import torch
    from qwen_vl_utils import process_vision_info
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image", "image": str(image_path)},
            {"type": "text", "text": user},
        ]},
    ]
    prompt = _PROC.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = _PROC(text=[prompt], images=images, videos=videos, return_tensors="pt").to("cuda")
    max_new_tokens = int(max_new_tokens or os.environ.get("VLM_MAX_NEW_TOKENS", "700"))
    with torch.inference_mode():
        out = _MODEL.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1]:]
    return _PROC.batch_decode(gen, skip_special_tokens=True)[0]




def describe_images(image_paths, system, user, max_new_tokens=None):
    """Multi-image inference (e.g. 3 full-res key frames for OCR + style)."""
    _load()
    import torch
    from qwen_vl_utils import process_vision_info
    content = []
    for p in image_paths:
        content.append({"type": "image", "image": str(p)})
    content.append({"type": "text", "text": user})
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": content},
    ]
    prompt = _PROC.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, videos = process_vision_info(messages)
    inputs = _PROC(text=[prompt], images=images, videos=videos, return_tensors="pt").to("cuda")
    max_new_tokens = int(max_new_tokens or os.environ.get("VLM_MAX_NEW_TOKENS", "700"))
    with torch.inference_mode():
        out = _MODEL.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1]:]
    return _PROC.batch_decode(gen, skip_special_tokens=True)[0]

def unload():
    global _MODEL, _PROC
    _MODEL = None
    _PROC = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    log("local VLM unloaded, VRAM freed")
