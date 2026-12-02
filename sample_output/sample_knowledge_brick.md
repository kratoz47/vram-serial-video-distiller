---
title: Sample Knowledge Bricks Master
updated: 2026-12-02
owner: creator
domain: knowledge
source: local-gpu
status: active
tags: [knowledge, bricks, sample]
item_count: 1
---

### [Brick ID: KB-20261202-001] Serial VRAM Offloading Beats Concurrent Loading on 12GB GPUs
- **Domain Tags**: `#GPU-Engineering` `#Local-AI` `#Pipeline-Architecture`
- **Underlying Framework**: Stage-Isolated Memory Lifecycle (Load -> Batch -> Flush -> Switch)
- **Causal Chain**: Consumer 12GB GPUs (e.g., RTX 4070 Ti / RTX 3060 12GB) cannot comfortably co-locate a float16 Whisper ASR model (~3.5GB) alongside a 4-bit quantized 7B Vision-Language Model (~6.5GB weights + KV cache + high-resolution image tokens). Attempting concurrent inference triggers CUDA OOM or aggressive PCIe paging that degrades throughput by 4-8x. By splitting the pipeline into two strict serial stages—running `faster-whisper` across the entire batch first, persisting transcripts to disk keyed by file MD5, calling `gc.collect()` + `torch.cuda.empty_cache()`, and only then loading `Qwen2.5-VL-7B` (NF4 4-bit)—peak VRAM stays safely under 10.5GB with zero swap stalls.
- **Evidence & Metrics**: Typical 12GB VRAM budget: Stage 1 (`faster-whisper-medium` fp16) peaks at ~3.2GB; after `unload_model()`, VRAM drops to ~0.3GB; Stage 2 (`Qwen2.5-VL-7B-Instruct` NF4 + `max_pixels=1024*1024`) peaks at ~9.4GB.
- **High-Retention Hook**: Why does running two models one-by-one finish 3x faster than running them together on a 12GB GPU?
- **Cross-Domain Transfer**: Applies to any resource-constrained multi-model workflow (ASR -> VLM -> TTS -> Diffusion) where disk-backed checkpointing eliminates cold-start waste.
- **Source Provenance**: `sample_gpu_architecture_talk.mp4` (184.50s)
