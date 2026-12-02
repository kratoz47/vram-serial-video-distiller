# VRAM-Serial Video Distiller

A local-first batch video distillation pipeline engineered specifically for **12GB consumer GPUs (e.g., NVIDIA RTX 4070 Ti / RTX 3060 12GB)**. It transforms raw short-form and long-form video collections into two structured, deduplicated, append-only Markdown knowledge bases:

1. **Knowledge Bricks Master** — causal chains, frameworks, hooks, and evidence distilled from speech-heavy videos (Track A).
2. **Visual Style Bible & Atomic Shot Bank** — lighting formulas, color palettes, camera motion profiles, and reusable image/video generation prompts distilled from visual-first videos (Track B).

## Why 12GB Consumer GPU VRAM Serial Offloading?

Running `faster-whisper` (ASR) and a 7B Vision-Language Model (`Qwen2.5-VL-7B-Instruct`) simultaneously on a 12GB GPU causes CUDA out-of-memory errors or severe PCIe paging slowdowns. This pipeline enforces a **strict two-stage serial VRAM lifecycle** with disk-backed MD5 checkpointing:

```mermaid
flowchart LR
    V["Input Video Folder\n(.mp4 / .mov / .mkv)"] --> P["FFprobe + MD5 Hash\n(Incremental Dedup)"]
    P --> S1["Stage 1: faster-whisper (CUDA fp16)\nPeak ~3.2 GB VRAM"]
    S1 --> C1["Disk Cache\nstate/transcripts/<md5>.json"]
    C1 --> UN1["Hard VRAM Unload\ngc.collect() + cuda.empty_cache()"]

    UN1 --> RT{"Speech Density Router\n(chars/sec & folder hints)"}
    RT -- "Track A (Speech-Heavy)\n>= 1.5 chars/s" --> LLM["Text Reasoning LLM\n(DeepSeek / OpenAI-compat)"]
    RT -- "Track B / Hybrid (Visual / OCR)\n< 1.5 chars/s" --> VLM["Stage 2: Qwen2.5-VL-7B (NF4 4-bit)\nPeak ~9.4 GB VRAM"]

    VLM --> UN2["Hard VRAM Unload\nlocal_vlm.unload()"]
    LLM --> KB["Knowledge Bricks Master\n(Append-Only Markdown)"]
    UN2 --> VB["Visual Style Bible & Shot Bank\n(Append-Only Markdown + CSV Ledger)"]
```

### Core Engineering Highlights

- **Strict Serial VRAM Offloading (`asr.unload_model()` -> `local_vlm.unload()`)**: Guarantees only one heavy neural model occupies GPU memory at any time, keeping peak VRAM under 10.5GB on a 12GB card.
- **4-Bit NF4 Local VLM (`Qwen2.5-VL-7B-Instruct`)**: Uses `bitsandbytes` double-quantized NF4 + `float16` compute with configurable `VLM_MAX_PIXELS` to extract on-screen subtitles (OCR) and cinematic visual DNA across multi-frame keyframe grids—zero cloud vision API cost.
- **MD5 Incremental Deduplication**: Every video is fingerprinted before inference. Re-running the pipeline automatically skips already processed files and resumes seamlessly after interruptions.
- **Speech-Density Adaptive Routing**: Automatically classifies videos into Track A (knowledge/commentary), Track B (pure visual aesthetics), or Hybrid (burnt-in text / sparse narration) based on `chars/sec` thresholds.
- **Native Execution**: Designed for direct SSD + native CUDA execution without Docker or WSL2 overhead.

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Make sure `ffmpeg` and `ffprobe` are available on your `PATH`.

### 2. Configure Paths & Models

```bash
cp config.example.yaml config.yaml
cp .env.example .env
```

Edit `.env` or `config.yaml` to set:
- `DISTILLER_VIDEO_ROOT`: Directory containing your source videos
- `DISTILLER_OUTPUT_DIR`: Destination directory for the CSV ledger and Markdown masters
- `LOCAL_VLM_DIR`: Local path to `Qwen2.5-VL-7B-Instruct` weights
- `DEEPSEEK_API_KEY` (or fallback provider keys) for Track A structured text synthesis

Place your custom system prompt templates under `prompts/` (`brick_system.md`, `track_a_system.md`, `track_a_frames_system.md`, `track_b_local_vlm.md`, `track_b_vision_system.md`, `visual_bible_system.md`).

### 3. Run the Serial Pipeline

```bash
# Run Stage 1 (ASR) only across all new videos, then release VRAM
python src/pipeline.py --stage asr --all

# Run Stage 2 (4-bit VLM + LLM Distillation) across cached transcripts
python src/pipeline.py --stage vl --all

# Or run both stages sequentially with automatic VRAM offloading in between
python src/pipeline.py --all

# Pilot run (limit to 5 videos per stage)
python src/pipeline.py --pilot 5
```

## Sample Outputs

Sanitized output examples are provided under [`sample_output/`](sample_output/):
- [`sample_output/sample_knowledge_brick.md`](sample_output/sample_knowledge_brick.md) — Structured Knowledge Brick with causal chain, evidence, hook, and cross-domain transferability.
- [`sample_output/sample_visual_style_bible.json`](sample_output/sample_visual_style_bible.json) & [`sample_output/sample_visual_style_bible.md`](sample_output/sample_visual_style_bible.md) — Structured Visual Style Bible and atomic prompt table.

## Project Structure

```text
vram-serial-video-distiller/
├── src/
│   ├── config.py           # Unified env / .env / config.yaml loader
│   ├── probe.py            # FFprobe metadata extraction & MD5 fingerprinting
│   ├── asr.py              # Stage 1: faster-whisper CUDA ASR + hard VRAM unload
│   ├── frames.py           # Adaptive keyframe & contact-sheet extraction
│   ├── local_vlm.py        # Stage 2: Qwen2.5-VL-7B NF4 4-bit inference + unload
│   ├── llm.py              # Multi-provider text synthesis client
│   ├── distill.py          # Track A / Track B / Hybrid distillation orchestrator
│   ├── ledger.py           # Atomic CSV ledger writer
│   ├── masters.py          # Append-only Knowledge Bricks & Style Bible builders
│   ├── pipeline.py         # CLI entrypoint for serial two-stage execution
│   ├── rewrite_masters.py  # Master library re-synthesis utility
│   ├── selfcheck.py        # Environment & API connectivity diagnostics
│   ├── envload.py          # Zero-dependency .env loader
│   └── utils.py            # Atomic JSON I/O and logging helpers
├── tests/
│   └── smoke_test.py       # Offline routing & ledger smoke tests
├── sample_output/          # Sanitized Knowledge Brick & Visual Style Bible examples
├── config.example.yaml
├── .env.example
└── requirements.txt
```

## License

Released under the [MIT License](LICENSE).
