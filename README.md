# Multimodal Inference with llama.cpp

> Run inference on text combined with images or audio using GGUF language models and CLIP-based multimodal projectors via llama.cpp.

## Overview

### What is this?

This workflow enables language models to understand and respond to visual and audio content alongside text. It combines a main language model (in GGUF format) with a multimodal projector that encodes images or audio into the model's embedding space, allowing the model to "see" images and "hear" audio while generating text responses.

### Why use this?

Without multimodal inference, language models can only process text. If you need a model to describe a photograph, answer questions about a diagram, read text from a screenshot, or transcribe audio, you need a way to feed that media into the model. This workflow handles the complete pipeline: loading both models, preprocessing media files, encoding them through a CLIP-based projector, and running the generation loop.

### When to use this?

Use this when you need a locally-running language model to process non-text inputs. This is appropriate for:

**Example use cases:**
- **Image captioning** — Generate descriptions of photographs, artwork, or screenshots
- **Visual question answering** — Ask specific questions about image content ("How many people are in this photo?")
- **Document understanding** — Extract information from scanned documents, charts, or diagrams
- **Audio transcription/analysis** — Process speech or audio content (with supported models)
- **Multi-image comparison** — Compare or reason across multiple images in a single prompt

**Supported model architectures:**
- LLaVA 1.5 / 1.6 / NeXT
- Gemma 3
- Qwen2-VL / Qwen2.5-VL
- MiniCPM-V
- GraniteVision
- MobileVLM
- Moondream2
- Pixtral 12B
- InternVL 2.5 / 3
- Ultravox (audio), Qwen2-Audio

---

## Quick Start

### Prerequisites

- Python 3.10+
- A C compiler (for building llama-cpp-python) or a pre-built wheel
- A GGUF language model with multimodal support
- The corresponding multimodal projector (mmproj) GGUF file
- GPU recommended for acceptable inference speed

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ggml-org-llama-cpp-multimodal-inference.git
cd workflow-ggml-org-llama-cpp-multimodal-inference
pip install -r requirements.txt
```

For GPU acceleration with CUDA:

```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

### Download Models

```bash
# List available GGUF files in a HuggingFace repo
python scripts/download_models.py \
    --repo "mys/ggml_llava-v1.5-7b" \
    --list-files

# Download both model and projector
python scripts/download_models.py \
    --repo "mys/ggml_llava-v1.5-7b" \
    --output-dir models/
```

### Basic Usage

```bash
# Describe an image
python scripts/run_inference.py \
    --model-path models/ggml-model-q4_k.gguf \
    --mmproj-path models/mmproj-model-f16.gguf \
    --image photo.jpg \
    --prompt "Describe this image in detail."

# Interactive chat about images
python scripts/interactive_chat.py \
    --model-path models/ggml-model-q4_k.gguf \
    --mmproj-path models/mmproj-model-f16.gguf \
    --image photo.jpg
```

---

## Project Structure

```
workflow-ggml-org-llama-cpp-multimodal-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default inference configuration
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── model_loader.py       # GGUF language model loading
│   │   └── projector_loader.py   # CLIP multimodal projector loading
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predictor.py          # End-to-end inference pipeline
│   ├── media/
│   │   ├── __init__.py
│   │   ├── image_processor.py    # Image loading, resizing, encoding
│   │   └── audio_processor.py    # Audio loading and resampling
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML configuration management
│       └── download.py           # HuggingFace model downloading
├── scripts/
│   ├── run_inference.py          # Single-shot inference entry point
│   ├── interactive_chat.py       # Interactive multimodal chat
│   └── download_models.py        # Model download utility
└── tests/
    ├── __init__.py
    ├── test_config.py            # Configuration tests
    └── test_image_processor.py   # Image processing tests
```

**Why this structure?**

This is an inference/serving workflow, so the code is organized around the inference pipeline: models (loading), media (preprocessing), and inference (orchestration). The `scripts/` directory provides clear entry points, while `config/` keeps runtime parameters separate from code. This separation makes it straightforward to swap models, adjust parameters, or extend media support without modifying the core pipeline.

---

## Configuration

All parameters can be set via YAML config file, CLI arguments, or both (CLI overrides YAML).

### Using a Config File

```bash
python scripts/run_inference.py \
    --config config/default.yaml \
    --image photo.jpg \
    --prompt "What is in this image?"
```

Edit `config/default.yaml` to set your default model paths and preferred sampling parameters.

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| `model.model_path` | `--model-path` | Path to GGUF language model | (required) |
| `projector.mmproj_path` | `--mmproj-path` | Path to mmproj GGUF | (required) |
| `model.n_gpu_layers` | `--n-gpu-layers` | GPU layers (-1 = all) | `-1` |
| `context.n_ctx` | `--n-ctx` | Context window size | `4096` |
| `context.n_batch` | `--n-batch` | Batch size | `2048` |
| `sampling.temperature` | `--temperature` | Sampling temperature | `0.1` |
| `sampling.top_k` | `--top-k` | Top-k sampling | `40` |
| `sampling.top_p` | `--top-p` | Top-p sampling | `0.95` |
| `sampling.n_predict` | `--max-tokens` | Max tokens to generate | `512` |
| `sampling.seed` | `--seed` | Random seed (-1 = random) | `-1` |

---

## Detailed Usage

### Step-by-Step Guide

**1. Obtain compatible models**

You need two GGUF files: the language model and its matching multimodal projector (mmproj). These must be from the same model family.

```bash
python scripts/download_models.py --repo "mys/ggml_llava-v1.5-7b" --output-dir models/
```

**2. Run single-shot inference**

```bash
python scripts/run_inference.py \
    --model-path models/ggml-model-q4_k.gguf \
    --mmproj-path models/mmproj-model-f16.gguf \
    --image photo.jpg \
    --prompt "Describe what you see in this image."
```

**3. Run with multiple images**

```bash
python scripts/run_inference.py \
    --model-path models/model.gguf \
    --mmproj-path models/mmproj.gguf \
    --image img1.jpg --image img2.jpg \
    --prompt "Compare these two images."
```

**4. Run with streaming output**

```bash
python scripts/run_inference.py \
    --model-path models/model.gguf \
    --mmproj-path models/mmproj.gguf \
    --image photo.jpg \
    --prompt "Describe this image." \
    --stream
```

**5. Interactive chat mode**

```bash
python scripts/interactive_chat.py \
    --model-path models/model.gguf \
    --mmproj-path models/mmproj.gguf \
    --image photo.jpg
```

During interactive chat, use these commands:
- `/image <path>` — Load a new image
- `/clear` — Reset conversation
- `/quit` — Exit

### Advanced Options

**Context size:** Images consume many tokens in the context window (typically hundreds per image). For multiple images or long conversations, increase the context size:

```bash
python scripts/run_inference.py --n-ctx 8192 ...
```

**GPU offloading:** Use `--n-gpu-layers -1` to offload all layers to GPU (default), or specify a number to partially offload:

```bash
python scripts/run_inference.py --n-gpu-layers 20 ...
```

**Flash attention:** Enable flash attention for reduced memory usage:

```bash
python scripts/run_inference.py --flash-attn ...
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures. Run a linter with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [llama.cpp repository](https://github.com/ggml-org/llama.cpp) — The underlying C/C++ inference engine
- [llama.cpp multimodal documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md) — Supported models and usage
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) — Python bindings for llama.cpp
- [CLIP paper](https://arxiv.org/abs/2103.00020) — The vision encoder architecture used by multimodal projectors
- [LLaVA paper](https://arxiv.org/abs/2304.08485) — Visual instruction tuning approach

---

## License

MIT License
