# Qwen3-Aligner wgpu

**Qwen3-ForcedAligner forced alignment in Rust with wgpu.**

[![GitHub stars](https://img.shields.io/github/stars/eclipse005/qwen3-aligner-wgpu?style=flat-square&logo=github&color=f59e0b)](https://github.com/eclipse005/qwen3-aligner-wgpu/stargazers) [![GitHub forks](https://img.shields.io/github/forks/eclipse005/qwen3-aligner-wgpu?style=flat-square&logo=github)](https://github.com/eclipse005/qwen3-aligner-wgpu/network/members) [![Build](https://img.shields.io/github/actions/workflow/status/eclipse005/qwen3-aligner-wgpu/build.yml?branch=master&style=flat-square&label=build)](https://github.com/eclipse005/qwen3-aligner-wgpu/actions/workflows/build.yml) [![License](https://img.shields.io/github/license/eclipse005/qwen3-aligner-wgpu?style=flat-square&color=16a34a)](LICENSE)

[![Windows](https://img.shields.io/badge/Windows-x64-0078D6?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTAsMEgxMS4zNzdWMTEuMzcySDBaTTEyLjYyMywwSDI0VjExLjM3MkgxMi42MjNaTTAsMTIuNjIzSDExLjM3N1YyNEgwWm0xMi42MjMsMEgyNFYyNEgxMi42MjMiLz48L3N2Zz4%3D)](#install) [![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon-111111?style=flat-square&logo=apple&logoColor=white)](#install) [![Linux](https://img.shields.io/badge/Linux-x86__64-FCC624?style=flat-square&logo=linux&logoColor=111111)](#install)

**English** · [简体中文](README.zh-CN.md)

A lightweight, cross-platform Rust implementation of [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) (from the official [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) project), using [wgpu](https://github.com/gfx-rs/wgpu) for GPU acceleration.

The goal is simple: given audio **and** its transcript, produce the start and end time of every word or character — **locally and natively**, without Python or vendor-specific GPU runtimes. The entire alignment is a single forward pass.

### Features

* 🦀 Pure Rust
* 🎮 GPU acceleration with wgpu
* 🌍 Cross-platform GPU support
* 🖥️ Windows / macOS / Linux
* ⚡ CPU fallback
* 📦 Offline local inference
* ⏱️ Word-level start / end timestamps
* 🗣️ 11 languages
* 🇯🇵 Japanese word segmentation built in
* 🎯 Optional Local Head: 10 ms boundaries instead of the 80 ms grid
* 🧩 CLI + Rust library

### Install

As a Cargo dependency:

```toml
[dependencies]
qwen3-aligner-wgpu = { git = "https://github.com/eclipse005/qwen3-aligner-wgpu.git" }
```

Or build the CLI from source:

```bash
git clone https://github.com/eclipse005/qwen3-aligner-wgpu.git
cd qwen3-aligner-wgpu
cargo build --release        # target/release/align
```

| Feature | Description |
|---------|-------------|
| `ja` (on by default) | Japanese word segmentation via a pure-Rust nagisa compiled into the binary. Disabling it keeps every other language working; only Japanese requests return an error |

### Model download

Weights are **not** included in this repository. Download the checkpoint whose name ends in **`-hf`** from ModelScope (rights remain with the original authors):

```python
from modelscope import snapshot_download
snapshot_download('Qwen/Qwen3-ForcedAligner-0.6B-hf',
                  local_dir='models/Qwen3-ForcedAligner-0.6B')
```

ModelScope hosts two repos under the same name — use the one ending in `-hf`; the other uses the old layout and cannot be loaded.

### Quick Start

```bash
align --audio speech.wav --text "hello world" --language English
align --audio speech.wav --text transcript.txt --language English --output out.json
```

Each result item carries `text`, `start_time` and `end_time` in seconds. Only WAV is supported; 16 kHz mono is the model's native rate and other sample rates are converted automatically. Timestamp granularity follows the tokenization: Japanese by morpheme, Chinese per character, Korean per space-separated chunk, everything else per whitespace-delimited word.

| Option | Description |
|--------|-------------|
| `--audio <file>` | Audio file (WAV) |
| `--text <file/text>` | Transcript: an existing path is read as a file, otherwise the argument is used as text |
| `--language <name>` | Language such as `English`, `Chinese`; Japanese and Korean rely on it for tokenization |
| `--output <json>` | Write results as JSON; without it, results print as `word<TAB>start<TAB>end` |
| `--model <dir>` | Model directory (or the `QALIGN_MODEL` environment variable) |
| `--device <name>` | `auto` (default: discrete GPU, then integrated, else CPU), `cpu`, `gpu` (discrete then integrated, error if none opens), or `vulkan[:i]` / `dx12` / a name substring |
| `--dtype <f16\|bf16>` | Storage format for 16-bit weights and activations. Defaults to `f16`, which reproduces the reference implementation most closely; `bf16` is accepted for checkpoints stored that way |
| `--local-head <auto\|on\|off>` | Run the Local Head shipped next to the checkpoint (`<model>/local_head/`), refining every boundary to 10 ms. `auto` (default) runs it when present |
| `--list-devices` | List the devices usable on this machine |

### Library

```rust
use qwen3_aligner_wgpu::align_inference::Aligner;
use qwen3_aligner_wgpu::gpu::Backend;

let mut aligner = Aligner::load_backend(Backend::parse("auto")?, std::path::Path::new("model"))?;
let items = aligner.align(std::path::Path::new("speech.wav"), "hello world", Some("English"))?;
for it in &items {
    println!("{:.3}s - {:.3}s  {}", it.start_time, it.end_time, it.text);
}
```

`AlignItem` carries `text`, `start_time` and `end_time` (seconds). `align` takes `&mut self` — one instance performs one alignment at a time. Also available: `align_samples` for in-memory 16 kHz mono audio, `align_with_raw` for the pre-fix raw timestamps, `load_with_dtype` to select the 16-bit storage format, `set_local_head_enabled` / `local_head` / `local_head_enabled` for the refinement stage, and `split_words` / `decode_timestamps` / `fix_timestamps` for pipeline-level control. See `cargo doc` for the full API.

### Why wgpu?

Instead of relying on CUDA, ROCm, or other vendor-specific runtimes, this project uses **wgpu** as a unified GPU abstraction.

This makes it possible to build a single Rust-based alignment runtime for different platforms and GPU vendors.

### Project Status

🚧 **Active development**

Performance and hardware compatibility are still being actively optimized and tested across different GPUs.

### Related

* [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) — the official model project
* [wgpu](https://github.com/gfx-rs/wgpu)
* [qwen3-asr-wgpu](https://github.com/eclipse005/qwen3-asr-wgpu) — speech recognition (transcription)

### License

Apache-2.0. The resampler under `third_party/soxr` is LGPL-2.1-or-later; see that directory for details.

This repository is an **independent Rust inference implementation** for loading and running the officially released Qwen3-ForcedAligner weights — not an official Alibaba / Qwen release, and not affiliated with the original authors. Model weights remain under the terms of their respective owners.
