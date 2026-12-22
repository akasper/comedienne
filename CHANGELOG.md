# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2025-12-22

### Added

- **AudioSet AST default backend** — local laughter/applause detection with
  [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)
  via PyTorch and Transformers (no Ollama required).
- **Music gating** (`--music-gate`) to reject theme music and beds that look like
  laughter/applause in AST scores.
- **YouTube chapter filtering** (`--chapter`, `--skip-chapter`) with `comedienne chapters`
  helper and strict behavior when patterns do not match.
- **Target-speaker scanning** with optional `comedienne[speaker]` (`sherpa-onnx` on CPU):
  `--speaker-ref`, `--speaker-ref-range`, threshold, pad, and stride controls.
- **URL time slicing** (`--start` / `--end`) with event timestamps preserved on the
  original video timeline.
- **Disk hygiene flags** for large batches: `--no-raw-cache` and `--no-audio-cache`.
- **CLI** — `analyze`, `doctor`, `self-test`, `cache`, `chapters`, `models`, `benchmark`.
- **MCP stdio server** (`comedienne-mcp`) exposing `analyze_video`, `list_chapters`,
  `doctor`, `self_test`, and `list_models`.
- Optional **Ollama** backends (`systemone`, `chat`) and RMS pre-filter for slow chat models.

### Changed

- Default backend resolves to AudioSet (`auto` → `audioset`) with Apple Silicon `mps`,
  CUDA, or CPU device selection.

[1.0.0]: https://github.com/akasper/comedienne/releases/tag/v1.0.0