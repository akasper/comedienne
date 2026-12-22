# Comedienne

[![CI](https://github.com/akasper/comedienne/actions/workflows/ci.yml/badge.svg)](https://github.com/akasper/comedienne/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![MCP](https://img.shields.io/badge/MCP-stdio-purple.svg)](https://modelcontextprotocol.io/)

**Comedienne** finds **laughter** and **applause** in video and audio—locally, with calibrated timestamps—for AI agents, researchers, and editors working on sermons, stand-up, podcasts, and keynotes. Default backend is on-device **AudioSet AST** (no API keys, no Ollama required).

<!-- mcp-name: io.github.akasper/comedienne -->

## 30-second quickstart

```bash
# Zero-install (after PyPI publish)
uvx --from comedienne comedienne doctor
uvx --from comedienne comedienne analyze "https://youtu.be/VIDEO_ID" -o results.json

# Installed tool
uv tool install comedienne
uv tool install 'comedienne[speaker]'   # optional target-speaker pre-scan

# Until the first PyPI release
uv tool install "git+https://github.com/akasper/comedienne.git"
```

Apple Silicon tip: add `--device mps --batch-size 32` for faster AST inference.

## Example output

Input:

```bash
uvx --from comedienne comedienne analyze \
  "https://www.youtube.com/watch?v=dQw4w9WgXcQ" \
  --start 42 --end 120 -o sample.json
```

Excerpt of `sample.json` (fields abbreviated):

```json
{
  "schema_version": "1.0",
  "video": { "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "title": "…" },
  "backend": "audioset",
  "model": "MIT/ast-finetuned-audioset-10-10-0.4593",
  "events": [
    {
      "type": "laughter",
      "start_sec": 58.24,
      "end_sec": 61.02,
      "duration_sec": 2.78,
      "confidence": 0.412,
      "intensity": 0.685,
      "relative_db": -8.4,
      "music_prob": 0.05,
      "speech_prob": 0.71,
      "notes": ""
    }
  ]
}
```

Review in a browser: [youtube.com/watch?v=dQw4w9WgXcQ&t=58](https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=58)

## Hardware and speed (AudioSet default)

Rough wall-clock for **full-video** AST on a single machine (varies with hop/window and I/O):

| Device | Typical hardware | ~83 min video |
|--------|------------------|---------------|
| **mps** | Apple Silicon (M-series) | ~44–104 s |
| **cuda** | NVIDIA GPU | Often faster than MPS on long files |
| **cpu** | x86_64 / ARM server | Slowest; usable for short clips |

Use `comedienne analyze … --device mps` on Mac, or `--device cuda` when CUDA is available.

## Default model

| Item | Value |
|------|--------|
| Model | [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) |
| Size | ~345 MB download on first run (cached by Hugging Face) |
| License | BSD-3-Clause (model weights) |
| Windows | 6 s window, 2 s hop; laughter threshold 0.10, applause 0.15 |
| Music gate | `--music-gate 0.35` (use `1.0` to disable) |

## Requirements

- **Python** 3.11+
- **[ffmpeg](https://ffmpeg.org/)** and **[yt-dlp](https://github.com/yt-dlp/yt-dlp)** on `PATH`
- **PyTorch + Transformers** (installed with `comedienne`)
- **Optional:** [Ollama](https://ollama.com/) for `--backend systemone` or `chat`
- **Optional:** `comedienne[speaker]` (`sherpa-onnx`, CPU) for `--speaker-ref` / `--speaker-ref-range`

## Features

- **AudioSet AST** default (`--backend auto` → `audioset`); optional Ollama multimodal backends
- **YouTube chapters** — `comedienne chapters URL`, `--chapter`, `--skip-chapter` (strict matching)
- **Target-speaker scanning** — analyze only when the enrolled speaker is talking
- **URL slicing** — `--start` / `--end` with timestamps on the original timeline
- **Batch disk hygiene** — `--no-raw-cache` and `--no-audio-cache` for 400+ video runs
- **CLI + MCP** — same analysis surface for scripts and tool-using agents

## CLI usage

```bash
comedienne analyze ./talk.wav -o results.json
comedienne analyze ./talk.wav --device mps --music-gate 0.25
comedienne analyze "URL" --chapter sermon --skip-chapter worship
comedienne analyze URL --speaker-ref ./host.wav --no-raw-cache --no-audio-cache
comedienne doctor
comedienne self-test
```

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `COMEDIENNE_BACKEND` | `auto` | `audioset`, `systemone`, `chat` |
| `COMEDIENNE_AUDIOSET_MODEL` | MIT AST id | Hugging Face model id |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama base URL |
| `OLLAMA_MODEL` | `d1-omni:600m` | When backend uses Ollama |

## MCP server

Run:

```bash
uvx --from comedienne comedienne-mcp
```

**Cursor** — `.cursor/mcp.json` or settings:

```json
{
  "mcpServers": {
    "comedienne": {
      "command": "uvx",
      "args": ["--from", "comedienne", "comedienne-mcp"]
    }
  }
}
```

**Claude Desktop** — `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "comedienne": {
      "command": "uvx",
      "args": ["--from", "comedienne", "comedienne-mcp"]
    }
  }
}
```

**Claude Code** — project or user MCP config with the same `command` / `args`.

Tools: `analyze_video` (CLI-equivalent flags), `list_chapters`, `doctor`, `self_test`, `list_models`.

Registry manifest: [`server.json`](server.json) (`io.github.akasper/comedienne`).

## For AI agents

| Resource | Path |
|----------|------|
| Agent skill | [`skills/comedienne/SKILL.md`](skills/comedienne/SKILL.md) |
| LLM overview | [`llms.txt`](llms.txt) |
| MCP registry | [`server.json`](server.json) |

## Development

```bash
git clone https://github.com/akasper/comedienne.git && cd comedienne
uv sync --extra dev
uv run ruff check src tests
uv run pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Release history: [CHANGELOG.md](CHANGELOG.md).

## License

MIT — see [LICENSE](LICENSE).