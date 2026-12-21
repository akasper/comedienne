# Comedienne

**Comedienne** is a Python CLI and [MCP](https://modelcontextprotocol.io/) server for AI agents. It takes a video URL (YouTube, Vimeo, or any `yt-dlp`-supported URL) or a local audio/video file and produces **timestamps** and **calibrated intensity scores** (`0.0–1.0`) for **laughter** and **applause**.

## Default: AudioSet AST (no server)

**Default backend:** `audioset` (also used for `--backend auto`). It runs
[`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)
locally via `transformers` + `torch` + `soundfile`. No Ollama required.

- **Device:** `mps` on Apple Silicon when available, else `cuda`, else `cpu` (`--device auto|mps|cuda|cpu`).
- **Defaults:** 6 s windows, 2 s hop; laughter threshold `0.10`, applause `0.15`; `--music-gate 0.35` rejects theme music (use `1.0` to disable).
- **Scores:** `confidence` is the raw AST probability; `intensity` blends a scaled AST score with loudness/duration from the RMS envelope.

Optional **[Ollama](https://ollama.com/)** backends (`--backend systemone` or `chat`) remain available for multimodal models.

Optional **target-speaker scanning** uses CPU `sherpa-onnx` (`pip install 'comedienne[speaker]'`). Optional RMS **pre-filter** (`--prefilter`) helps slow Ollama chat models.

**Chapter flags:** `--chapter` requires chapter metadata; if nothing matches (or the video has no chapters), analysis fails with a clear error. `--skip-chapter` on a chapter-less source logs a note and analyzes the full video. Chapter ranges intersect `--start` / `--end`. Event timestamps always refer to the original video timeline.

## Requirements

- Python 3.11+
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) and [ffmpeg](https://ffmpeg.org/) on `PATH`
- **AudioSet (default):** PyTorch + Transformers (installed with `comedienne`)
- **Ollama (optional):** `OLLAMA_HOST`, default `http://localhost:11434`; recommended **≥ 0.40.13** for chat audio

### Ollama models (optional backend)

| Model | Backend | Notes |
|--------|---------|--------|
| `d1-omni:600m`, `d1-omni:2b` | `systemone` | Calibrated `noul` probabilities |
| `gemma4:e2b`, `gemma4:e4b` | `chat` | JSON schema output (slower) |
| `lfm3-omni:2b` | `chat` | Gemma multimodal path |

Use `--backend systemone --model d1-omni:600m` (defaults: 10 s / 5 s windows, `min-confidence 0.5`).

## Installation

```bash
uv tool install "git+https://github.com/akasper/comedienne.git"
# pipx install "git+https://github.com/akasper/comedienne.git"

git clone https://github.com/akasper/comedienne.git && cd comedienne
uv sync --extra dev
```

## CLI usage

```bash
# Default AudioSet AST (JSON on stdout)
comedienne analyze "./sermon.wav" -o results.json

# Apple Silicon / explicit device
comedienne analyze ./sermon.wav --device mps --batch-size 32

# Stricter music rejection or disable gate
comedienne analyze ./sermon.wav --music-gate 0.25
comedienne analyze ./sermon.wav --music-gate 1.0

# Ollama alternative
comedienne analyze ./clip.wav --backend systemone --model d1-omni:600m

# Time slice (event times stay in original video seconds)
comedienne analyze ./long.wav --start 120 --end 180

# Chapter targeting
comedienne chapters "https://www.youtube.com/watch?v=VIDEO_ID"
comedienne analyze "https://youtu.be/VIDEO_ID" --chapter sermon

# Target-speaker pre-scan (optional extra)
comedienne analyze ./sermon.mp4 --speaker-ref ./pastor.wav

# Batch disk hygiene (400-sermon runs)
comedienne analyze URL --no-raw-cache --no-audio-cache

comedienne doctor          # ffmpeg, yt-dlp, torch/AST (Ollama optional)
comedienne self-test       # active backend probe
comedienne cache info
```

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `COMEDIENNE_BACKEND` | `auto` → audioset | `audioset`, `systemone`, `chat` |
| `COMEDIENNE_AUDIOSET_MODEL` | MIT AST HF id | Hugging Face model id |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama base URL |
| `OLLAMA_MODEL` | `d1-omni:600m` | Used when backend is Ollama |

## Output schema

Events include `confidence` (model probability), `intensity` (calibrated blend), `relative_db`, and for AudioSet often `music_prob` / `speech_prob`. `stats.targeting` summarizes chapter/speaker skips when used.

## MCP server

Tools include `analyze_video` (same flags as CLI: `backend`, `music_gate`, `no_audio_cache`, chapter/speaker params), `list_chapters`, `doctor`, `self_test`, `list_models`.

```json
{
  "mcpServers": {
    "comedienne": { "command": "comedienne-mcp" }
  }
}
```

## Development

```bash
uv sync --extra dev
ruff check src tests
pytest
```

## License

MIT