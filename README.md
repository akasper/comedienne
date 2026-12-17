# Comedienne

**Comedienne** is a Python CLI and [MCP](https://modelcontextprotocol.io/) server for AI agents. It takes a video URL (YouTube, Vimeo, or any `yt-dlp`-supported URL) or a local audio/video file and produces **timestamps** and **calibrated intensity scores** (`0.0–1.0`) for **laughter** and **applause**.

All ML classification runs **strictly through [Ollama](https://ollama.com/)** on your machine. Optional **signal-processing pre-filtering** (RMS, spectral flatness) uses `numpy` / `scipy` only. Optional **target-speaker scanning** uses CPU-only `sherpa-onnx` speaker embeddings (`pip install 'comedienne[speaker]'`) to skip other speakers/music before Ollama runs. Pre-filtering is **off by default** so fast `systemone` models scan every window; turn it on with `--prefilter` when using slower chat models to skip steady speech.

**Chapter flags:** `--chapter` requires chapter metadata; if nothing matches (or the video has no chapters), analysis fails with a clear error. `--skip-chapter` on a video with no chapters logs a note in output metadata and analyzes the full video. Chapter ranges compose with `--start` / `--end` by intersection. Event timestamps always refer to the original video timeline.

## Requirements

- Python 3.11+
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) and [ffmpeg](https://ffmpeg.org/) on `PATH`
- Ollama (`OLLAMA_HOST`, default `http://localhost:11434`)
- Recommended Ollama **≥ 0.40.13** for multimodal audio via chat

### Recommended Ollama models

**Default:** `d1-omni:600m` (auto-selects the `systemone` backend). On Apple Silicon it is typically ~30× faster than `gemma4:e2b` for 10-second windows.

| Model | Backend | Notes |
|--------|---------|--------|
| `d1-omni:600m`, `d1-omni:2b` | `systemone` (`/v1/systemone`) | Calibrated `noul` probabilities per clip |
| `gemma4:e2b`, `gemma4:e4b` | `chat` (`/api/chat`) | JSON schema output (opt-in; slower) |
| `lfm3-omni:2b` | `chat` | Same as Gemma multimodal path |

### Ollama audio caveat (chat models)

For multimodal chat models, Ollama currently expects audio in the **`images`** field as base64 WAV — the `audio` field can be **silently ignored** in older builds ([ollama/ollama#19378](https://github.com/ollama/ollama/issues/19378)). Comedienne follows the working `images` encoding path. Run `comedienne self-test` to confirm your model actually processes audio.

## Installation

```bash
# uv (recommended)
uv tool install "git+https://github.com/akasper/comedienne.git"

# pipx
pipx install "git+https://github.com/akasper/comedienne.git"

# development
git clone https://github.com/akasper/comedienne.git
cd comedienne
uv sync --extra dev
```

## CLI usage

```bash
# Analyze a sermon (JSON on stdout; default model d1-omni:600m)
comedienne analyze "https://www.youtube.com/watch?v=VIDEO_ID" \
  --output results.json

# Local file / benchmark clip
comedienne analyze ./clips/sample.wav --window 10 --hop 5

# YouTube with browser cookies (rate limits)
comedienne analyze "https://www.youtube.com/watch?v=VIDEO_ID" \
  --cookies-from-browser chrome

# Time slice: download/normalize only the section; event times stay in original video seconds
comedienne analyze ./long.wav --start 120 --end 180

# Chapter targeting (yt-dlp metadata; no download for `chapters` subcommand)
comedienne chapters "https://www.youtube.com/watch?v=VIDEO_ID"
comedienne analyze "https://www.youtube.com/watch?v=VIDEO_ID" --chapter sermon --chapter q-a

# Skip intros/music chapters, then analyze the rest
comedienne analyze ./service.mp4 --skip-chapter worship --skip-chapter announcements

# Target-speaker pre-scan (optional: pip install 'comedienne[speaker]')
comedienne analyze ./sermon.mp4 --speaker-ref ./dr_george.wav --speaker-threshold 0.55
comedienne analyze ./sermon.mp4 --speaker-ref-range 12:10-12:40 --speaker-pad 15

# Optional pre-filter (skips quiet windows) — useful with slow chat models
comedienne analyze ./long.wav --prefilter --model gemma4:e2b

# Large batches: skip persisting full yt-dlp downloads (normalized audio + windows still cached)
comedienne analyze "https://www.youtube.com/watch?v=VIDEO_ID" --no-raw-cache

# Inspect or clear on-disk cache (raw/, audio/, windows/)
comedienne cache info
comedienne cache clear
comedienne cache clear --raw-only

# List models (audio-capable highlighted)
comedienne models

# Environment check + tiny WAV inference probe
comedienne self-test

# Benchmark labeled manifest
comedienne benchmark examples/benchmark_manifest.example.json \
  --models d1-omni:600m,gemma4:e2b
```

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama base URL |
| `OLLAMA_MODEL` | `d1-omni:600m` | Default model |
| `COMEDIENNE_BACKEND` | `auto` | `auto`, `systemone`, or `chat` |

### Intensity calibration

Final event intensity combines three terms (weights configurable in `AnalyzeParams.intensity_weights`):

1. **Model score** — Ollama laughter/applause probability (`0–1`)
2. **Relative loudness** — peak RMS in the event vs. the video baseline speaking level (dBFS), normalized (~12 dB → 1.0)
3. **Duration** — longer reactions score slightly higher (saturates ~8 s)

Output is clamped to `0.0–1.0`.

## Output schema

```json
{
  "schema_version": "1.0",
  "video": {
    "url": "...",
    "id": "...",
    "title": "...",
    "uploader": "...",
    "duration_sec": 3120.5,
    "extractor": "youtube"
  },
  "model": "d1-omni:600m",
  "backend": "systemone",
  "params": { "window_sec": 10.0, "hop_sec": 5.0, "...": "..." },
  "stats": {
    "total_windows": 624,
    "prefiltered_windows": 118,
    "elapsed_sec": 412.3
  },
  "events": [
    {
      "type": "laughter",
      "start_sec": 412.3,
      "end_sec": 417.8,
      "duration_sec": 5.5,
      "intensity": 0.74,
      "confidence": 0.88,
      "relative_db": 4.2,
      "notes": "congregation laughter"
    }
  ]
}
```

## MCP server (agents)

Stdio MCP server — logs go to **stderr** only.

```json
{
  "mcpServers": {
    "comedienne": {
      "command": "comedienne-mcp"
    }
  }
}
```

Tools:

- `analyze_video(url, model?, min_confidence?, window_sec?, hop_sec?, use_prefilter?, start_sec?, end_sec?, no_raw_cache?, chapters?, skip_chapters?, speaker_ref?, speaker_ref_range?, speaker_threshold?, speaker_pad_trailing?, speaker_stride?)`
- `list_chapters(url)` — chapter metadata without downloading audio
- `list_models(ollama_host?)`
- `self_test(model?, ollama_host?)`

## Caching & resume

Caches live under the platform cache dir (override with `--cache-dir`):

| Subdir | Contents |
|--------|-----------|
| `raw/` | Full **compressed** yt-dlp audio (m4a/webm/opus, etc.) keyed by URL — reused across `--start`/`--end` slices on the same link |
| `audio/` | Normalized 16 kHz mono WAV used for analysis |
| `windows/` | Per-window Ollama classification JSON |

Window keys include source fingerprint, model, window/hop, and backend — interrupted long runs resume without redoing finished windows.

- `--no-raw-cache` — download to a temp dir only; do not populate `raw/` (helpful for hundreds of one-off URLs).
- `--no-cache` — disables all cache reads/writes (including `raw/`).
- `comedienne cache info` / `comedienne cache clear` — size and cleanup (`--raw-only` clears just `raw/`).

## Benchmark manifest

See `examples/benchmark_manifest.example.json`. Each item has a `source` (URL or path) and `labels` with `type`, `start_sec`, `end_sec`, and optional `intensity`. The benchmark reports precision/recall/F1 (IoU ≥ 0.3), intensity MAE/correlation, and per-window latency estimates.

## Development

```bash
uv sync --extra dev
ruff check src tests
pytest
```

## License

MIT