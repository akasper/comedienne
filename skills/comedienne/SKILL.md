---
name: comedienne
description: Analyze video corpora (sermons, stand-up, podcasts, keynotes) for laughter and applause timestamps with local AudioSet AST, optional target-speaker filtering, chapter slicing, music gating, and MCP or CLI integration.
---

# Comedienne agent workflow

Use **Comedienne** when you need reliable **laughter**, **applause**, and crowd-reaction **timestamps** (with calibrated intensities) from YouTube/Vimeo/local media—especially long corpora where cloud transcription alone misses audience energy.

## 1. Preflight

```bash
uvx --from comedienne comedienne doctor
uvx --from comedienne comedienne self-test
```

Confirm `ffmpeg`, `yt-dlp`, and PyTorch/AST are available. Ollama is optional unless you switch backends.

## 2. Install (pick one)

**Zero-install (recommended for agents):**

```bash
uvx --from comedienne comedienne analyze "https://youtu.be/VIDEO_ID" -o out.json
```

**Persisted tool install:**

```bash
uv tool install comedienne
# target-speaker pre-scan (sherpa-onnx, CPU):
uv tool install 'comedienne[speaker]'
```

**Device selection (AudioSet default):**

- Apple Silicon: `--device mps` (often fastest on laptop)
- NVIDIA: `--device cuda`
- Fallback: `--device cpu` or `auto`

```bash
uvx --from comedienne comedienne analyze ./talk.mp4 --device mps --batch-size 32 -o out.json
```

## 3. Target-speaker filtering

Skip host intros, music segments, and other speakers by enrolling the voice you care about:

```bash
uvx --from 'comedienne[speaker]' comedienne analyze ./sermon.mp4 \
  --speaker-ref ./pastor_sample.wav \
  --speaker-threshold 0.55 \
  -o out.json
```

Enroll from the same video:

```bash
uvx --from 'comedienne[speaker]' comedienne analyze "https://youtu.be/ID" \
  --speaker-ref-range "45:00-45:30" \
  -o out.json
```

Only windows overlapping the enrolled speaker are scanned for laughter/applause.

## 4. Large batches (400+ videos)

Avoid filling disk with intermediate downloads and normalized audio:

```bash
uvx --from comedienne comedienne analyze "URL" \
  --no-raw-cache --no-audio-cache \
  -o "./results/$(slug).json"
```

Pair with chapter filters when metadata exists:

```bash
uvx --from comedienne comedienne chapters "https://youtu.be/ID"
uvx --from comedienne comedienne analyze "URL" --chapter "sermon" --skip-chapter "worship"
```

## 5. Music gate and transcript pairing

Theme music can false-trigger AST. Default `--music-gate 0.35` suppresses music-heavy windows; disable with `--music-gate 1.0`.

After analysis:

1. Sort events by `intensity` or `confidence`.
2. Join `start_sec` / `end_sec` to caption or transcript lines at the same timestamps.
3. Build YouTube review links: `https://www.youtube.com/watch?v=ID&t=SECS`.

## 6. MCP server for tool-using agents

**Cursor / Claude Desktop / Claude Code (stdio):**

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

With target-speaker support:

```json
{
  "mcpServers": {
    "comedienne": {
      "command": "uvx",
      "args": ["--from", "comedienne[speaker]", "comedienne-mcp"]
    }
  }
}
```

MCP tools: `analyze_video`, `list_chapters`, `doctor`, `self_test`, `list_models`.

## 7. Output

JSON document `schema_version: "1.0"` with `events[]` entries:

- `type`: `laughter` | `applause`
- `start_sec`, `end_sec`, `duration_sec` (original timeline)
- `confidence` (model probability), `intensity` (calibrated blend)
- `relative_db`; AudioSet often adds `music_prob`, `speech_prob`

See repository `llms.txt` and `README.md` for full flag lists.