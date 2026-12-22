# Contributing to Comedienne

Thank you for helping improve Comedienne. This project is a Python CLI and MCP server for
finding laughter and applause timestamps in video and audio.

## Development setup

Requirements:

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or another PEP 517 installer
- [ffmpeg](https://ffmpeg.org/) and [yt-dlp](https://github.com/yt-dlp/yt-dlp) on your `PATH`
  for integration tests and real URL ingestion

Clone the repository and install dependencies:

```bash
git clone https://github.com/akasper/comedienne.git
cd comedienne
uv sync --extra dev
```

Optional target-speaker support (downloads `sherpa-onnx` speaker models on first use):

```bash
uv sync --extra dev --extra speaker
```

## Running checks

Lint and test the same way CI does:

```bash
uv run ruff check src tests
uv run pytest
```

With coverage (optional):

```bash
uv run pytest --cov=comedienne
```

## Manual smoke tests

Verify local tooling before analyzing long videos:

```bash
uv run comedienne doctor
uv run comedienne self-test
```

`doctor` checks `ffmpeg`, `yt-dlp`, PyTorch/AST availability, and optional Ollama.
`self-test` runs a short probe against the active backend.

## Pull requests

1. Fork the repo and create a branch from `main`.
2. Keep changes focused; include tests when behavior changes.
3. Run `ruff check src tests` and `pytest` before opening the PR.
4. Update `CHANGELOG.md` under **Unreleased** for user-visible changes (we cut releases
   from Keep a Changelog sections).
5. Describe what you tested (CLI flags, backends, platforms) in the PR body.

## Scope notes

- Default analysis uses the Hugging Face AudioSet AST model (~345 MB on first run).
- Event timestamps always refer to the **original** video timeline, even with `--start`
  / `--end` or chapter filters.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.