# AutoClip Core

**AutoClip Core** is an open-source local CLI for video editing by **Brandon Mendoza**. It runs entirely on your machine — no cloud API keys required.

It uses **faster-whisper** for transcription, **ffmpeg** for filler and pause cuts, and deterministic viral-style heuristics to suggest hooks and clip boundaries.

Contributions, issues, and pull requests are welcome.

## Quick start

1. **Install dependencies** — Python 3.11+, ffmpeg on your `PATH`, and ~2 GB RAM for the default Whisper `base` model.
2. **Install AutoClip** (from the repo root):

   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -e .
   ```

3. **Run a command** on any video or audio file:

   ```bash
   # Full edit: transcribe, remove fillers/pauses, export MP4 + sidecar files
   autoclip process my-video.mp4 -o edited.mp4 --remove-fillers --max-pause 2.0

   # Transcribe only
   autoclip transcribe my-video.mp4 -o transcript.json

   # See all options
   autoclip --help
   autoclip process --help
   ```

See [Usage](#usage) below for every command and flag.

## Requirements

| Dependency | Version | Notes |
|------------|---------|--------|
| **Python** | 3.11+ | Required for install and runtime |
| **ffmpeg** | 5+ | Must be on `PATH` (`ffmpeg` and `ffprobe`) |
| **RAM** | ~2 GB+ | For default Whisper `base` model on CPU |

### Install ffmpeg

**macOS (Homebrew):**

```bash
brew install ffmpeg
```

**Ubuntu / Debian:**

```bash
sudo apt update && sudo apt install -y ffmpeg
```

**Windows:** Install from [ffmpeg.org](https://ffmpeg.org/download.html) or `winget install Gyan.FFmpeg`, then ensure `ffmpeg` is on your PATH.

Verify:

```bash
ffmpeg -version
ffprobe -version
```

## Install AutoClip

From the repository root:

```bash
# Use Python 3.11+ (not the macOS system Python 3.9 if present)
python3.11 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

Optional dev dependencies:

```bash
pip install -e ".[dev]"
```

## Usage

AutoClip is a single `autoclip` command with subcommands. Run `autoclip --help` or `autoclip <command> --help` for full option lists.

```bash
autoclip --help
autoclip --version
```

### Commands

| Command | Purpose |
|---------|---------|
| `transcribe` | Extract audio and transcribe with faster-whisper → JSON + SRT |
| `enhance` | Denoise, normalize, or broadcast-style audio enhancement → WAV |
| `process` | Full pipeline: optional enhance → transcribe → cut → compose → analyze |
| `analyze` | Heuristic hook score, WPM, and suggested clip ranges from a transcript |

### Typical workflows

**Transcribe a recording**

```bash
autoclip transcribe sample.mp4 -o transcript.json
# Also writes transcript.srt next to the JSON
```

**Clean up speech in one pass**

```bash
autoclip process sample.mp4 -o out.mp4 \
  --enhance-audio denoise \
  --remove-fillers \
  --remove-retakes \
  --max-pause 2.0
```

**Preview cuts before encoding**

```bash
autoclip process sample.mp4 -o out.mp4 --remove-fillers --max-pause 2.0 --dry-run
```

**Score an existing transcript**

```bash
autoclip analyze transcript.json -o report.json --cuts out.cuts.json
```

**Improve audio only**

```bash
autoclip enhance sample.mp4 --preset broadcast -o enhanced.wav
```

### Useful `process` flags

| Flag | Description |
|------|-------------|
| `--remove-fillers` | Cut detected filler words (um, uh, like, …) |
| `--remove-retakes` | Cut abandoned takes that restart with a near-duplicate phrase |
| `--max-pause N` | Remove silences longer than N seconds |
| `--enhance-audio` | `denoise`, `normalize`, or `broadcast` before transcribing |
| `--model` | Whisper size: `tiny`, `base`, `small`, … (default: `base`) |
| `--device` | `cpu` or `cuda` |
| `--filler-sensitivity` | `conservative`, `balanced`, or `aggressive` |
| `--dry-run` | Print planned cuts without re-encoding video |
| `--force` | Allow removing more than 40% of total duration |

### Global flags

These work on every subcommand:

- `--verbose` / `-v` — extra logging
- `--work-dir` — directory for intermediate files (default: `.autoclip_work`)
- `--keep-temp` — keep the work directory after success

### Output files

Running `process` with `-o out.mp4` also writes:

- `out.transcript.json` — word-level transcript
- `out.srt` — subtitles
- `out.cuts.json` — cut list applied to the video
- `out.transcript.report.json` — viral-style analysis report

## Project layout

```
autoclip-core/
  pyproject.toml
  README.md
  src/autoclip/
    cli.py              # Typer app + subcommands
    pipeline.py         # process orchestration
    transcribe.py       # faster-whisper
    ffmpeg_util.py      # probe, extract, silencedetect, compose helpers
    audio_enhance.py    # denoise / normalize presets
    fillers.py          # filler detection
    pauses.py           # pause detection + guardrails
    compose.py          # cut and re-encode video
    viral.py            # heuristic report
    models.py           # transcript / cut dataclasses
    constants.py
  tests/
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check src tests
```

## Author

**Brandon Mendoza** — creator and maintainer of AutoClip Core.

## Open source

AutoClip Core is released under the [MIT License](LICENSE). You are free to use, modify, and distribute it. Bug reports, feature ideas, and pull requests are appreciated.

## License

[MIT](LICENSE) — Copyright (c) 2026 Brandon Mendoza
