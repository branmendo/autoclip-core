"""Typer CLI entrypoint for autoclip."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from autoclip import __version__
from autoclip.audio_enhance import (
    AudioEnhanceError,
    enhance_audio,
)
from autoclip.audio_enhance import (
    default_output_path as default_enhanced_path,
)
from autoclip.constants import DEFAULT_AUDIO_CROSSFADE_SEC
from autoclip.ffmpeg_util import FFmpegError, FFmpegNotFoundError
from autoclip.pipeline import (
    ProcessError,
    parse_filler_words_option,
    run_process,
    validate_enhance_preset,
)
from autoclip.transcribe import TranscriptionError, default_output_path, transcribe_media
from autoclip.viral import (
    analyze_transcript_file,
    default_report_path,
    print_report_summary,
    write_report,
)

app = typer.Typer(
    name="autoclip",
    help=(
        "Local video editing: transcription, filler/pause/retake cuts, "
        "and heuristic viral analysis (no cloud API keys)."
    ),
    no_args_is_help=True,
    add_completion=False,
)

# Shared CLI context set by the root callback and/or subcommand options.
_state: dict[str, object] = {}

DEFAULT_WORK_DIR = Path(".autoclip_work")

# Reused on subcommands so global flags work after the command name
# (e.g. `autoclip process video.mp4 -o out.mp4 --verbose`).
VerboseOption = Annotated[
    bool,
    typer.Option("--verbose", "-v", help="Enable verbose logging."),
]
WorkDirOption = Annotated[
    Path | None,
    typer.Option(
        "--work-dir",
        help="Directory for intermediate files.",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
    ),
]
KeepTempOption = Annotated[
    bool,
    typer.Option(
        "--keep-temp",
        help="Keep intermediate files in --work-dir after the command finishes.",
    ),
]


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"autoclip {__version__}")
        raise typer.Exit()


def _verbose() -> bool:
    return bool(_state.get("verbose", False))


def _work_dir() -> Path:
    return Path(_state.get("work_dir", Path(".autoclip_work")))


def _keep_temp() -> bool:
    return bool(_state.get("keep_temp", False))


def _merge_context(
    verbose: bool,
    work_dir: Path | None,
    keep_temp: bool,
) -> None:
    """Merge subcommand-level global options into shared CLI state."""
    _state["verbose"] = bool(_state.get("verbose")) or verbose
    if work_dir is not None:
        _state["work_dir"] = work_dir
    elif "work_dir" not in _state:
        _state["work_dir"] = DEFAULT_WORK_DIR
    _state["keep_temp"] = bool(_state.get("keep_temp")) or keep_temp


@app.callback()
def global_options(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            help="Show version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Enable verbose logging."),
    ] = False,
    work_dir: Annotated[
        Path,
        typer.Option(
            "--work-dir",
            help="Directory for intermediate files.",
            file_okay=False,
            dir_okay=True,
            writable=True,
            resolve_path=True,
        ),
    ] = DEFAULT_WORK_DIR,
    keep_temp: KeepTempOption = False,
) -> None:
    """Global options applied to all subcommands."""
    _state["verbose"] = verbose
    _state["work_dir"] = work_dir
    _state["keep_temp"] = keep_temp


def _command_context(
    verbose: VerboseOption = False,
    work_dir: WorkDirOption = None,
    keep_temp: KeepTempOption = False,
) -> None:
    _merge_context(verbose, work_dir, keep_temp)


@app.command()
def transcribe(
    input_path: Annotated[
        Path,
        typer.Argument(help="Input video or audio file.", exists=True, dir_okay=False),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "-o",
            "--output",
            help="Output transcript JSON path (SRT written alongside).",
        ),
    ] = None,
    model: Annotated[
        str,
        typer.Option("--model", help="faster-whisper model size (e.g. tiny, base, small)."),
    ] = "base",
    language: Annotated[
        str | None,
        typer.Option("--language", help="Language code (e.g. en); auto-detect if omitted."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", help="Compute device: cpu or cuda."),
    ] = "cpu",
    verbose: VerboseOption = False,
    work_dir: WorkDirOption = None,
    keep_temp: KeepTempOption = False,
) -> None:
    """Transcribe media to JSON + SRT with word-level timestamps."""
    _command_context(verbose, work_dir, keep_temp)
    out_json = output or default_output_path(input_path)
    work = _work_dir()
    work.mkdir(parents=True, exist_ok=True)

    try:
        transcript, json_path, srt_path = transcribe_media(
            input_path,
            out_json,
            model=model,
            language=language,
            device=device,
            work_dir=work,
            verbose=_verbose(),
            keep_temp=_keep_temp(),
        )
    except FFmpegNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except (FFmpegError, TranscriptionError) as exc:
        typer.echo(f"transcribe failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Wrote {json_path}")
    typer.echo(f"Wrote {srt_path}")
    if _verbose():
        typer.echo(
            f"  language={transcript.language} "
            f"duration={transcript.duration_sec:.1f}s "
            f"segments={len(transcript.segments)}"
        )


@app.command()
def enhance(
    input_path: Annotated[
        Path,
        typer.Argument(help="Input video or audio file.", exists=True, dir_okay=False),
    ],
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Output WAV path (16 kHz mono PCM)."),
    ] = None,
    preset: Annotated[
        str,
        typer.Option(
            "--preset",
            help="Enhancement preset: denoise, normalize, or broadcast.",
        ),
    ] = "denoise",
    verbose: VerboseOption = False,
    work_dir: WorkDirOption = None,
    keep_temp: KeepTempOption = False,
) -> None:
    """Enhance audio with ffmpeg filters (denoise / normalize / broadcast)."""
    _command_context(verbose, work_dir, keep_temp)
    out_wav = output or default_enhanced_path(input_path, preset)

    try:
        result = enhance_audio(
            input_path,
            out_wav,
            preset=preset,
            verbose=_verbose(),
        )
    except FFmpegNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except AudioEnhanceError as exc:
        typer.echo(f"enhance failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Wrote {result}")
    if _verbose():
        typer.echo(f"  preset={preset} input={input_path}")


@app.command()
def analyze(
    transcript_path: Annotated[
        Path,
        typer.Argument(
            help="Transcript JSON from transcribe or process.",
            exists=True,
            dir_okay=False,
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option("-o", "--output", help="Output viral report JSON path."),
    ] = None,
    cuts: Annotated[
        Path | None,
        typer.Option(
            "--cuts",
            help="Optional cuts.json for post-edit metrics.",
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    verbose: VerboseOption = False,
    work_dir: WorkDirOption = None,
    keep_temp: KeepTempOption = False,
) -> None:
    """Run heuristic viral analysis on a transcript."""
    _command_context(verbose, work_dir, keep_temp)
    out_json = output or default_report_path(transcript_path)

    try:
        report = analyze_transcript_file(
            transcript_path,
            cuts_path=cuts,
        )
        write_report(report, out_json)
        print_report_summary(report)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        typer.echo(f"analyze failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Wrote {out_json.resolve()}")
    if _verbose():
        typer.echo(
            f"  transcript={transcript_path} cuts={cuts} "
            f"hook={report.hook_score} wpm={report.pace_wpm:.0f}"
        )


@app.command()
def process(
    input_path: Annotated[
        Path,
        typer.Argument(help="Input video file.", exists=True, dir_okay=False),
    ],
    output: Annotated[
        Path,
        typer.Option("-o", "--output", help="Output edited MP4 path.", dir_okay=False),
    ],
    enhance_audio: Annotated[
        str | None,
        typer.Option(
            "--enhance-audio",
            help="Run audio enhancement before transcribe (denoise, normalize, broadcast).",
        ),
    ] = None,
    remove_fillers: Annotated[
        bool,
        typer.Option("--remove-fillers", help="Remove detected filler words."),
    ] = False,
    filler_words: Annotated[
        str | None,
        typer.Option(
            "--filler-words",
            help="Comma-separated filler phrases (overrides defaults).",
        ),
    ] = None,
    max_pause: Annotated[
        float | None,
        typer.Option(
            "--max-pause",
            help="Remove pauses longer than this many seconds.",
        ),
    ] = None,
    remove_retakes: Annotated[
        bool,
        typer.Option(
            "--remove-retakes",
            help="Remove abandoned takes that restart with a near-duplicate phrase.",
        ),
    ] = False,
    model: Annotated[
        str,
        typer.Option("--model", help="faster-whisper model size."),
    ] = "base",
    language: Annotated[
        str | None,
        typer.Option("--language", help="Transcription language code."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", help="Compute device: cpu or cuda."),
    ] = "cpu",
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Allow removing more than 40%% of total duration (guardrail override).",
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Print planned cuts without encoding video."),
    ] = False,
    filler_sensitivity: Annotated[
        str,
        typer.Option(
            "--filler-sensitivity",
            help="Filler detection preset: conservative, balanced, or aggressive.",
        ),
    ] = "conservative",
    strict_fillers: Annotated[
        bool,
        typer.Option(
            "--strict-fillers",
            help="Text-only filler matching (no audio heuristics).",
        ),
    ] = False,
    crossfade: Annotated[
        float,
        typer.Option(
            "--crossfade",
            help=(
                "Audio crossfade duration in seconds at each cut join "
                "(0 disables; default softens abrupt splices)."
            ),
        ),
    ] = DEFAULT_AUDIO_CROSSFADE_SEC,
    verbose: VerboseOption = False,
    work_dir: WorkDirOption = None,
    keep_temp: KeepTempOption = False,
) -> None:
    """Full pipeline: extract, optional enhance, transcribe, cut, compose, analyze."""
    _command_context(verbose, work_dir, keep_temp)
    work = _work_dir()
    work.mkdir(parents=True, exist_ok=True)

    preset: str | None = None
    if enhance_audio is not None:
        try:
            preset = validate_enhance_preset(enhance_audio)
        except ProcessError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc

    try:
        result = run_process(
            input_path,
            output,
            enhance_preset=preset,
            remove_fillers=remove_fillers,
            filler_words=parse_filler_words_option(filler_words),
            max_pause=max_pause,
            remove_retakes=remove_retakes,
            model=model,
            language=language,
            device=device,
            force=force,
            dry_run=dry_run,
            filler_sensitivity=filler_sensitivity,
            strict_fillers=strict_fillers,
            crossfade_sec=crossfade,
            work_dir=work,
            verbose=_verbose(),
            keep_temp=_keep_temp(),
        )
    except FFmpegNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except ProcessError as exc:
        typer.echo(f"process failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Wrote {result.transcript_path}")
    typer.echo(f"Wrote {result.srt_path}")
    typer.echo(f"Wrote {result.cuts_path}")
    if dry_run:
        typer.echo("Dry run: skipped video encode.")
    elif result.cuts:
        typer.echo(f"Wrote {result.output_path}")
    else:
        typer.echo(f"Wrote {result.output_path} (no cuts applied — same as input)")
        for reason in result.no_cuts_reasons:
            typer.echo(f"  • {reason}", err=True)

    print_report_summary(result.report)
    typer.echo(f"Wrote {result.report_path}")


def main() -> None:
    """Console script entrypoint."""
    app()


if __name__ == "__main__":
    main()
