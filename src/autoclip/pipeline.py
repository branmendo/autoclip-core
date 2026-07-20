"""Full process pipeline: enhance → transcribe → cut → compose → analyze."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from autoclip.audio_enhance import AudioEnhanceError, enhance_audio, normalize_preset
from autoclip.compose import ComposeError, compose_media, write_cuts_json
from autoclip.constants import (
    CUT_MERGE_GAP_SEC,
    DEFAULT_AUDIO_CROSSFADE_SEC,
    DEFAULT_FILLER_SENSITIVITY,
)
from autoclip.ffmpeg_util import FFmpegError, detect_silence, extract_audio, probe
from autoclip.filler_config import FillerDetectionConfig, config_for_sensitivity
from autoclip.fillers import count_filler_words, detect_filler_cuts
from autoclip.models import (
    CutWindow,
    Transcript,
    WordTimestamp,
    merge_cut_windows,
    transcript_output_paths,
)
from autoclip.pauses import (
    RemovalGuardrailError,
    detect_pause_cuts,
    enforce_removal_guardrail,
)
from autoclip.retakes import detect_retake_cuts
from autoclip.transcribe import TranscriptionError, transcribe_audio
from autoclip.viral import ViralReport, analyze_transcript, default_report_path, write_report


class ProcessError(RuntimeError):
    """Raised when the process pipeline cannot complete."""


@dataclass(frozen=True)
class ProcessResult:
    """Artifacts produced by a successful process run."""

    input_path: Path
    output_path: Path
    transcript_path: Path
    srt_path: Path
    cuts_path: Path
    report_path: Path
    transcript: Transcript
    cuts: list[CutWindow]
    report: ViralReport
    composed: bool
    no_cuts_reasons: tuple[str, ...] = ()


def artifact_paths(output_path: Path) -> tuple[Path, Path, Path]:
    """Return (transcript_json, cuts_json, report_json) paths for a given output MP4."""
    output_path = output_path.resolve()
    stem = output_path.stem
    parent = output_path.parent
    transcript_json = parent / f"{stem}.transcript.json"
    cuts_json = parent / f"{stem}.cuts.json"
    report_json = default_report_path(transcript_json)
    return transcript_json, cuts_json, report_json


def parse_filler_words_option(value: str | None) -> list[str] | None:
    """Parse comma-separated filler phrases from CLI."""
    if not value:
        return None
    phrases = [part.strip() for part in value.split(",") if part.strip()]
    return phrases or None


def run_process(
    input_path: Path,
    output_path: Path,
    *,
    enhance_preset: str | None = None,
    remove_fillers: bool = False,
    filler_words: list[str] | None = None,
    max_pause: float | None = None,
    remove_retakes: bool = False,
    model: str = "base",
    language: str | None = None,
    device: str = "cpu",
    force: bool = False,
    dry_run: bool = False,
    filler_sensitivity: str = DEFAULT_FILLER_SENSITIVITY,
    strict_fillers: bool = False,
    crossfade_sec: float = DEFAULT_AUDIO_CROSSFADE_SEC,
    work_dir: Path | None = None,
    verbose: bool = False,
    keep_temp: bool = False,
) -> ProcessResult:
    """
    Run the full autoclip pipeline on a video file.

    Order: optional enhance → transcribe → build cuts → compose (unless dry-run) → analyze.
    """
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    work = (work_dir or Path(".autoclip_work")).resolve()
    work.mkdir(parents=True, exist_ok=True)

    transcript_json, cuts_json, report_json = artifact_paths(output_path)
    json_path, srt_path = transcript_output_paths(transcript_json)

    media = probe(input_path, verbose=verbose)
    if not media.has_audio:
        raise ProcessError(f"No audio stream found in {input_path}")

    audio_wav = work / f"{input_path.stem}_whisper.wav"

    try:
        if enhance_preset:
            if verbose:
                print(f"Enhancing audio (preset={enhance_preset}) ...")  # noqa: T201
            try:
                enhance_audio(input_path, audio_wav, preset=enhance_preset, verbose=verbose)
            except AudioEnhanceError as exc:
                raise ProcessError(str(exc)) from exc
        else:
            extract_audio(input_path, audio_wav, verbose=verbose)

        if verbose:
            print("Transcribing ...")  # noqa: T201
        try:
            transcript = transcribe_audio(
                audio_wav,
                source_label=str(input_path),
                duration_sec=media.duration_sec,
                model=model,
                language=language,
                device=device,
                verbatim_fillers=remove_fillers,
                verbose=verbose,
            )
        except TranscriptionError as exc:
            raise ProcessError(str(exc)) from exc

        transcript.write_json(json_path)
        transcript.write_srt(srt_path)

        cut_build = _build_cuts(
            transcript,
            audio_wav=audio_wav,
            remove_fillers=remove_fillers,
            filler_words=filler_words,
            max_pause=max_pause,
            remove_retakes=remove_retakes,
            duration_sec=media.duration_sec,
            force=force,
            verbose=verbose,
            filler_sensitivity=filler_sensitivity,
            strict_fillers=strict_fillers,
        )
        cuts = cut_build.cuts
        no_cuts_reasons = cut_build.no_cuts_reasons

        write_cuts_json(
            cuts_json,
            cuts,
            source=str(input_path),
            duration_sec=media.duration_sec,
        )

        composed = False
        if dry_run:
            _print_dry_run_summary(cuts, media.duration_sec)
        elif cuts:
            if verbose:
                print(f"Composing {len(cuts)} cut window(s) ...")  # noqa: T201
            try:
                compose_media(
                    input_path,
                    output_path,
                    cuts,
                    duration_sec=media.duration_sec,
                    crossfade_sec=crossfade_sec,
                    verbose=verbose,
                )
            except ComposeError as exc:
                raise ProcessError(str(exc)) from exc
            composed = True
        else:
            if verbose:
                print("No cuts; copying input to output.")  # noqa: T201
            shutil.copy2(input_path, output_path)
            composed = False

        report = analyze_transcript(
            transcript,
            cuts=cuts if cuts else None,
            filler_words=filler_words,
        )
        write_report(report, report_json)

        return ProcessResult(
            input_path=input_path,
            output_path=output_path,
            transcript_path=json_path,
            srt_path=srt_path,
            cuts_path=cuts_json,
            report_path=report_json,
            transcript=transcript,
            cuts=cuts,
            report=report,
            composed=composed,
            no_cuts_reasons=no_cuts_reasons,
        )
    except (FFmpegError, RemovalGuardrailError) as exc:
        raise ProcessError(str(exc)) from exc
    finally:
        if not keep_temp and audio_wav.exists():
            audio_wav.unlink()
        if not keep_temp and work_dir is not None:
            _remove_dir_if_empty(work)


@dataclass(frozen=True)
class CutBuildResult:
    """Cut detection output plus user-facing hints when nothing was removed."""

    cuts: list[CutWindow]
    filler_cuts: int
    pause_cuts: int
    retake_cuts: int = 0
    no_cuts_reasons: tuple[str, ...] = ()


def _build_cuts(
    transcript: Transcript,
    *,
    audio_wav: Path,
    remove_fillers: bool,
    filler_words: list[str] | None,
    max_pause: float | None,
    remove_retakes: bool = False,
    duration_sec: float,
    force: bool,
    verbose: bool,
    filler_sensitivity: str = DEFAULT_FILLER_SENSITIVITY,
    strict_fillers: bool = False,
) -> CutBuildResult:
    """Collect filler, pause, and retake cuts; merge; apply removal guardrail."""
    cuts: list[CutWindow] = []
    filler_count = 0
    pause_count = 0
    retake_count = 0
    filler_cfg = _resolve_filler_config(filler_sensitivity, strict_fillers=strict_fillers)

    filler_cuts: list[CutWindow] = []
    pause_cuts: list[CutWindow] = []
    retake_cuts: list[CutWindow] = []

    if remove_fillers:
        filler_cuts = detect_filler_cuts(
            transcript,
            filler_words=filler_words,
            audio_path=audio_wav,
            config=filler_cfg,
        )
        filler_count = len(filler_cuts)
        if verbose:
            print(f"  filler cuts: {filler_count} (sensitivity={filler_sensitivity})")  # noqa: T201

    if max_pause is not None and max_pause > 0:
        pause_cuts = detect_pause_cuts(
            transcript,
            max_pause,
            audio_path=audio_wav,
            verbose=verbose,
        )
        pause_count = len(pause_cuts)
        if verbose:
            print(f"  pause cuts: {pause_count}")  # noqa: T201

    if remove_retakes:
        retake_cuts = detect_retake_cuts(transcript)
        retake_count = len(retake_cuts)
        if verbose:
            print(f"  retake cuts: {retake_count}")  # noqa: T201

    if filler_cuts and pause_cuts:
        filler_cuts = _drop_filler_overlapping_pauses(filler_cuts, pause_cuts)

    cuts.extend(filler_cuts)
    cuts.extend(pause_cuts)
    cuts.extend(retake_cuts)

    merged = merge_cut_windows(cuts, gap_sec=CUT_MERGE_GAP_SEC)
    final_cuts = enforce_removal_guardrail(
        merged,
        duration_sec,
        force=force,
        merge_gap_sec=CUT_MERGE_GAP_SEC,
    )
    reasons: tuple[str, ...] = ()
    cut_flags = remove_fillers or remove_retakes or (max_pause is not None and max_pause > 0)
    if not final_cuts and cut_flags:
        reasons = tuple(
            explain_no_cuts(
                transcript,
                audio_path=audio_wav,
                remove_fillers=remove_fillers,
                max_pause=max_pause,
                remove_retakes=remove_retakes,
                filler_cuts=filler_count,
                pause_cuts=pause_count,
                retake_cuts=retake_count,
                filler_words=filler_words,
            )
        )
    return CutBuildResult(
        cuts=final_cuts,
        filler_cuts=filler_count,
        pause_cuts=pause_count,
        retake_cuts=retake_count,
        no_cuts_reasons=reasons,
    )


def _resolve_filler_config(
    sensitivity: str,
    *,
    strict_fillers: bool,
) -> FillerDetectionConfig:
    try:
        cfg = config_for_sensitivity(sensitivity)
    except ValueError as exc:
        raise ProcessError(str(exc)) from exc
    if strict_fillers:
        from dataclasses import replace

        return replace(cfg, use_audio_heuristics=False)
    return cfg


def _drop_filler_overlapping_pauses(
    filler_cuts: list[CutWindow],
    pause_cuts: list[CutWindow],
    *,
    overlap_ratio: float = 0.45,
) -> list[CutWindow]:
    """Drop filler cuts mostly covered by pause cuts to avoid double-trimming."""
    if not pause_cuts:
        return filler_cuts

    merged_pauses = merge_cut_windows(pause_cuts, gap_sec=CUT_MERGE_GAP_SEC)
    kept: list[CutWindow] = []
    for filler in filler_cuts:
        if filler.duration <= 0:
            continue
        covered = 0.0
        for pause in merged_pauses:
            overlap = max(0.0, min(filler.end, pause.end) - max(filler.start, pause.start))
            covered = max(covered, overlap)
        if covered / filler.duration < overlap_ratio:
            kept.append(filler)
    return kept


def explain_no_cuts(
    transcript: Transcript,
    *,
    audio_path: Path,
    remove_fillers: bool,
    max_pause: float | None,
    filler_cuts: int,
    pause_cuts: int,
    remove_retakes: bool = False,
    retake_cuts: int = 0,
    filler_words: list[str] | None = None,
) -> list[str]:
    """Explain why cut detection produced nothing and suggest next steps."""
    reasons: list[str] = []

    if remove_fillers and filler_cuts == 0:
        matched = count_filler_words(transcript, filler_words=filler_words)
        reasons.append(
            "No filler words (um, uh, like, etc.) appear in the Whisper transcript. "
            "Whisper often skips short fillers — audio-based detection was also run. "
            "Try --model small or large-v3, check the .srt file, or say um/uh clearly."
        )
        if matched == 0 and transcript.segments:
            reasons.append(
                f"Longest speech gap in transcript: {_longest_transcript_gap_sec(transcript):.1f}s."
            )

    if max_pause is not None and max_pause > 0 and pause_cuts == 0:
        gap_sec = _longest_transcript_gap_sec(transcript)
        silence_sec = _longest_audio_silence_sec(audio_path)
        reasons.append(
            f"No pauses exceeded --max-pause {max_pause:.1f}s. "
            f"Longest transcript gap: {gap_sec:.1f}s; longest audio silence: {silence_sec:.1f}s."
        )
        if gap_sec < max_pause and silence_sec < max_pause:
            suggested = max(0.5, round(min(gap_sec, silence_sec, 1.0), 1))
            if suggested < max_pause:
                reasons.append(
                    f"Try a lower threshold, e.g. --max-pause {suggested:.1f}, "
                    "or --enhance-audio denoise if room noise hides silence."
                )

    if remove_retakes and retake_cuts == 0:
        reasons.append(
            "No retakes detected (near-duplicate phrase restarts of 3+ words). "
            "Retakes need a repeated opening line after a stumble; check the .srt file."
        )

    if not reasons:
        reasons.append(
            "Cut flags were set but no removable segments were found in the transcript or audio."
        )
    return reasons


def _longest_transcript_gap_sec(transcript: Transcript) -> float:
    longest = 0.0
    words: list[WordTimestamp] = []
    for segment in transcript.segments:
        words.extend(segment.words)
    for left, right in zip(words, words[1:], strict=False):
        longest = max(longest, right.start - left.end)
    for left, right in zip(transcript.segments, transcript.segments[1:], strict=False):
        longest = max(longest, right.start - left.end)
    trailing = transcript.duration_sec - words[-1].end if words else 0.0
    return max(longest, trailing)


def _longest_audio_silence_sec(audio_path: Path) -> float:
    try:
        regions = detect_silence(audio_path, min_duration_sec=0.3)
    except FFmpegError:
        return 0.0
    if not regions:
        return 0.0
    return max(region.duration for region in regions)


def _print_dry_run_summary(cuts: list[CutWindow], duration_sec: float) -> None:
    merged = merge_cut_windows(cuts, gap_sec=CUT_MERGE_GAP_SEC)
    removed = sum(c.duration for c in merged)
    print("Dry run — planned cuts (no video encode):")  # noqa: T201
    if not merged:
        print("  (none)")  # noqa: T201
        return
    for index, cut in enumerate(merged, start=1):
        print(  # noqa: T201
            f"  #{index}  {cut.start:.2f}s–{cut.end:.2f}s  "
            f"({cut.duration:.2f}s, {cut.kind})"
        )
    pct = 100 * removed / duration_sec if duration_sec > 0 else 0
    print(f"  total removed: {removed:.1f}s ({pct:.1f}% of {duration_sec:.1f}s)")  # noqa: T201


def _remove_dir_if_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass


def validate_enhance_preset(preset: str) -> str:
    """Normalize enhance preset or raise ProcessError."""
    try:
        return normalize_preset(preset)
    except AudioEnhanceError as exc:
        raise ProcessError(str(exc)) from exc
