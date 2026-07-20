"""faster-whisper transcription with JSON and SRT export."""

from __future__ import annotations

from pathlib import Path

from autoclip.constants import FILLER_TRANSCRIBE_PROMPT
from autoclip.ffmpeg_util import extract_audio, probe
from autoclip.models import Transcript, TranscriptSegment, WordTimestamp, transcript_output_paths

DEFAULT_MODEL = "base"
DEFAULT_DEVICE = "cpu"

# CPU int8 is fast; CUDA uses float16 for quality/speed balance (plan defaults).
_COMPUTE_TYPE_BY_DEVICE = {
    "cpu": "int8",
    "cuda": "float16",
}


class TranscriptionError(RuntimeError):
    """Raised when transcription fails."""


def _resolve_compute_type(device: str) -> str:
    key = device.lower().strip()
    if key not in _COMPUTE_TYPE_BY_DEVICE:
        raise TranscriptionError(
            f"Unsupported device {device!r}; use 'cpu' or 'cuda'."
        )
    return _COMPUTE_TYPE_BY_DEVICE[key]


def _load_whisper_model(model: str, device: str, *, verbose: bool = False):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscriptionError(
            "faster-whisper is not installed. Run: pip install -e ."
        ) from exc

    compute_type = _resolve_compute_type(device)
    if verbose:
        print(f"Loading Whisper model {model!r} (device={device}, compute_type={compute_type})")  # noqa: T201

    return WhisperModel(model, device=device, compute_type=compute_type)


def _segments_from_whisper(
    segments_iter,
    *,
    duration_sec: float,
) -> list[TranscriptSegment]:
    """Convert faster-whisper segment iterator to TranscriptSegment list."""
    result: list[TranscriptSegment] = []
    for seg_id, segment in enumerate(segments_iter):
        words: list[WordTimestamp] = []
        if segment.words:
            for w in segment.words:
                words.append(
                    WordTimestamp(
                        word=w.word,
                        start=float(w.start),
                        end=float(w.end),
                        probability=float(w.probability),
                    )
                )
        result.append(
            TranscriptSegment(
                id=seg_id,
                start=float(segment.start),
                end=float(segment.end),
                text=(segment.text or "").strip(),
                words=words,
            )
        )
    if result:
        return result

    # No speech detected — still emit a valid empty transcript.
    return []


def transcribe_audio(
    audio_path: Path,
    *,
    source_label: str,
    duration_sec: float,
    model: str = DEFAULT_MODEL,
    language: str | None = None,
    device: str = DEFAULT_DEVICE,
    verbatim_fillers: bool = False,
    verbose: bool = False,
) -> Transcript:
    """Transcribe a WAV (or other audio) file with faster-whisper."""
    audio_path = audio_path.resolve()
    whisper = _load_whisper_model(model, device, verbose=verbose)

    transcribe_kwargs: dict = {"word_timestamps": True}
    if language:
        transcribe_kwargs["language"] = language
    if verbatim_fillers:
        # Bias Whisper to keep disfluencies; disable VAD so short um/uh are not skipped.
        transcribe_kwargs.update(
            {
                "initial_prompt": FILLER_TRANSCRIBE_PROMPT,
                "condition_on_previous_text": False,
                "vad_filter": False,
            }
        )
        if verbose:
            print("Using verbatim filler transcription mode (initial_prompt + no VAD).")  # noqa: T201

    if verbose:
        print(f"Transcribing {audio_path} ...")  # noqa: T201

    segments_iter, info = whisper.transcribe(str(audio_path), **transcribe_kwargs)
    segments = _segments_from_whisper(segments_iter, duration_sec=duration_sec)

    detected_language = language or getattr(info, "language", None) or "unknown"
    if hasattr(detected_language, "value"):
        detected_language = detected_language.value

    return Transcript(
        source=source_label,
        duration_sec=duration_sec,
        language=str(detected_language),
        segments=segments,
    )


def transcribe_media(
    input_path: Path,
    output_json: Path,
    *,
    model: str = DEFAULT_MODEL,
    language: str | None = None,
    device: str = DEFAULT_DEVICE,
    work_dir: Path | None = None,
    verbose: bool = False,
    keep_temp: bool = False,
) -> tuple[Transcript, Path, Path]:
    """
    Extract audio, transcribe, and write JSON + SRT.

    Returns (transcript, json_path, srt_path).
    """
    input_path = input_path.resolve()
    json_path, srt_path = transcript_output_paths(output_json)

    media = probe(input_path, verbose=verbose)
    if not media.has_audio:
        raise TranscriptionError(f"No audio stream found in {input_path}")

    work = (work_dir or Path(".autoclip_work")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    audio_wav = work / f"{input_path.stem}_whisper.wav"

    try:
        extract_audio(input_path, audio_wav, verbose=verbose)
        transcript = transcribe_audio(
            audio_wav,
            source_label=str(input_path),
            duration_sec=media.duration_sec,
            model=model,
            language=language,
            device=device,
            verbose=verbose,
        )
        transcript.write_json(json_path)
        transcript.write_srt(srt_path)
        return transcript, json_path, srt_path
    finally:
        if not keep_temp and audio_wav.exists():
            audio_wav.unlink()
        if not keep_temp and work_dir is not None:
            _remove_dir_if_empty(work)


def _remove_dir_if_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass


def default_output_path(input_path: Path) -> Path:
    """Default transcript JSON next to the input file."""
    return input_path.with_suffix(".json")
