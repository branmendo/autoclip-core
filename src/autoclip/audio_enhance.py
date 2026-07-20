"""ffmpeg audio enhancement presets (denoise, normalize, broadcast)."""

from __future__ import annotations

from pathlib import Path

from autoclip.ffmpeg_util import (
    WHISPER_CHANNELS,
    WHISPER_CODEC,
    WHISPER_SAMPLE_RATE,
    FFmpegError,
    _run,
    ensure_ffmpeg,
    probe,
)

PRESETS = frozenset({"denoise", "normalize", "broadcast"})

# Filter chains per plan (classical DSP, not source separation).
_FILTER_CHAINS: dict[str, str] = {
    "denoise": "afftdn,highpass=f=80",
    "normalize": "loudnorm=I=-16:TP=-1.5:LRA=11",
    "broadcast": "afftdn,highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11",
}


class AudioEnhanceError(RuntimeError):
    """Raised when audio enhancement fails."""


def normalize_preset(preset: str) -> str:
    """Return canonical preset name; raise AudioEnhanceError if unknown."""
    key = preset.strip().lower()
    if key not in PRESETS:
        allowed = ", ".join(sorted(PRESETS))
        raise AudioEnhanceError(f"Unknown preset {preset!r}; choose one of: {allowed}")
    return key


def filter_chain_for_preset(preset: str) -> str:
    """Return the ffmpeg -af filter chain for a preset name."""
    return _FILTER_CHAINS[normalize_preset(preset)]


def enhance_audio(
    input_path: Path,
    output_path: Path,
    preset: str = "denoise",
    *,
    verbose: bool = False,
    overwrite: bool = True,
) -> Path:
    """
    Apply an enhancement preset and write Whisper-friendly mono 16 kHz PCM WAV.

    Accepts video or audio input; video streams are ignored (-vn).
    """
    ffmpeg, _ = ensure_ffmpeg()
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    media = probe(input_path, verbose=verbose)
    if not media.has_audio:
        raise AudioEnhanceError(f"No audio stream found in {input_path}")

    filter_chain = filter_chain_for_preset(preset)

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    if overwrite:
        cmd.append("-y")
    cmd.extend(
        [
            "-i",
            str(input_path),
            "-vn",
            "-af",
            filter_chain,
            "-ac",
            str(WHISPER_CHANNELS),
            "-ar",
            str(WHISPER_SAMPLE_RATE),
            "-c:a",
            WHISPER_CODEC,
            str(output_path),
        ]
    )

    try:
        _run(cmd, verbose=verbose)
    except FFmpegError as exc:
        raise AudioEnhanceError(str(exc)) from exc

    return output_path


def default_output_path(input_path: Path, preset: str = "denoise") -> Path:
    """Default enhanced WAV next to the input file."""
    key = normalize_preset(preset)
    path = Path(input_path).resolve()
    return path.with_name(f"{path.stem}_{key}.wav")
