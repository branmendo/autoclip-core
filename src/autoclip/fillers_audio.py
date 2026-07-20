"""Audio-domain filler detection for fillers Whisper drops from the transcript."""

from __future__ import annotations

import math
import re
import struct
import wave
from pathlib import Path

from autoclip.constants import CUT_MERGE_GAP_SEC
from autoclip.filler_config import (
    OVERLONG_SKIP_TOKENS,
    FillerDetectionConfig,
    config_for_sensitivity,
)
from autoclip.models import CutWindow, Transcript, WordTimestamp, merge_cut_windows

_SENTENCE_END_RE = re.compile(r"[.?!]$")


def _iter_transcript_words(transcript: Transcript) -> list[WordTimestamp]:
    words: list[WordTimestamp] = []
    for segment in transcript.segments:
        words.extend(segment.words)
    return words


def _normalize_token(word: str) -> str:
    return re.sub(r"[^\w']+", "", word).lower()


def detect_audio_filler_cuts(
    transcript: Transcript,
    audio_path: Path,
    *,
    config: FillerDetectionConfig | None = None,
    merge_gap_sec: float = CUT_MERGE_GAP_SEC,
) -> list[CutWindow]:
    """Detect fillers via inter-word gaps and overlong word timings in audio."""
    cfg = config or config_for_sensitivity("conservative")
    if not cfg.use_audio_heuristics:
        return []

    samples, sample_rate = _read_mono_pcm16(audio_path)
    if not samples:
        return []

    words = _iter_transcript_words(transcript)
    if not words:
        return []

    speech_rms = _median_word_rms(samples, sample_rate, words)
    if speech_rms <= 0:
        speech_rms = 1.0

    cuts: list[CutWindow] = []
    if len(words) >= 2:
        cuts.extend(
            _detect_gap_filler_cuts(
                words,
                samples,
                sample_rate,
                speech_rms,
                duration_sec=transcript.duration_sec,
                config=cfg,
            )
        )
    cuts.extend(
        _detect_overlong_word_cuts(
            words,
            duration_sec=transcript.duration_sec,
            config=cfg,
        )
    )
    return merge_cut_windows(cuts, gap_sec=merge_gap_sec)


def _detect_gap_filler_cuts(
    words: list[WordTimestamp],
    samples: list[int],
    sample_rate: int,
    speech_rms: float,
    *,
    duration_sec: float,
    config: FillerDetectionConfig,
) -> list[CutWindow]:
    """Cut short voiced gaps between words — likely um/uh Whisper omitted."""
    min_rms = speech_rms * config.gap_voice_rms_ratio
    max_rms = speech_rms * config.gap_max_voice_rms_ratio
    cuts: list[CutWindow] = []

    for left, right in zip(words, words[1:], strict=False):
        gap_start = left.end
        gap_end = right.start
        gap = gap_end - gap_start
        if gap < config.gap_min_sec or gap > config.gap_max_sec:
            continue

        if _is_sentence_boundary_gap(left, right, gap, config.sentence_boundary_gap_sec):
            continue

        gap_rms = _rms(samples, sample_rate, gap_start, gap_end)
        if gap_rms < min_rms or gap_rms > max_rms:
            continue

        # Fillers are short bursty sounds — reject very flat/loud gaps (breath, room tone).
        if not _looks_like_brief_voiced_burst(samples, sample_rate, gap_start, gap_end):
            continue

        cuts.append(
            CutWindow(
                start=max(0.0, gap_start - config.padding_sec),
                end=(
                    min(duration_sec, gap_end + config.padding_sec)
                    if duration_sec > 0
                    else gap_end
                ),
                kind="filler_gap",
            )
        )

    return cuts


def _is_sentence_boundary_gap(
    left: WordTimestamp,
    right: WordTimestamp,
    gap_sec: float,
    boundary_threshold_sec: float,
) -> bool:
    """Skip gaps that look like intentional pauses between phrases."""
    left_text = left.word.strip()
    if _SENTENCE_END_RE.search(left_text):
        return True
    # Very long confident gaps are pauses (handled by --max-pause), not um/uh.
    if (
        gap_sec >= boundary_threshold_sec
        and left.probability > 0.85
        and right.probability > 0.85
    ):
        return True
    return False


def _looks_like_brief_voiced_burst(
    samples: list[int],
    sample_rate: int,
    start_sec: float,
    end_sec: float,
) -> bool:
    """True when energy is concentrated in part of the gap (um) vs evenly spread (breath)."""
    duration = end_sec - start_sec
    if duration <= 0:
        return False

    mid = (start_sec + end_sec) / 2
    third = duration / 3
    regions = [
        _rms(samples, sample_rate, start_sec, start_sec + third),
        _rms(samples, sample_rate, mid - third / 2, mid + third / 2),
        _rms(samples, sample_rate, end_sec - third, end_sec),
    ]
    peak = max(regions)
    mean = sum(regions) / len(regions)
    if peak <= 0:
        return False
    # Filler: one region dominates. Breath/noise: flatter envelope.
    return peak >= mean * 1.35


def _detect_overlong_word_cuts(
    words: list[WordTimestamp],
    *,
    duration_sec: float,
    config: FillerDetectionConfig,
) -> list[CutWindow]:
    """Cut trailing audio when a short uncertain token spans far too long."""
    cuts: list[CutWindow] = []

    for word in words:
        token = _normalize_token(word.word)
        if not token or token in OVERLONG_SKIP_TOKENS:
            continue

        duration = word.end - word.start
        expected = _expected_word_duration_sec(token)
        if duration <= expected * config.overlong_ratio:
            continue

        # Only trim short tokens or very uncertain ones (glued um + word).
        short_token = len(token) <= config.overlong_max_token_len
        uncertain = word.probability < config.overlong_prob_threshold
        if not short_token and not uncertain:
            continue
        if not short_token and word.probability >= 0.5:
            continue

        cut_start = word.start + expected
        excess = word.end - cut_start
        if excess < config.overlong_min_excess_sec:
            continue

        cuts.append(
            CutWindow(
                start=max(0.0, cut_start - config.padding_sec),
                end=(
                    min(duration_sec, word.end + config.padding_sec)
                    if duration_sec > 0
                    else word.end
                ),
                kind="filler_overlong",
            )
        )

    return cuts


def _expected_word_duration_sec(token: str) -> float:
    """Rough upper bound for how long a token should take to pronounce."""
    return min(0.85, max(0.16, len(token) * 0.10))


def _read_mono_pcm16(path: Path) -> tuple[list[int], int]:
    path = path.resolve()
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        if sample_width != 2:
            return [], sample_rate
        raw = wav_file.readframes(wav_file.getnframes())

    samples = list(struct.unpack(f"<{len(raw) // 2}h", raw))
    if channels > 1:
        samples = samples[::channels]
    return samples, sample_rate


def _rms(samples: list[int], sample_rate: int, start_sec: float, end_sec: float) -> float:
    start = max(0, int(start_sec * sample_rate))
    end = min(len(samples), int(end_sec * sample_rate))
    if end <= start:
        return 0.0
    chunk = samples[start:end]
    mean_sq = sum(value * value for value in chunk) / len(chunk)
    return math.sqrt(mean_sq)


def _median_word_rms(
    samples: list[int],
    sample_rate: int,
    words: list[WordTimestamp],
) -> float:
    values = [_rms(samples, sample_rate, word.start, word.end) for word in words]
    values = [value for value in values if value > 0]
    if not values:
        return 0.0
    values.sort()
    return values[len(values) // 2]
