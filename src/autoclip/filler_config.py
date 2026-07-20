"""Tunable filler detection settings."""

from __future__ import annotations

from dataclasses import dataclass

from autoclip.constants import FILLER_PADDING_SEC

# Tokens that often get long timings from Whisper but are rarely glued fillers.
OVERLONG_SKIP_TOKENS: frozenset[str] = frozenset(
    {
        "record",
        "video",
        "moment",
        "moments",
        "application",
        "building",
        "example",
        "words",
        "passes",
        "debugging",
        "minute",
        "things",
        "believe",
        "completely",
        "nonscripted",
        "happen",
        "talk",
        "speak",
    }
)


@dataclass(frozen=True)
class FillerDetectionConfig:
    """Controls how aggressively audio/text filler detection cuts."""

    gap_min_sec: float = 0.35
    gap_max_sec: float = 1.1
    gap_voice_rms_ratio: float = 0.32
    gap_max_voice_rms_ratio: float = 0.72
    overlong_ratio: float = 3.2
    overlong_max_token_len: int = 4
    overlong_prob_threshold: float = 0.62
    overlong_min_excess_sec: float = 0.22
    sentence_boundary_gap_sec: float = 1.05
    use_audio_heuristics: bool = True
    padding_sec: float = FILLER_PADDING_SEC


def config_for_sensitivity(name: str) -> FillerDetectionConfig:
    """Return preset config: conservative (default), balanced, or aggressive."""
    key = name.strip().lower()
    if key == "aggressive":
        return FillerDetectionConfig(
            gap_min_sec=0.30,
            gap_max_sec=1.8,
            gap_voice_rms_ratio=0.22,
            gap_max_voice_rms_ratio=0.95,
            overlong_ratio=2.4,
            overlong_max_token_len=6,
            overlong_prob_threshold=0.82,
            overlong_min_excess_sec=0.15,
            sentence_boundary_gap_sec=1.2,
        )
    if key == "balanced":
        return FillerDetectionConfig(
            gap_min_sec=0.35,
            gap_max_sec=1.35,
            gap_voice_rms_ratio=0.28,
            gap_max_voice_rms_ratio=0.80,
            overlong_ratio=2.8,
            overlong_max_token_len=5,
            overlong_prob_threshold=0.72,
            overlong_min_excess_sec=0.18,
            sentence_boundary_gap_sec=1.05,
        )
    if key not in ("conservative", ""):
        raise ValueError(
            f"Unknown filler sensitivity {name!r}; use conservative, balanced, or aggressive."
        )
    return FillerDetectionConfig()
