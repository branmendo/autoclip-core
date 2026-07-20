"""Unit tests for audio enhancement presets."""

from pathlib import Path

import pytest

from autoclip.audio_enhance import (
    AudioEnhanceError,
    default_output_path,
    filter_chain_for_preset,
    normalize_preset,
)


def test_normalize_preset_accepts_aliases() -> None:
    assert normalize_preset("Denoise") == "denoise"
    assert normalize_preset("  broadcast  ") == "broadcast"


def test_normalize_preset_rejects_unknown() -> None:
    with pytest.raises(AudioEnhanceError, match="Unknown preset"):
        normalize_preset("studio")


@pytest.mark.parametrize(
    ("preset", "expected_substrings"),
    [
        ("denoise", ["afftdn", "highpass=f=80"]),
        ("normalize", ["loudnorm=I=-16"]),
        ("broadcast", ["afftdn", "highpass=f=80", "loudnorm=I=-16"]),
    ],
)
def test_filter_chain_for_preset(preset: str, expected_substrings: list[str]) -> None:
    chain = filter_chain_for_preset(preset)
    for part in expected_substrings:
        assert part in chain


def test_default_output_path() -> None:
    path = default_output_path(Path("/tmp/sample.mp4"), "normalize")
    assert path.name == "sample_normalize.wav"
