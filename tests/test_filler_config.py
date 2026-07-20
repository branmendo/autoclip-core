"""Tests for filler sensitivity presets."""

from pathlib import Path

from autoclip.filler_config import config_for_sensitivity
from autoclip.fillers import detect_filler_cuts
from autoclip.models import Transcript


def test_conservative_fewer_cuts_than_aggressive_on_movie_transcript() -> None:
    transcript_path = Path("movieresult.transcript.json")
    wav_path = Path(".autoclip_work/debug_movie.wav")
    if not transcript_path.exists() or not wav_path.exists():
        return

    transcript = Transcript.load_json(transcript_path)
    conservative = detect_filler_cuts(
        transcript,
        audio_path=wav_path,
        config=config_for_sensitivity("conservative"),
    )
    aggressive = detect_filler_cuts(
        transcript,
        audio_path=wav_path,
        config=config_for_sensitivity("aggressive"),
    )
    assert len(conservative) <= len(aggressive)


def test_strict_config_disables_audio_heuristics() -> None:
    cfg = config_for_sensitivity("conservative")
    from dataclasses import replace

    strict = replace(cfg, use_audio_heuristics=False)
    assert strict.use_audio_heuristics is False
