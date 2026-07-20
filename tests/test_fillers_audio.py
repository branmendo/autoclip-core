"""Tests for audio-based filler detection."""

import math
import struct
import wave
from pathlib import Path

from autoclip.filler_config import config_for_sensitivity
from autoclip.fillers import detect_filler_cuts
from autoclip.fillers_audio import detect_audio_filler_cuts
from autoclip.models import Transcript, TranscriptSegment, WordTimestamp


def _write_tone_wav(path: Path, *, duration_sec: float, freq: int = 440) -> None:
    sample_rate = 16_000
    amplitude = 8000
    samples = [
        int(amplitude * math.sin(2 * math.pi * freq * i / sample_rate))
        for i in range(int(duration_sec * sample_rate))
    ]
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def test_detect_elongated_um_token() -> None:
    transcript = Transcript(
        source="test.mp4",
        duration_sec=5.0,
        language="en",
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=2.0,
                text="ummm hello",
                words=[
                    WordTimestamp("ummm", 0.5, 0.9, 0.99),
                    WordTimestamp("hello", 1.0, 1.5, 0.99),
                ],
            )
        ],
    )
    cuts = detect_filler_cuts(transcript, filler_words=["um"], padding_sec=0.0)
    assert len(cuts) == 1
    assert cuts[0].kind == "filler_text"


def test_detect_gap_filler_in_audio(tmp_path: Path) -> None:
    wav = tmp_path / "gap.wav"
    sample_rate = 16_000

    def tone_chunk(duration_sec: float, freq: int = 300) -> list[int]:
        return [
            int(6000 * math.sin(2 * math.pi * freq * i / sample_rate))
            for i in range(int(duration_sec * sample_rate))
        ]

    # hi [0-0.2] gap with um-like burst [0.45-0.75] there [1.0-1.2]
    chunks = (
        tone_chunk(0.2)
        + [0] * int(0.25 * sample_rate)
        + tone_chunk(0.3, freq=220)
        + [0] * int(0.25 * sample_rate)
        + tone_chunk(0.2)
    )
    with wave.open(str(wav), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(struct.pack(f"<{len(chunks)}h", *chunks))

    transcript = Transcript(
        source="test.mp4",
        duration_sec=len(chunks) / sample_rate,
        language="en",
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=1.2,
                text="hi there",
                words=[
                    WordTimestamp("hi", 0.0, 0.2, 0.99),
                    WordTimestamp("there", 1.0, 1.2, 0.99),
                ],
            )
        ],
    )
    cuts = detect_audio_filler_cuts(
        transcript,
        wav,
        config=config_for_sensitivity("balanced"),
    )
    assert cuts, "expected voiced inter-word gap to be detected as filler audio"
    assert cuts[0].kind == "filler_gap"


def test_detect_overlong_uncertain_word(tmp_path: Path) -> None:
    transcript = Transcript(
        source="test.mp4",
        duration_sec=5.0,
        language="en",
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=3.0,
                text="cut",
                words=[WordTimestamp("cut", 1.0, 2.5, 0.3)],
            )
        ],
    )
    wav = tmp_path / "tone.wav"
    _write_tone_wav(wav, duration_sec=3.0)
    cuts = detect_audio_filler_cuts(
        transcript,
        wav,
        config=config_for_sensitivity("conservative"),
    )
    assert cuts, "expected trailing audio on overlong low-confidence word"
    assert cuts[0].kind == "filler_overlong"
