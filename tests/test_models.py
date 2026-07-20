"""Tests for transcript models and export."""

from __future__ import annotations

import json
from pathlib import Path

from autoclip.models import Transcript, TranscriptSegment, WordTimestamp, transcript_output_paths


def test_transcript_json_roundtrip(tmp_path: Path) -> None:
    transcript = Transcript(
        source="/tmp/sample.mp4",
        duration_sec=10.5,
        language="en",
        segments=[
            TranscriptSegment(
                id=0,
                start=0.12,
                end=4.56,
                text="Hello world",
                words=[
                    WordTimestamp(word="Hello", start=0.12, end=0.4, probability=0.99),
                    WordTimestamp(word="world", start=0.41, end=0.8, probability=0.95),
                ],
            )
        ],
    )
    json_path = tmp_path / "out.json"
    transcript.write_json(json_path)
    loaded = Transcript.load_json(json_path)
    assert loaded.source == transcript.source
    assert loaded.duration_sec == transcript.duration_sec
    assert loaded.language == "en"
    assert len(loaded.segments) == 1
    assert loaded.segments[0].words[0].word == "Hello"

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["segments"][0]["words"][0]["probability"] == 0.99


def test_transcript_srt_format(tmp_path: Path) -> None:
    transcript = Transcript(
        source="x.mp4",
        duration_sec=5.0,
        language="en",
        segments=[
            TranscriptSegment(id=0, start=1.5, end=3.25, text="Test cue"),
        ],
    )
    srt_path = tmp_path / "out.srt"
    transcript.write_srt(srt_path)
    text = srt_path.read_text(encoding="utf-8")
    assert "1\n" in text or text.startswith("1\n")
    assert "00:00:01,500 --> 00:00:03,250" in text
    assert "Test cue" in text


def test_transcript_output_paths() -> None:
    json_p, srt_p = transcript_output_paths(Path("/data/foo.transcript.json"))
    assert srt_p == Path("/data/foo.transcript.srt")
