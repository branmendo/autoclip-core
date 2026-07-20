"""Unit tests for pause detection and removal guardrails."""

import pytest

from autoclip.models import (
    CutWindow,
    Transcript,
    TranscriptSegment,
    WordTimestamp,
    merge_cut_windows,
)
from autoclip.pauses import (
    RemovalGuardrailError,
    detect_transcript_pause_cuts,
    enforce_removal_guardrail,
)


def _word(text: str, start: float, end: float) -> WordTimestamp:
    return WordTimestamp(word=text, start=start, end=end, probability=0.99)


def test_transcript_segment_gap_cuts_excess_pause() -> None:
    transcript = Transcript(
        source="test.mp4",
        duration_sec=20.0,
        language="en",
        segments=[
            TranscriptSegment(id=0, start=0.0, end=5.0, text="hi", words=[]),
            TranscriptSegment(id=1, start=8.0, end=10.0, text="there", words=[]),
        ],
    )
    cuts = detect_transcript_pause_cuts(transcript, max_pause_sec=2.0)
    assert len(cuts) == 1
    assert cuts[0].kind == "pause"
    assert cuts[0].start == 7.0
    assert cuts[0].end == 8.0


def test_transcript_word_gap_pause() -> None:
    transcript = Transcript(
        source="test.mp4",
        duration_sec=4.0,
        language="en",
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=5.0,
                text="a b",
                words=[
                    _word("a", 0.0, 0.5),
                    _word("b", 3.5, 4.0),
                ],
            )
        ],
    )
    cuts = detect_transcript_pause_cuts(transcript, max_pause_sec=1.0)
    assert len(cuts) == 1
    assert cuts[0].start == 1.5
    assert cuts[0].end == 3.5


def test_merge_overlapping_pause_cuts() -> None:
    windows = [
        CutWindow(5.0, 7.0, kind="pause"),
        CutWindow(6.5, 8.0, kind="pause"),
    ]
    merged = merge_cut_windows(windows, gap_sec=0.2)
    assert len(merged) == 1
    assert merged[0].start == 5.0
    assert merged[0].end == 8.0


def test_removal_guardrail_raises_without_force() -> None:
    cuts = [CutWindow(0.0, 5.0, kind="pause")]
    with pytest.raises(RemovalGuardrailError, match="40%"):
        enforce_removal_guardrail(cuts, duration_sec=10.0, force=False)


def test_removal_guardrail_allows_with_force() -> None:
    cuts = [CutWindow(0.0, 5.0, kind="pause")]
    assert enforce_removal_guardrail(cuts, duration_sec=10.0, force=True) == cuts
