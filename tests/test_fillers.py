"""Unit tests for filler detection and cut merging."""

from autoclip.fillers import detect_filler_cuts
from autoclip.models import (
    CutWindow,
    Transcript,
    TranscriptSegment,
    WordTimestamp,
    merge_cut_windows,
)


def _word(text: str, start: float, end: float) -> WordTimestamp:
    return WordTimestamp(word=text, start=start, end=end, probability=0.99)


def _transcript(*segments: TranscriptSegment) -> Transcript:
    return Transcript(source="test.mp4", duration_sec=30.0, language="en", segments=list(segments))


def test_detect_single_filler_with_padding() -> None:
    transcript = _transcript(
        TranscriptSegment(
            id=0,
            start=0.0,
            end=2.0,
            text="um hello",
            words=[
                _word("um", 1.0, 1.2),
                _word("hello", 1.3, 1.8),
            ],
        )
    )
    cuts = detect_filler_cuts(transcript, filler_words=["um"], padding_sec=0.1)
    assert len(cuts) == 1
    assert cuts[0].kind == "filler_text"
    assert cuts[0].start == 0.9
    assert cuts[0].end == 1.3


def test_detect_multi_word_filler() -> None:
    transcript = _transcript(
        TranscriptSegment(
            id=0,
            start=0.0,
            end=3.0,
            text="you know right",
            words=[
                _word("you", 0.5, 0.7),
                _word("know", 0.71, 0.95),
                _word("right", 1.0, 1.4),
            ],
        )
    )
    cuts = detect_filler_cuts(transcript, filler_words=["you know"], padding_sec=0.0)
    assert len(cuts) == 1
    assert cuts[0].start == 0.5
    assert cuts[0].end == 0.95


def test_merge_nearby_filler_cuts() -> None:
    windows = [
        CutWindow(1.0, 1.2, kind="filler"),
        CutWindow(1.25, 1.5, kind="filler"),
    ]
    merged = merge_cut_windows(windows, gap_sec=0.2)
    assert len(merged) == 1
    assert merged[0].start == 1.0
    assert merged[0].end == 1.5


def test_filler_merge_combines_adjacent_hits() -> None:
    transcript = _transcript(
        TranscriptSegment(
            id=0,
            start=0.0,
            end=2.0,
            text="um uh",
            words=[
                _word("um", 1.0, 1.1),
                _word("uh", 1.15, 1.25),
            ],
        )
    )
    cuts = detect_filler_cuts(
        transcript,
        filler_words=["um", "uh"],
        padding_sec=0.0,
        merge_gap_sec=0.2,
    )
    assert len(cuts) == 1
    assert cuts[0].start == 1.0
    assert cuts[0].end == 1.25
