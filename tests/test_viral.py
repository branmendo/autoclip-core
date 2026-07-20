"""Unit tests for viral heuristic analysis."""

from autoclip.models import (
    CutWindow,
    Transcript,
    TranscriptSegment,
    WordTimestamp,
)
from autoclip.viral import (
    _hook_score,
    _map_time_to_edited,
    _pause_ratio,
    analyze_transcript,
    remap_transcript_after_cuts,
)


def _word(text: str, start: float, end: float) -> WordTimestamp:
    return WordTimestamp(word=text, start=start, end=end, probability=0.99)


def _transcript(*segments: TranscriptSegment, duration: float = 60.0) -> Transcript:
    return Transcript(
        source="test.mp4",
        duration_sec=duration,
        language="en",
        segments=list(segments),
    )


def test_hook_score_rewards_fast_opening() -> None:
    transcript = _transcript(
        TranscriptSegment(
            id=0,
            start=0.0,
            end=4.0,
            text="Hey everyone welcome back today!",
            words=[
                _word("Hey", 0.1, 0.3),
                _word("everyone", 0.35, 0.7),
                _word("welcome", 0.75, 1.1),
                _word("back", 1.15, 1.4),
                _word("today", 1.45, 1.8),
            ],
        ),
        duration=30.0,
    )
    score = _hook_score(transcript, filler_words=["um", "uh"])
    assert score >= 50


def test_hook_score_penalizes_fillers_in_opening() -> None:
    clean = _transcript(
        TranscriptSegment(
            id=0,
            start=0.0,
            end=3.0,
            text="Quick intro without delay",
            words=[
                _word("Quick", 0.1, 0.4),
                _word("intro", 0.45, 0.8),
                _word("without", 0.85, 1.2),
                _word("delay", 1.25, 1.6),
            ],
        ),
        duration=20.0,
    )
    filler = _transcript(
        TranscriptSegment(
            id=0,
            start=0.0,
            end=3.0,
            text="um uh um uh um",
            words=[
                _word("um", 0.1, 0.3),
                _word("uh", 0.35, 0.55),
                _word("um", 0.6, 0.8),
                _word("uh", 0.85, 1.05),
                _word("um", 1.1, 1.3),
            ],
        ),
        duration=20.0,
    )
    assert _hook_score(clean, filler_words=["um", "uh"]) > _hook_score(
        filler, filler_words=["um", "uh"]
    )


def test_pause_ratio_from_segment_gaps() -> None:
    transcript = _transcript(
        TranscriptSegment(id=0, start=0.0, end=5.0, text="hi", words=[]),
        TranscriptSegment(id=1, start=15.0, end=20.0, text="there", words=[]),
        duration=20.0,
    )
    ratio = _pause_ratio(transcript)
    assert 0.4 < ratio < 0.6


def test_map_time_to_edited_subtracts_removed_ranges() -> None:
    cuts = [CutWindow(2.0, 5.0, kind="filler")]
    assert _map_time_to_edited(6.0, cuts) == 3.0
    assert _map_time_to_edited(1.0, cuts) == 1.0


def test_remap_transcript_drops_cut_words() -> None:
    transcript = _transcript(
        TranscriptSegment(
            id=0,
            start=0.0,
            end=5.0,
            text="um hello",
            words=[
                _word("um", 1.0, 1.5),
                _word("hello", 2.0, 2.5),
            ],
        ),
        duration=10.0,
    )
    remapped = remap_transcript_after_cuts(
        transcript,
        [CutWindow(0.9, 1.6, kind="filler")],
    )
    assert len(remapped.segments) == 1
    assert len(remapped.segments[0].words) == 1
    assert remapped.segments[0].words[0].word == "hello"
    assert remapped.segments[0].words[0].start < 1.5


def test_analyze_with_cuts_reports_removals() -> None:
    transcript = _transcript(
        TranscriptSegment(
            id=0,
            start=0.0,
            end=10.0,
            text="um hello there",
            words=[
                _word("um", 1.0, 1.3),
                _word("hello", 2.0, 2.4),
                _word("there", 3.0, 3.4),
            ],
        ),
        duration=10.0,
    )
    cuts = [
        CutWindow(0.9, 1.4, kind="filler"),
        CutWindow(5.0, 8.0, kind="pause"),
    ]
    report = analyze_transcript(transcript, cuts=cuts)
    assert report.fillers_removed == 1
    assert report.pauses_removed == 1
    assert report.filler_ratio_before_edit is not None
    assert report.filler_ratio_before_edit > report.filler_ratio
    assert report.suggested_clips or report.hook_score >= 0


def test_analyze_produces_suggested_clips_for_long_content() -> None:
    words = []
    t = 0.0
    for i in range(80):
        words.append(_word(f"w{i}", t, t + 0.4))
        t += 0.45
    transcript = _transcript(
        TranscriptSegment(
            id=0,
            start=0.0,
            end=t,
            text=" ".join(w.word for w in words),
            words=words,
        ),
        duration=90.0,
    )
    report = analyze_transcript(transcript)
    assert report.pace_wpm > 0
    assert len(report.suggested_clips) >= 1
    payload = report.to_dict()
    assert "hook_score" in payload
    assert payload["hook_score"] <= 100
