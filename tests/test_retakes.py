"""Unit tests for retake (false-start) detection."""

from autoclip.models import Transcript, TranscriptSegment, WordTimestamp
from autoclip.retakes import detect_retake_cuts


def _word(text: str, start: float, end: float) -> WordTimestamp:
    return WordTimestamp(word=text, start=start, end=end, probability=0.99)


def _timed_words(texts: list[str], *, start: float = 0.0, dur: float = 0.3, gap: float = 0.05) -> list[WordTimestamp]:
    words: list[WordTimestamp] = []
    t = start
    for text in texts:
        words.append(_word(text, t, t + dur))
        t += dur + gap
    return words


def _transcript(words: list[WordTimestamp], *, duration: float | None = None) -> Transcript:
    end = words[-1].end if words else 0.0
    return Transcript(
        source="test.mp4",
        duration_sec=duration if duration is not None else end + 1.0,
        language="en",
        segments=[
            TranscriptSegment(
                id=0,
                start=words[0].start if words else 0.0,
                end=end,
                text=" ".join(w.word for w in words),
                words=words,
            )
        ],
    )


def test_detects_classic_false_start_retake() -> None:
    # "I think we should" ... "I think we should go with that"
    abandoned = _timed_words(["I", "think", "we", "should"], start=0.0)
    # pause / stumble
    restart = _timed_words(
        ["I", "think", "we", "should", "go", "with", "that"],
        start=abandoned[-1].end + 0.5,
    )
    transcript = _transcript(abandoned + restart)

    cuts = detect_retake_cuts(transcript)
    assert len(cuts) == 1
    assert cuts[0].kind == "retake"
    assert cuts[0].start == abandoned[0].start
    assert cuts[0].end == restart[0].start


def test_detects_near_duplicate_with_punctuation() -> None:
    abandoned = _timed_words(["The", "thing", "is,"], start=1.0)
    restart = _timed_words(
        ["The", "thing", "is", "that", "budgets", "matter"],
        start=abandoned[-1].end + 0.4,
    )
    transcript = _transcript(abandoned + restart)

    cuts = detect_retake_cuts(transcript)
    assert len(cuts) == 1
    assert cuts[0].start == 1.0
    assert cuts[0].end == restart[0].start


def test_skips_intentional_duplicate_ending() -> None:
    # Exact repeat at end with no continuation and no gap — not a retake.
    first = _timed_words(["thank", "you", "everyone"], start=0.0, gap=0.02)
    second = _timed_words(
        ["thank", "you", "everyone"],
        start=first[-1].end + 0.02,
        gap=0.02,
    )
    transcript = _transcript(first + second)

    cuts = detect_retake_cuts(transcript)
    assert cuts == []


def test_skips_unrelated_adjacent_phrases() -> None:
    words = _timed_words(
        ["today", "we", "cover", "taxes", "and", "then", "we", "discuss", "hiring"],
        start=0.0,
    )
    transcript = _transcript(words)
    assert detect_retake_cuts(transcript) == []


def test_does_not_double_cut_overlapping_retakes() -> None:
    abandoned = _timed_words(["we", "need", "to", "ship"], start=0.0)
    restart = _timed_words(
        ["we", "need", "to", "ship", "this", "week", "for", "sure"],
        start=abandoned[-1].end + 0.6,
    )
    transcript = _transcript(abandoned + restart)

    cuts = detect_retake_cuts(transcript)
    assert len(cuts) == 1
    assert cuts[0].end == restart[0].start
