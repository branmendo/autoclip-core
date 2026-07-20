"""Unit tests for keep-segment inversion (compose)."""

from autoclip.compose import (
    KeepSegment,
    _build_filter_complex,
    _clamp_crossfade_sec,
    cuts_to_keep_segments,
)
from autoclip.models import CutWindow


def test_no_cuts_keeps_full_duration() -> None:
    segments = cuts_to_keep_segments([], duration_sec=10.0, min_keep_segment_sec=0.0)
    assert segments == [KeepSegment(0.0, 10.0)]


def test_single_cut_splits_timeline() -> None:
    cuts = [CutWindow(2.0, 5.0, kind="filler")]
    segments = cuts_to_keep_segments(cuts, duration_sec=10.0, min_keep_segment_sec=0.0)
    assert segments == [KeepSegment(0.0, 2.0), KeepSegment(5.0, 10.0)]


def test_merged_overlapping_cuts() -> None:
    cuts = [
        CutWindow(1.0, 2.5, kind="filler"),
        CutWindow(2.0, 4.0, kind="pause"),
    ]
    segments = cuts_to_keep_segments(cuts, duration_sec=8.0, min_keep_segment_sec=0.0)
    assert segments == [KeepSegment(0.0, 1.0), KeepSegment(4.0, 8.0)]


def test_drops_short_keep_segment() -> None:
    cuts = [
        CutWindow(1.0, 2.0, kind="filler"),
        CutWindow(2.2, 3.0, kind="filler"),
    ]
    segments = cuts_to_keep_segments(
        cuts,
        duration_sec=10.0,
        min_keep_segment_sec=0.3,
        merge_gap_sec=0.0,
    )
    assert segments == [KeepSegment(0.0, 1.0), KeepSegment(3.0, 10.0)]


def test_clamps_cuts_to_duration() -> None:
    cuts = [CutWindow(-1.0, 2.0, kind="pause"), CutWindow(9.0, 15.0, kind="pause")]
    segments = cuts_to_keep_segments(cuts, duration_sec=10.0, min_keep_segment_sec=0.0)
    assert segments == [KeepSegment(2.0, 9.0)]


def test_hard_concat_when_crossfade_disabled() -> None:
    segments = [KeepSegment(0.0, 2.0), KeepSegment(5.0, 8.0)]
    graph, video_out, audio_out = _build_filter_complex(
        segments,
        has_video=True,
        has_audio=True,
        crossfade_sec=0.0,
    )
    assert video_out == "[outv]"
    assert audio_out == "[outa]"
    assert "acrossfade" not in graph
    assert "concat=n=2:v=0:a=1[outa]" in graph
    assert "trim=start=0.000000:end=2.000000" in graph
    assert "trim=start=5.000000:end=8.000000" in graph


def test_acrossfade_chain_and_video_junction_trim() -> None:
    segments = [KeepSegment(0.0, 2.0), KeepSegment(5.0, 8.0)]
    graph, _video_out, audio_out = _build_filter_complex(
        segments,
        has_video=True,
        has_audio=True,
        crossfade_sec=0.04,
    )
    assert audio_out == "[outa]"
    assert "acrossfade=d=0.040000:c1=tri:c2=tri[outa]" in graph
    assert "concat=n=2:v=0:a=1" not in graph
    # Video loses half the fade on each side of the junction (A/V sync).
    assert "trim=start=0.000000:end=1.980000" in graph
    assert "trim=start=5.020000:end=8.000000" in graph
    # Audio keeps full keep-segment bounds for the overlap mix.
    assert "atrim=start=0.000000:end=2.000000" in graph
    assert "atrim=start=5.000000:end=8.000000" in graph


def test_crossfade_clamped_for_short_segments() -> None:
    segments = [KeepSegment(0.0, 0.1), KeepSegment(1.0, 1.1)]
    assert _clamp_crossfade_sec(segments, 0.08) == 0.05
    graph, _, _ = _build_filter_complex(
        segments,
        has_video=False,
        has_audio=True,
        crossfade_sec=0.08,
    )
    assert "acrossfade=d=0.050000" in graph


def test_crossfade_noop_for_single_segment() -> None:
    segments = [KeepSegment(0.0, 5.0)]
    assert _clamp_crossfade_sec(segments, 0.03) == 0.0
    graph, _, _ = _build_filter_complex(
        segments,
        has_video=False,
        has_audio=True,
        crossfade_sec=0.03,
    )
    assert "acrossfade" not in graph
    assert "concat=n=1:v=0:a=1[outa]" in graph
