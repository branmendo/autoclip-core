"""Heuristic viral-style metrics and clip suggestions from transcripts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.table import Table

from autoclip.compose import load_cuts_json
from autoclip.constants import (
    CLIP_WINDOW_DURATIONS_SEC,
    DEFAULT_FILLER_WORDS,
    HIGH_FILLER_RATIO_THRESHOLD,
    HOOK_DEAD_AIR_WINDOW_SEC,
    HOOK_WINDOW_3_SEC,
    HOOK_WINDOW_5_SEC,
    LONG_PAUSE_IN_CLIP_SEC,
    MIN_INTERNAL_PAUSE_SEC,
    SLOW_HOOK_WPM_THRESHOLD,
    TOP_SUGGESTED_CLIPS,
)
from autoclip.fillers import count_filler_words
from autoclip.models import (
    CutWindow,
    Transcript,
    TranscriptSegment,
    WordTimestamp,
    merge_cut_windows,
    total_cut_duration,
)


@dataclass
class SuggestedClip:
    """Scored time window suitable for a short-form clip."""

    rank: int
    start: float
    end: float
    score: float
    duration_sec: float

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "start": self.start,
            "end": self.end,
            "score": round(self.score, 1),
            "duration_sec": self.duration_sec,
        }


@dataclass
class ViralReport:
    """Heuristic analysis report for a transcript (and optional post-edit cuts)."""

    source: str
    duration_sec: float
    hook_score: int
    pace_wpm: float
    filler_ratio: float
    pause_ratio: float
    fillers_removed: int = 0
    pauses_removed: int = 0
    retakes_removed: int = 0
    filler_ratio_before_edit: float | None = None
    retention_risks: list[str] = field(default_factory=list)
    suggested_clips: list[SuggestedClip] = field(default_factory=list)

    def to_dict(self) -> dict:
        payload: dict = {
            "source": self.source,
            "duration_sec": self.duration_sec,
            "hook_score": self.hook_score,
            "pace_wpm": round(self.pace_wpm, 1),
            "filler_ratio": round(self.filler_ratio, 4),
            "pause_ratio": round(self.pause_ratio, 4),
            "fillers_removed": self.fillers_removed,
            "pauses_removed": self.pauses_removed,
            "retakes_removed": self.retakes_removed,
            "retention_risks": self.retention_risks,
            "suggested_clips": [clip.to_dict() for clip in self.suggested_clips],
        }
        if self.filler_ratio_before_edit is not None:
            payload["filler_ratio_before_edit"] = round(self.filler_ratio_before_edit, 4)
        return payload


def default_report_path(transcript_path: Path) -> Path:
    """Default report JSON alongside the transcript file."""
    return transcript_path.with_suffix(".report.json")


def analyze_transcript(
    transcript: Transcript,
    *,
    cuts: list[CutWindow] | None = None,
    filler_words: Sequence[str] | None = None,
) -> ViralReport:
    """
    Compute hook score, pace, filler/pause ratios, risks, and clip suggestions.

    When *cuts* are provided, metrics use the edited timeline (timestamps remapped)
    and removal counts are taken from the cut windows.
    """
    phrases = list(filler_words) if filler_words is not None else list(DEFAULT_FILLER_WORDS)
    original = transcript
    filler_before = _filler_ratio(original, filler_words=phrases)

    fillers_removed = 0
    pauses_removed = 0
    retakes_removed = 0
    working = original

    if cuts:
        merged = merge_cut_windows(cuts)
        fillers_removed = sum(1 for c in merged if c.kind.startswith("filler"))
        pauses_removed = sum(1 for c in merged if c.kind == "pause")
        retakes_removed = sum(1 for c in merged if c.kind == "retake")
        working = remap_transcript_after_cuts(original, merged)

    duration = working.duration_sec or original.duration_sec
    filler_ratio = _filler_ratio(working, filler_words=phrases)
    pause_ratio = _pause_ratio(working)
    pace_wpm = _pace_wpm(working)
    hook_score = _hook_score(working, filler_words=phrases)
    risks = _retention_risks(working, filler_ratio=filler_ratio, filler_words=phrases)
    clips = _suggest_clips(working, filler_words=phrases)

    return ViralReport(
        source=original.source,
        duration_sec=duration,
        hook_score=hook_score,
        pace_wpm=pace_wpm,
        filler_ratio=filler_ratio,
        pause_ratio=pause_ratio,
        fillers_removed=fillers_removed,
        pauses_removed=pauses_removed,
        retakes_removed=retakes_removed,
        filler_ratio_before_edit=filler_before if cuts else None,
        retention_risks=risks,
        suggested_clips=clips,
    )


def analyze_transcript_file(
    transcript_path: Path,
    *,
    cuts_path: Path | None = None,
    filler_words: Sequence[str] | None = None,
) -> ViralReport:
    """Load transcript (and optional cuts.json) and run analysis."""
    transcript = Transcript.load_json(transcript_path)
    cuts: list[CutWindow] | None = None
    if cuts_path is not None:
        cuts, _meta = load_cuts_json(cuts_path)
    return analyze_transcript(
        transcript,
        cuts=cuts,
        filler_words=filler_words,
    )


def write_report(report: ViralReport, path: Path) -> Path:
    """Write report JSON to disk."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def print_report_summary(report: ViralReport, *, console: Console | None = None) -> None:
    """Print a human-readable summary table to the terminal."""
    out = console or Console()
    out.print(f"Hook score:     {report.hook_score}/100")
    out.print(f"Pace:           {report.pace_wpm:.0f} WPM")
    filler_pct = report.filler_ratio * 100
    filler_line = f"Filler ratio:   {filler_pct:.1f}%"
    if report.fillers_removed:
        filler_line += f" (removed {report.fillers_removed} instances)"
    elif report.filler_ratio_before_edit is not None:
        before_pct = report.filler_ratio_before_edit * 100
        filler_line += f" (was {before_pct:.1f}% before edit)"
    out.print(filler_line)
    pause_pct = report.pause_ratio * 100
    pause_line = f"Pause ratio:    {pause_pct:.1f}%"
    if report.pauses_removed:
        pause_line += f" (removed {report.pauses_removed} pauses)"
    out.print(pause_line)
    if report.retakes_removed:
        out.print(f"Retakes removed: {report.retakes_removed}")

    if report.retention_risks:
        out.print("Retention risks:")
        for risk in report.retention_risks:
            out.print(f"  - {risk.replace('_', ' ')}")

    if report.suggested_clips:
        out.print("Suggested clips:")
        table = Table(show_header=True, header_style="bold")
        table.add_column("#")
        table.add_column("Start")
        table.add_column("End")
        table.add_column("Score", justify="right")
        for clip in report.suggested_clips:
            table.add_row(
                str(clip.rank),
                _format_timestamp(clip.start),
                _format_timestamp(clip.end),
                str(int(round(clip.score))),
            )
        out.print(table)


def remap_transcript_after_cuts(
    transcript: Transcript,
    cuts: list[CutWindow],
) -> Transcript:
    """Drop cut regions and shift remaining word timestamps to the edited timeline."""
    merged = merge_cut_windows(cuts)
    if not merged:
        return transcript

    new_segments: list[TranscriptSegment] = []
    for segment in transcript.segments:
        new_words: list[WordTimestamp] = []
        for word in segment.words:
            if _time_inside_cut(word.start, merged) or _time_inside_cut(word.end, merged):
                continue
            new_words.append(
                WordTimestamp(
                    word=word.word,
                    start=_map_time_to_edited(word.start, merged),
                    end=_map_time_to_edited(word.end, merged),
                    probability=word.probability,
                )
            )
        if not new_words:
            continue
        new_segments.append(
            TranscriptSegment(
                id=len(new_segments),
                start=new_words[0].start,
                end=new_words[-1].end,
                text=segment.text,
                words=new_words,
            )
        )

    edited_duration = max(
        0.0,
        transcript.duration_sec - total_cut_duration(merged, gap_sec=0.0),
    )
    if new_segments:
        edited_duration = max(edited_duration, new_segments[-1].end)

    return Transcript(
        source=transcript.source,
        duration_sec=edited_duration,
        language=transcript.language,
        segments=new_segments,
    )


def _map_time_to_edited(t: float, merged_cuts: list[CutWindow]) -> float:
    """Map an original-timeline timestamp to the edited timeline."""
    removed = 0.0
    for cut in merged_cuts:
        if t >= cut.end:
            removed += cut.duration
        elif t < cut.start:
            break
    return max(0.0, t - removed)


def _time_inside_cut(t: float, merged_cuts: list[CutWindow]) -> bool:
    return any(cut.start <= t < cut.end for cut in merged_cuts)


def _iter_words(transcript: Transcript) -> list[WordTimestamp]:
    words: list[WordTimestamp] = []
    for segment in transcript.segments:
        words.extend(segment.words)
    return words


def _words_in_range(words: list[WordTimestamp], start: float, end: float) -> list[WordTimestamp]:
    return [w for w in words if w.start < end and w.end > start]


def _filler_ratio(transcript: Transcript, *, filler_words: Sequence[str]) -> float:
    words = _iter_words(transcript)
    if not words:
        return 0.0
    fillers = count_filler_words(transcript, filler_words=filler_words)
    return fillers / len(words)


def _pause_ratio(transcript: Transcript) -> float:
    duration = transcript.duration_sec
    if duration <= 0:
        return 0.0
    speech_sec = _merged_range_duration(
        [(seg.start, seg.end) for seg in transcript.segments if seg.end > seg.start]
    )
    if speech_sec <= 0 and (words := _iter_words(transcript)):
        speech_sec = _merged_range_duration([(w.start, w.end) for w in words])
    pause_sec = max(0.0, duration - speech_sec)
    return min(1.0, pause_sec / duration)


def _merged_range_duration(ranges: list[tuple[float, float]]) -> float:
    if not ranges:
        return 0.0
    sorted_ranges = sorted(ranges, key=lambda r: r[0])
    total = 0.0
    cur_start, cur_end = sorted_ranges[0]
    for start, end in sorted_ranges[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    total += cur_end - cur_start
    return total


def _pace_wpm(transcript: Transcript) -> float:
    words = _iter_words(transcript)
    if not words:
        return 0.0
    speech_sec = _speech_active_duration(transcript, words)
    if speech_sec <= 0:
        return 0.0
    return len(words) / (speech_sec / 60.0)


def _speech_active_duration(
    transcript: Transcript,
    words: list[WordTimestamp],
) -> float:
    """Seconds of timeline treated as speech-active (segments or word spans)."""
    if transcript.segments:
        span_start = transcript.segments[0].start
        span_end = transcript.segments[-1].end
        if span_end > span_start:
            return span_end - span_start
    if len(words) >= 2:
        return words[-1].end - words[0].start
    if words:
        return max(words[0].end - words[0].start, 0.1)
    return transcript.duration_sec


def _hook_score(transcript: Transcript, *, filler_words: Sequence[str]) -> int:
    words = _iter_words(transcript)
    in_3 = _words_in_range(words, 0.0, HOOK_WINDOW_3_SEC)
    in_5 = _words_in_range(words, 0.0, HOOK_WINDOW_5_SEC)
    wc3 = len(in_3)
    wc5 = len(in_5)

    text_5 = " ".join(seg.text for seg in transcript.segments if seg.start < HOOK_WINDOW_5_SEC)
    has_punct = "?" in text_5 or "!" in text_5

    fillers_5 = count_filler_words(
        _transcript_slice(transcript, 0.0, HOOK_WINDOW_5_SEC),
        filler_words=filler_words,
    )
    filler_density_5 = fillers_5 / wc5 if wc5 else 0.0

    score = 0.0
    score += min(30.0, wc3 * 5.0)
    score += min(15.0, max(0, wc5 - wc3) * 2.5)
    if has_punct:
        score += 15.0
    score += max(0.0, 40.0 - filler_density_5 * 250.0)
    if wc3 >= 4:
        score += 10.0
    return int(min(100, max(0, round(score))))


def _transcript_slice(transcript: Transcript, start: float, end: float) -> Transcript:
    segments: list[TranscriptSegment] = []
    for segment in transcript.segments:
        if segment.end <= start or segment.start >= end:
            continue
        words = [w for w in segment.words if w.start < end and w.end > start]
        segments.append(
            TranscriptSegment(
                id=len(segments),
                start=max(segment.start, start),
                end=min(segment.end, end),
                text=segment.text,
                words=words,
            )
        )
    return Transcript(
        source=transcript.source,
        duration_sec=end - start,
        language=transcript.language,
        segments=segments,
    )


def _pace_in_range(words: list[WordTimestamp], start: float, end: float) -> float:
    window_words = _words_in_range(words, start, end)
    if not window_words:
        return 0.0
    span = window_words[-1].end - window_words[0].start
    if span <= 0:
        return 0.0
    return len(window_words) / (span / 60.0)


def _retention_risks(
    transcript: Transcript,
    *,
    filler_ratio: float,
    filler_words: Sequence[str],
) -> list[str]:
    risks: list[str] = []
    words = _iter_words(transcript)

    hook_wpm = _pace_in_range(words, 0.0, HOOK_WINDOW_5_SEC)
    if hook_wpm > 0 and hook_wpm < SLOW_HOOK_WPM_THRESHOLD:
        risks.append("slow_hook")

    if _longest_pause_in_range(transcript, 0.0, HOOK_DEAD_AIR_WINDOW_SEC) >= LONG_PAUSE_IN_CLIP_SEC:
        risks.append("dead_air_opening")

    if filler_ratio >= HIGH_FILLER_RATIO_THRESHOLD:
        risks.append("high_filler_rate")

    return risks


def _longest_pause_in_range(transcript: Transcript, start: float, end: float) -> float:
    longest = 0.0
    segments = [s for s in transcript.segments if s.end > start and s.start < end]
    for left, right in zip(segments, segments[1:], strict=False):
        gap = right.start - left.end
        if gap > longest:
            longest = gap
    words = _iter_words(transcript)
    in_range = _words_in_range(words, start, end)
    for left, right in zip(in_range, in_range[1:], strict=False):
        gap = right.start - left.end
        if gap > longest:
            longest = gap
    if in_range and in_range[0].start > start:
        longest = max(longest, in_range[0].start - start)
    return longest


def _suggest_clips(
    transcript: Transcript,
    *,
    filler_words: Sequence[str],
) -> list[SuggestedClip]:
    duration = transcript.duration_sec
    if duration <= 0:
        return []

    words = _iter_words(transcript)
    candidates: list[tuple[float, float, float]] = []

    for window_sec in CLIP_WINDOW_DURATIONS_SEC:
        if duration < window_sec * 0.5:
            continue
        step = window_sec / 3.0
        start = 0.0
        while start + window_sec <= duration + 1e-6:
            end = min(start + window_sec, duration)
            score = _score_clip_window(
                transcript,
                words,
                start,
                end,
                filler_words=filler_words,
            )
            if score > 0:
                candidates.append((start, end, score))
            start += step

    candidates.sort(key=lambda item: item[2], reverse=True)
    chosen: list[SuggestedClip] = []
    used_ranges: list[tuple[float, float]] = []

    for start, end, score in candidates:
        if any(_ranges_overlap(start, end, u_start, u_end) for u_start, u_end in used_ranges):
            continue
        rank = len(chosen) + 1
        chosen.append(
            SuggestedClip(
                rank=rank,
                start=start,
                end=end,
                score=score,
                duration_sec=end - start,
            )
        )
        used_ranges.append((start, end))
        if len(chosen) >= TOP_SUGGESTED_CLIPS:
            break

    return chosen


def _ranges_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    return a_start < b_end and b_start < a_end


def _score_clip_window(
    transcript: Transcript,
    words: list[WordTimestamp],
    start: float,
    end: float,
    *,
    filler_words: Sequence[str],
) -> float:
    window_words = _words_in_range(words, start, end)
    if len(window_words) < 3:
        return 0.0

    wpm = _pace_in_range(words, start, end)
    if wpm <= 0:
        return 0.0

    slice_transcript = _transcript_slice(transcript, start, end)
    fillers = count_filler_words(slice_transcript, filler_words=filler_words)
    filler_density = fillers / len(window_words)
    longest_pause = _longest_pause_in_range(slice_transcript, 0.0, end - start)

    score = min(50.0, wpm / 3.0)
    score += max(0.0, 30.0 - filler_density * 300.0)
    if longest_pause >= LONG_PAUSE_IN_CLIP_SEC:
        score -= 25.0
    elif longest_pause >= MIN_INTERNAL_PAUSE_SEC:
        score -= min(15.0, longest_pause * 5.0)
    return max(0.0, score)


def _format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"
