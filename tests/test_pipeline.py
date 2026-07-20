"""Tests for process pipeline helpers."""

from pathlib import Path

from autoclip.models import CutWindow, Transcript, TranscriptSegment, WordTimestamp
from autoclip.pipeline import (
    artifact_paths,
    explain_no_cuts,
    parse_filler_words_option,
    run_process,
)


def test_artifact_paths(tmp_path: Path) -> None:
    out = tmp_path / "final_clip.mp4"
    transcript, cuts, report = artifact_paths(out)
    assert transcript == tmp_path / "final_clip.transcript.json"
    assert cuts == tmp_path / "final_clip.cuts.json"
    assert report == tmp_path / "final_clip.transcript.report.json"


def test_parse_filler_words_option() -> None:
    assert parse_filler_words_option(None) is None
    assert parse_filler_words_option("") is None
    assert parse_filler_words_option("um, uh ,like") == ["um", "uh", "like"]


def test_build_cuts_guardrail_via_run_process_no_video(tmp_path, monkeypatch) -> None:
    """Guardrail triggers when pause cuts would remove too much of the timeline."""
    input_video = tmp_path / "in.mp4"
    input_video.write_bytes(b"fake")
    output = tmp_path / "out.mp4"

    transcript = Transcript(
        source=str(input_video),
        duration_sec=10.0,
        language="en",
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=1.0,
                text="hello",
                words=[WordTimestamp("hello", 0.0, 1.0, 0.99)],
            ),
            TranscriptSegment(
                id=1,
                start=9.0,
                end=10.0,
                text="world",
                words=[WordTimestamp("world", 9.0, 10.0, 0.99)],
            ),
        ],
    )

    def fake_probe(path, verbose=False):
        from autoclip.ffmpeg_util import MediaProbe

        return MediaProbe(
            path=path,
            duration_sec=10.0,
            format_name="mp4",
            has_video=True,
            has_audio=True,
            width=640,
            height=480,
            sample_rate=48_000,
        )

    def fake_extract(input_path, output_path, **kwargs):
        output_path.write_bytes(b"wav")
        return output_path

    def fake_transcribe_audio(*args, **kwargs):
        return transcript

    def fake_pause_cuts(transcript_obj, max_pause, **kwargs):
        return [CutWindow(1.0, 9.0, kind="pause")]

    monkeypatch.setattr("autoclip.pipeline.probe", fake_probe)
    monkeypatch.setattr("autoclip.pipeline.extract_audio", fake_extract)
    monkeypatch.setattr("autoclip.pipeline.transcribe_audio", fake_transcribe_audio)
    monkeypatch.setattr("autoclip.pipeline.detect_pause_cuts", fake_pause_cuts)

    import pytest

    from autoclip.pipeline import ProcessError

    with pytest.raises(ProcessError, match="exceeds"):
        run_process(
            input_video,
            output,
            max_pause=2.0,
            work_dir=tmp_path / "work",
            keep_temp=True,
        )


def test_explain_no_cuts_for_movie_transcript(tmp_path: Path) -> None:
    transcript = Transcript(
        source="test.mov",
        duration_sec=69.0,
        language="en",
        segments=[
            TranscriptSegment(
                id=0,
                start=0.0,
                end=5.0,
                text="hello",
                words=[WordTimestamp("hello", 0.0, 5.0, 0.99)],
            ),
            TranscriptSegment(
                id=1,
                start=6.1,
                end=10.0,
                text="world",
                words=[WordTimestamp("world", 6.1, 10.0, 0.99)],
            ),
        ],
    )
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"wav")

    reasons = explain_no_cuts(
        transcript,
        audio_path=audio,
        remove_fillers=True,
        max_pause=1.5,
        filler_cuts=0,
        pause_cuts=0,
    )
    assert any("filler" in reason.lower() for reason in reasons)
    assert any("max-pause" in reason.lower() for reason in reasons)
