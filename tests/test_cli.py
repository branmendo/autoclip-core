"""CLI option parsing tests."""

from pathlib import Path

from typer.testing import CliRunner

from autoclip.cli import app

runner = CliRunner()


def test_process_accepts_verbose_after_subcommand(tmp_path: Path) -> None:
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"not a real video")
    out = tmp_path / "out.mp4"

    result = runner.invoke(
        app,
        [
            "process",
            str(video),
            "-o",
            str(out),
            "--verbose",
            "--dry-run",
        ],
    )

    assert "No such option '--verbose'" not in result.output


def test_process_help_lists_remove_retakes() -> None:
    result = runner.invoke(app, ["process", "--help"])
    assert result.exit_code == 0
    assert "--remove-retakes" in result.output
