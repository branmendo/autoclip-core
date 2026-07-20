"""Filler word detection from word-level transcript timestamps."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from autoclip.constants import (
    CUT_MERGE_GAP_SEC,
    DEFAULT_FILLER_WORDS,
)
from autoclip.filler_config import FillerDetectionConfig, config_for_sensitivity
from autoclip.fillers_audio import detect_audio_filler_cuts
from autoclip.models import CutWindow, Transcript, WordTimestamp, merge_cut_windows

_TOKEN_RE = re.compile(r"[^\w']+")


def _normalize_token(word: str) -> str:
    """Lowercase token with punctuation stripped for matching."""
    return _TOKEN_RE.sub("", word).lower()


def _parse_filler_phrases(phrases: Sequence[str]) -> list[tuple[str, ...]]:
    """Normalize filler phrases to token tuples, longest first."""
    parsed: list[tuple[str, ...]] = []
    for phrase in phrases:
        tokens = tuple(_normalize_token(part) for part in phrase.split() if part.strip())
        if tokens:
            parsed.append(tokens)
    parsed.sort(key=len, reverse=True)
    return parsed


def _iter_transcript_words(transcript: Transcript) -> list[WordTimestamp]:
    words: list[WordTimestamp] = []
    for segment in transcript.segments:
        words.extend(segment.words)
    return words


def detect_filler_cuts(
    transcript: Transcript,
    *,
    filler_words: Sequence[str] | None = None,
    audio_path: Path | None = None,
    config: FillerDetectionConfig | None = None,
    padding_sec: float | None = None,
    merge_gap_sec: float = CUT_MERGE_GAP_SEC,
) -> list[CutWindow]:
    """
    Find cut windows for configured filler words/phrases.

    Matches are case-insensitive on whole words (including elongations like ummm).
    When audio_path is set, also detects fillers Whisper omitted from the transcript.
    """
    cfg = config or config_for_sensitivity("conservative")
    if padding_sec is not None:
        cfg = replace(cfg, padding_sec=padding_sec)

    phrases = filler_words if filler_words is not None else DEFAULT_FILLER_WORDS
    filler_tokens = _parse_filler_phrases(phrases)
    if not filler_tokens and (audio_path is None or not cfg.use_audio_heuristics):
        return []

    words = _iter_transcript_words(transcript)
    duration = transcript.duration_sec
    cuts: list[CutWindow] = []

    single_fillers = {token for phrase in filler_tokens for token in phrase if len(phrase) == 1}

    if filler_tokens and words:
        index = 0
        while index < len(words):
            matched: tuple[str, ...] | None = None
            for tokens in filler_tokens:
                if _tokens_match_at(
                    words,
                    index,
                    tokens,
                    single_token_fillers=single_fillers,
                ):
                    matched = tokens
                    break

            if matched is None:
                index += 1
                continue

            start = words[index].start
            end = words[index + len(matched) - 1].end
            cuts.append(
                _padded_filler_cut(
                    start,
                    end,
                    padding_sec=cfg.padding_sec,
                    duration_sec=duration,
                    kind="filler_text",
                )
            )
            index += len(matched)

    if audio_path is not None:
        cuts.extend(
            detect_audio_filler_cuts(
                transcript,
                audio_path,
                config=cfg,
                merge_gap_sec=merge_gap_sec,
            )
        )

    return merge_cut_windows(cuts, gap_sec=merge_gap_sec)


def count_filler_words(
    transcript: Transcript,
    *,
    filler_words: Sequence[str] | None = None,
) -> int:
    """Count filler tokens matched in the transcript (one per word in a phrase)."""
    phrases = filler_words if filler_words is not None else DEFAULT_FILLER_WORDS
    filler_tokens = _parse_filler_phrases(phrases)
    if not filler_tokens:
        return 0

    words = _iter_transcript_words(transcript)
    if not words:
        return 0

    count = 0
    index = 0
    single_fillers = {token for phrase in filler_tokens for token in phrase if len(phrase) == 1}
    while index < len(words):
        matched: tuple[str, ...] | None = None
        for tokens in filler_tokens:
            if _tokens_match_at(
                words,
                index,
                tokens,
                single_token_fillers=single_fillers,
            ):
                matched = tokens
                break
        if matched is None:
            index += 1
            continue
        count += len(matched)
        index += len(matched)
    return count


def _token_matches_filler(token: str, fillers: set[str]) -> bool:
    """Match exact filler tokens and short elongations (um -> umm, ummm)."""
    if token in fillers:
        return True
    for filler in fillers:
        if len(filler) < 2:
            continue
        if token.startswith(filler) and len(token) <= len(filler) + 5:
            return True
    return False


def _tokens_match_at(
    words: list[WordTimestamp],
    start_index: int,
    tokens: tuple[str, ...],
    *,
    single_token_fillers: set[str] | None = None,
) -> bool:
    if start_index + len(tokens) > len(words):
        return False
    if len(tokens) == 1 and single_token_fillers is not None:
        token = _normalize_token(words[start_index].word)
        return _token_matches_filler(token, single_token_fillers)
    for offset, token in enumerate(tokens):
        if _normalize_token(words[start_index + offset].word) != token:
            return False
    return True


def _padded_filler_cut(
    start: float,
    end: float,
    *,
    padding_sec: float,
    duration_sec: float,
    kind: str = "filler_text",
) -> CutWindow:
    padded_start = max(0.0, start - padding_sec)
    padded_end = min(duration_sec, end + padding_sec) if duration_sec > 0 else end + padding_sec
    return CutWindow(start=padded_start, end=padded_end, kind=kind)
