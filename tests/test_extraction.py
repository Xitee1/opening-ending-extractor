"""Tests for output naming and the smartcut invocation."""

from __future__ import annotations

from opening_ending_extractor import extraction
from opening_ending_extractor.config import Config
from opening_ending_extractor.models import Segment
from tests.conftest import episode


def _segment(title: str = "") -> Segment:
    return Segment(
        kind="OP",
        index=1,
        title=title,
        abs_start=1,
        abs_end=13,
        source_abs=2,
        start=12.0,
        end=101.5,
        refined_start=11.96,
        refined_end=101.48,
    )


def test_output_name_generic() -> None:
    episodes = {1: episode(1), 2: episode(2), 13: episode(13)}
    assert extraction.output_name(_segment(), episodes) == "OP1_S01E01_-_S01E13.mkv"


def test_output_name_with_title() -> None:
    episodes = {1: episode(1), 2: episode(2), 13: episode(13)}
    assert (
        extraction.output_name(_segment("R-O-C-K-S"), episodes)
        == "OP1 - R-O-C-K-S_S01E01_-_S01E13.mkv"
    )


def test_extract_segment_invokes_smartcut(cfg: Config, monkeypatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(extraction.subprocess, "run", lambda cmd, check: calls.append(cmd))
    episodes = {1: episode(1), 2: episode(2), 13: episode(13)}
    seg = _segment()

    out = extraction.extract_segment(seg, episodes, cfg)

    assert out == cfg.out_dir / "OP1_S01E01_-_S01E13.mkv"
    assert cfg.out_dir.is_dir()
    (cmd,) = calls
    assert cmd == [
        "smartcut",
        str(episodes[2].path),
        str(out),
        "--keep",
        "11.960,101.480",
    ]
