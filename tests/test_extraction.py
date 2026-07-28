"""Tests for output naming, the smartcut invocation, and audio filtering."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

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


def test_extract_segment_filters_audio_when_configured(cfg: Config, monkeypatch) -> None:
    cfg.audio_lang = "jpn"
    monkeypatch.setattr(extraction.subprocess, "run", lambda cmd, check: None)
    filtered: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        extraction, "filter_audio_language", lambda path, lang: filtered.append((path, lang))
    )
    episodes = {1: episode(1), 2: episode(2), 13: episode(13)}

    out = extraction.extract_segment(_segment(), episodes, cfg)

    assert filtered == [(out, "jpn")]


class FakeRun:
    """subprocess.run stand-in: serves an ffprobe result, records ffmpeg calls."""

    def __init__(self, langs: list[str]):
        self.langs = langs
        self.ffmpeg_cmds: list[list[str]] = []

    def __call__(self, cmd, **kwargs):
        if cmd[0] == "ffprobe":
            streams = [{"tags": {"language": t}} if t else {} for t in self.langs]
            return SimpleNamespace(stdout=json.dumps({"streams": streams}))
        self.ffmpeg_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"remuxed")
        return SimpleNamespace(stdout="")


def test_filter_audio_language_remuxes_matching_tracks(tmp_path: Path, monkeypatch) -> None:
    fake = FakeRun(["eng", "jpn", "jpn"])
    monkeypatch.setattr(extraction.subprocess, "run", fake)
    out = tmp_path / "OP1_S01E01_-_S01E13.mkv"
    out.write_bytes(b"original")

    extraction.filter_audio_language(out, "JPN")

    (cmd,) = fake.ffmpeg_cmds
    assert cmd[:2] == ["ffmpeg", "-v"]
    assert cmd.count("-map") == 4  # 0, -0:a, 0:a:1, 0:a:2
    assert "0:a:1" in cmd
    assert "0:a:2" in cmd
    assert "0:a:0" not in cmd
    assert out.read_bytes() == b"remuxed"  # tmp file replaced the original
    assert list(tmp_path.iterdir()) == [out]


def test_filter_audio_language_no_match_keeps_all(tmp_path: Path, monkeypatch, capsys) -> None:
    fake = FakeRun(["eng", ""])
    monkeypatch.setattr(extraction.subprocess, "run", fake)
    out = tmp_path / "OP1.mkv"
    out.write_bytes(b"original")

    extraction.filter_audio_language(out, "jpn")

    assert fake.ffmpeg_cmds == []
    assert out.read_bytes() == b"original"
    assert "no 'jpn' audio track (eng, untagged)" in capsys.readouterr().out


def test_filter_audio_language_all_match_skips_remux(tmp_path: Path, monkeypatch) -> None:
    fake = FakeRun(["jpn"])
    monkeypatch.setattr(extraction.subprocess, "run", fake)
    out = tmp_path / "OP1.mkv"
    out.write_bytes(b"original")

    extraction.filter_audio_language(out, "jpn")

    assert fake.ffmpeg_cmds == []
    assert out.read_bytes() == b"original"
