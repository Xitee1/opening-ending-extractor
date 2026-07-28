"""Tests for the command-line interface."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opening_ending_extractor import cli


def test_parse_abs_spec_numbers_and_ranges() -> None:
    assert cli.parse_abs_spec("12,14-16") == {12, 14, 15, 16}
    assert cli.parse_abs_spec("7") == {7}
    assert cli.parse_abs_spec("1-3, 5,") == {1, 2, 3, 5}


def test_check_dependencies_reports_missing_binaries(monkeypatch) -> None:
    monkeypatch.setattr(cli.shutil, "which", lambda b: None if b == "fpcalc" else f"/usr/bin/{b}")
    with pytest.raises(SystemExit, match="fpcalc"):
        cli.check_dependencies("detect")
    cli.check_dependencies("extract")  # smartcut present -> no exit


def test_check_dependencies_audio_lang_needs_ffmpeg(monkeypatch) -> None:
    monkeypatch.setattr(cli.shutil, "which", lambda b: None if b == "ffmpeg" else f"/usr/bin/{b}")
    cli.check_dependencies("extract")  # without --audio-lang ffmpeg is not needed
    with pytest.raises(SystemExit, match="ffmpeg"):
        cli.check_dependencies("extract", "jpn")


def test_build_config_defaults(tmp_path: Path) -> None:
    args = cli.build_parser().parse_args(["run", str(tmp_path)])
    cfg = cli.build_config(args)
    assert cfg.root == tmp_path.resolve()
    assert cfg.out_dir == tmp_path.resolve() / ".op_ed"
    assert cfg.cache_dir == cfg.out_dir / ".cache"
    assert cfg.full_scan is False
    assert cfg.titles == {}


def test_build_config_overrides(tmp_path: Path) -> None:
    titles_file = tmp_path / "titles.json"
    titles_file.write_text(json.dumps({"OP1": "R-O-C-K-S"}))
    args = cli.build_parser().parse_args(
        [
            "detect",
            str(tmp_path),
            "--out",
            str(tmp_path / "custom"),
            "--full",
            "--head-seconds",
            "300",
            "--tail-seconds",
            "280",
            "--file-glob",
            "*.mp4",
            "--titles",
            str(titles_file),
        ]
    )
    cfg = cli.build_config(args)
    assert cfg.out_dir == tmp_path / "custom"
    assert cfg.full_scan is True
    assert cfg.head_seconds == 300
    assert cfg.tail_seconds == 280
    assert cfg.file_glob == "*.mp4"
    assert cfg.titles == {"OP1": "R-O-C-K-S"}


def test_build_config_audio_lang(tmp_path: Path) -> None:
    args = cli.build_parser().parse_args(["extract", str(tmp_path), "--audio-lang", "jpn"])
    assert cli.build_config(args).audio_lang == "jpn"
    args = cli.build_parser().parse_args(["run", str(tmp_path)])
    assert cli.build_config(args).audio_lang is None


def test_load_titles_rejects_invalid_content(tmp_path: Path) -> None:
    bad = tmp_path / "titles.json"
    bad.write_text('["not", "a", "mapping"]')
    with pytest.raises(SystemExit, match="must map strings to strings"):
        cli.load_titles(bad)
    with pytest.raises(SystemExit, match="Cannot read titles file"):
        cli.load_titles(tmp_path / "missing.json")


def test_main_dispatches_detect(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(cli.shutil, "which", lambda b: f"/usr/bin/{b}")
    seen: dict[str, object] = {}

    def fake_detect(cfg, kinds):
        seen["root"] = cfg.root
        seen["kinds"] = kinds
        return []

    monkeypatch.setattr(cli, "detect_command", fake_detect)
    cli.main(["detect", str(tmp_path), "--only", "OP"])
    assert seen == {"root": tmp_path.resolve(), "kinds": ("OP",)}


def test_main_dispatches_fingerprint_with_abs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(cli.shutil, "which", lambda b: f"/usr/bin/{b}")
    seen: dict[str, object] = {}

    def fake_fingerprint(cfg, workers, only_abs):
        seen["workers"] = workers
        seen["only_abs"] = only_abs

    monkeypatch.setattr(cli, "fingerprint_command", fake_fingerprint)
    cli.main(["fingerprint", str(tmp_path), "--workers", "4", "--abs", "12-14"])
    assert seen == {"workers": 4, "only_abs": {12, 13, 14}}
