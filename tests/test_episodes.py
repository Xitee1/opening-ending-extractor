"""Tests for episode discovery and filename parsing."""

from __future__ import annotations

from pathlib import Path

import pytest

from opening_ending_extractor.episodes import discover_episodes
from tests.conftest import make_config


def _touch(root: Path, *relative: str) -> None:
    for rel in relative:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def test_discovers_episodes_with_absolute_numbers(tmp_path: Path) -> None:
    _touch(
        tmp_path,
        "S01/Show S01E01 - 0001.mkv",
        "S01/Show S01E02 - 0002.mkv",
        "S02/Show S02E01 - 0027.mkv",
    )
    episodes = discover_episodes(make_config(tmp_path))
    assert sorted(episodes) == [1, 2, 27]
    assert episodes[27].season == 2
    assert episodes[27].episode == 1
    assert episodes[27].se == "S02E01"
    assert episodes[2].path.name == "Show S01E02 - 0002.mkv"


def test_sequential_fallback_without_absolute_numbers(tmp_path: Path) -> None:
    _touch(
        tmp_path,
        "S01/Show S01E02.mkv",
        "S01/Show S01E01.mkv",
        "S02/Show S02E01.mkv",
    )
    episodes = discover_episodes(make_config(tmp_path))
    assert [episodes[i].se for i in sorted(episodes)] == ["S01E01", "S01E02", "S02E01"]
    assert sorted(episodes) == [1, 2, 3]


def test_sequential_fallback_when_absolute_numbers_are_incomplete(tmp_path: Path) -> None:
    # One file without an absolute tag -> sequential numbering for all of them.
    _touch(
        tmp_path,
        "S01/Show S01E01 - 0001.mkv",
        "S01/Show S01E02.mkv",
    )
    episodes = discover_episodes(make_config(tmp_path))
    assert sorted(episodes) == [1, 2]
    assert episodes[2].se == "S01E02"


def test_flat_layout_without_season_folders(tmp_path: Path) -> None:
    _touch(tmp_path, "Show S01E01 - 0001.mkv", "Show S01E02 - 0002.mkv")
    episodes = discover_episodes(make_config(tmp_path))
    assert sorted(episodes) == [1, 2]


def test_three_digit_episode_numbers(tmp_path: Path) -> None:
    _touch(tmp_path, "S01/Show S01E100 - 0100.mkv")
    episodes = discover_episodes(make_config(tmp_path))
    assert episodes[100].episode == 100


def test_non_matching_files_are_skipped(tmp_path: Path) -> None:
    _touch(tmp_path, "S01/Show S01E01 - 0001.mkv", "S01/extras.mkv")
    episodes = discover_episodes(make_config(tmp_path))
    assert sorted(episodes) == [1]


def test_empty_library_raises(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="No episodes found"):
        discover_episodes(make_config(tmp_path))


def test_custom_file_glob(tmp_path: Path) -> None:
    _touch(tmp_path, "S01/Show S01E01 - 0001.mp4")
    cfg = make_config(tmp_path)
    cfg.file_glob = "*.mp4"
    episodes = discover_episodes(cfg)
    assert sorted(episodes) == [1]
