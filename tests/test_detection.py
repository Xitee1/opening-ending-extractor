"""Tests for group discovery and segment determination on synthetic data."""

from __future__ import annotations

import json

from opening_ending_extractor.config import Config
from opening_ending_extractor.detection import (
    discover_groups,
    find_segment,
    segments_from_json,
    segments_to_json,
)
from opening_ending_extractor.models import Episode, Group, Segment
from tests.conftest import FakeFingerprinter, episode, head_fp, tail_fp, theme


def test_discover_groups_splits_at_theme_change(cfg: Config) -> None:
    theme_a, theme_b = theme(80, seed=1), theme(80, seed=2)
    episodes = {i: episode(i) for i in range(1, 9)}
    fps = {i: head_fp(i, theme_a, lead_items=10 + i) for i in range(1, 5)}
    fps |= {i: head_fp(i, theme_b, lead_items=10 + i) for i in range(5, 9)}
    groups = discover_groups("OP", episodes, FakeFingerprinter(fps), cfg)
    assert [(g.index, g.members) for g in groups] == [
        (1, [1, 2, 3, 4]),
        (2, [5, 6, 7, 8]),
    ]


def test_discover_groups_drops_unconfirmed_single_episode(cfg: Config) -> None:
    theme_a = theme(80, seed=1)
    episodes = {i: episode(i) for i in range(1, 4)}
    fps = {
        1: head_fp(1, theme_a, lead_items=10),
        2: head_fp(2, theme_a, lead_items=12),
        3: head_fp(3, theme(80, seed=3), lead_items=10),  # unique theme, no neighbor
    }
    groups = discover_groups("OP", episodes, FakeFingerprinter(fps), cfg)
    assert [g.members for g in groups] == [[1, 2]]


def test_discover_groups_merges_across_themeless_gap(cfg: Config) -> None:
    theme_a = theme(80, seed=1)
    episodes = {i: episode(i) for i in range(1, 8)}
    fps = {i: head_fp(i, theme_a, lead_items=10 + i) for i in (1, 2, 3, 5, 6, 7)}
    fps[4] = head_fp(4, None)  # recap episode without an OP
    groups = discover_groups("OP", episodes, FakeFingerprinter(fps), cfg)
    assert [g.members for g in groups] == [[1, 2, 3, 4, 5, 6, 7]]


def test_discover_groups_returns_empty_when_nothing_is_shared(cfg: Config) -> None:
    episodes = {i: episode(i) for i in range(1, 4)}
    fps = {i: head_fp(i, None) for i in range(1, 4)}
    assert discover_groups("OP", episodes, FakeFingerprinter(fps), cfg) == []


def test_find_segment_op_uses_neighbor_consensus(cfg: Config) -> None:
    cfg.titles = {"OP1": "Song Title"}
    theme_a = theme(80, seed=1)
    lead = 20
    episodes = {i: episode(i) for i in range(1, 5)}
    fps = {i: head_fp(i, theme_a, lead_items=lead) for i in range(1, 5)}
    group = Group("OP", 1, [1, 2, 3, 4])
    seg = find_segment(group, episodes, FakeFingerprinter(fps), cfg)
    assert seg is not None
    assert seg.source_abs == 3  # median member of the group
    assert seg.title == "Song Title"
    assert abs(seg.start - lead / cfg.items_per_sec) < 1.0
    assert abs(seg.end - (lead + 79) / cfg.items_per_sec) < 1.5
    assert "consensus" in seg.note


def test_find_segment_ed_is_offset_by_tail_base(cfg: Config) -> None:
    theme_a = theme(80, seed=1)
    lead, duration = 30, 1400.0
    episodes = {i: episode(i) for i in range(1, 4)}
    fps = {i: tail_fp(i, theme_a, lead_items=lead, duration=duration) for i in range(1, 4)}
    group = Group("ED", 1, [1, 2, 3])
    seg = find_segment(group, episodes, FakeFingerprinter(fps), cfg)
    assert seg is not None
    tail_base = duration - 260.0
    assert abs(seg.start - (tail_base + lead / cfg.items_per_sec)) < 1.0
    assert seg.title == ""


def test_find_segment_returns_none_without_matches(cfg: Config) -> None:
    episodes = {i: episode(i) for i in range(1, 4)}
    fps = {i: head_fp(i, None) for i in range(1, 4)}
    group = Group("OP", 1, [1, 2, 3])
    assert find_segment(group, episodes, FakeFingerprinter(fps), cfg) is None


def test_segments_json_round_trip(tmp_path) -> None:
    episodes: dict[int, Episode] = {i: episode(i) for i in range(1, 5)}
    seg = Segment(
        kind="OP",
        index=1,
        title="Wind",
        abs_start=1,
        abs_end=4,
        source_abs=2,
        start=12.0,
        end=101.5,
        refined_start=11.96,
        refined_end=101.48,
        note="consensus of 3 neighbor(s)",
    )
    path = tmp_path / "detection.json"
    path.write_text(segments_to_json([seg], episodes))

    data = json.loads(path.read_text())
    assert data[0]["range"] == "S01E01-S01E04"
    assert data[0]["source_se"] == "S01E02"
    assert data[0]["duration"] == round(101.48 - 11.96, 3)

    (loaded,) = segments_from_json(path)
    assert (loaded.kind, loaded.index, loaded.title) == ("OP", 1, "Wind")
    assert (loaded.abs_start, loaded.abs_end, loaded.source_abs) == (1, 4, 2)
    # The refined times are persisted as start/end and must survive as cut times.
    assert loaded.cut_start == 11.96
    assert loaded.cut_end == 101.48
