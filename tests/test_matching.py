"""Tests for Hamming matching and run detection on synthetic fingerprints."""

from __future__ import annotations

import numpy as np

from opening_ending_extractor.matching import best_run, hamming, longest_gapped_run
from tests.conftest import make_config, noise, theme


def test_hamming_known_values() -> None:
    a = np.array([0x00000000, 0xFFFFFFFF, 0b1010], dtype=np.uint32)
    b = np.array([0x00000000, 0x00000000, 0b0000], dtype=np.uint32)
    assert hamming(a, b).tolist() == [0, 32, 2]


def test_longest_gapped_run_without_gaps() -> None:
    ok = np.array([False, True, True, True, False, True])
    assert longest_gapped_run(ok, gap=0) == (3, 1, 3)


def test_longest_gapped_run_bridges_small_gaps() -> None:
    ok = np.array([True, True, False, False, True, True, True])
    # gap=2 bridges the two-item hole: one run from 0 to 6.
    assert longest_gapped_run(ok, gap=2) == (7, 0, 6)
    # gap=1 does not: the longer right-hand run wins.
    assert longest_gapped_run(ok, gap=1) == (3, 4, 6)


def test_longest_gapped_run_all_false() -> None:
    assert longest_gapped_run(np.zeros(5, dtype=bool), gap=2) == (0, 0, -1)


def test_best_run_finds_shared_theme_with_offset(tmp_path) -> None:
    cfg = make_config(tmp_path)
    shared = theme(80)
    a = np.concatenate([noise(20, seed=11), shared, noise(140, seed=12)])
    b = np.concatenate([noise(30, seed=21), shared, noise(130, seed=22)])
    run = best_run(a, b, cfg)
    assert run.offset == 10
    slack = cfg.gap_items + 2
    assert abs(run.start_a - 20) <= slack
    assert 80 <= run.length <= 80 + 2 * slack


def test_best_run_identical_arrays_match_fully(tmp_path) -> None:
    cfg = make_config(tmp_path)
    arr = theme(120)
    run = best_run(arr, arr.copy(), cfg)
    assert run.offset == 0
    assert run.length == 120
    assert (run.start_a, run.end_a) == (0, 119)


def test_best_run_unrelated_arrays_have_no_long_run(tmp_path) -> None:
    cfg = make_config(tmp_path)
    run = best_run(noise(240, seed=1), noise(240, seed=2), cfg)
    assert run.length < cfg.min_theme_items
