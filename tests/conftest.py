"""Shared test helpers: small configs and synthetic fingerprints.

The synthetic fingerprints let the detection logic run without any media
files or external binaries: a "theme" is a deterministic pseudo-random uint32
sequence embedded into per-episode noise. Independent random items differ by
~16 bits on average, so only a shared theme produces long match runs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from opening_ending_extractor.config import Config
from opening_ending_extractor.models import FP, Episode

#: Fingerprint items per head/tail array in tests (~30 s of audio).
TOTAL_ITEMS = 240


def make_config(tmp_path: Path) -> Config:
    """A config with small windows so tests stay fast."""
    cfg = Config.for_root(tmp_path)
    cfg.max_offset_seconds = 3.0
    cfg.min_theme_seconds = 5.0
    cfg.gap_items = 4
    return cfg


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return make_config(tmp_path)


def rand_u32(length: int, seed: int) -> np.ndarray:
    """Deterministic pseudo-random uint32 array."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2**32, size=length, dtype=np.uint32)


def theme(length_items: int, seed: int = 1) -> np.ndarray:
    """A shared theme sequence (identical across episodes that use it)."""
    return rand_u32(length_items, 10_000 + seed)


def noise(length_items: int, seed: int) -> np.ndarray:
    """Episode-specific filler that matches nothing else."""
    return rand_u32(length_items, 20_000 + seed)


def episode(absolute: int, season: int = 1, number: int | None = None) -> Episode:
    number = number if number is not None else absolute
    return Episode(absolute, season, number, Path(f"/library/S{season:02d}E{number:02d}.mkv"))


class FakeFingerprinter:
    """Duck-typed stand-in for Fingerprinter, serving prebuilt arrays."""

    def __init__(self, fps: dict[int, FP]):
        self._fps = fps

    def compute(self, ep: Episode) -> FP:
        return self._fps[ep.absolute]


def head_fp(
    ep_abs: int,
    theme_arr: np.ndarray | None,
    lead_items: int = 0,
    duration: float = 1400.0,
) -> FP:
    """An FP whose head contains ``theme_arr`` after ``lead_items`` of noise.

    ``theme_arr=None`` builds a theme-less episode (e.g. a recap).
    """
    if theme_arr is None:
        head = noise(TOTAL_ITEMS, seed=ep_abs * 10 + 1)
    else:
        pad = max(TOTAL_ITEMS - lead_items - len(theme_arr), 0)
        head = np.concatenate(
            [
                noise(lead_items, seed=ep_abs * 10 + 1),
                theme_arr,
                noise(pad, seed=ep_abs * 10 + 2),
            ]
        )
    tail = noise(TOTAL_ITEMS, seed=ep_abs * 10 + 3)
    return FP(head, tail, duration, duration - 260.0)


def tail_fp(
    ep_abs: int,
    theme_arr: np.ndarray,
    lead_items: int = 0,
    duration: float = 1400.0,
) -> FP:
    """An FP whose tail contains ``theme_arr`` after ``lead_items`` of noise."""
    head = noise(TOTAL_ITEMS, seed=ep_abs * 10 + 1)
    pad = max(TOTAL_ITEMS - lead_items - len(theme_arr), 0)
    tail = np.concatenate(
        [
            noise(lead_items, seed=ep_abs * 10 + 2),
            theme_arr,
            noise(pad, seed=ep_abs * 10 + 3),
        ]
    )
    return FP(head, tail, duration, duration - 260.0)
