"""Data model shared across the pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

#: Segment kind: opening or ending.
Kind = Literal["OP", "ED"]


@dataclass(frozen=True)
class Episode:
    """A single episode file of the library."""

    #: Absolute episode number across all seasons (e.g. "0010" -> 10).
    absolute: int
    season: int
    #: Episode number within the season.
    episode: int
    path: Path

    @property
    def se(self) -> str:
        return f"S{self.season:02d}E{self.episode:02d}"


@dataclass
class FP:
    """Fingerprints of one episode, split into head (OP) and tail (ED)."""

    #: Fingerprint items starting at second 0.
    head: np.ndarray
    #: Fingerprint items starting at ``tail_base``.
    tail: np.ndarray
    #: Total duration of the episode (seconds).
    duration: float
    #: Absolute start time of the tail window (seconds).
    tail_base: float

    def side(self, kind: Kind) -> np.ndarray:
        return self.head if kind == "OP" else self.tail

    def base(self, kind: Kind) -> float:
        return 0.0 if kind == "OP" else self.tail_base


@dataclass
class Run:
    """A contiguous match run between two episodes."""

    #: Run length in fingerprint items.
    length: int
    #: Start index in array a.
    start_a: int
    #: End index (inclusive) in array a.
    end_a: int
    #: Offset between the arrays (b index = a index + offset).
    offset: int


@dataclass
class Group:
    """A range of episodes sharing the same OP/ED theme."""

    kind: Kind
    #: 1-based, in order of first appearance.
    index: int
    #: Absolute episode numbers belonging to this range.
    members: list[int]

    @property
    def abs_start(self) -> int:
        return self.members[0]

    @property
    def abs_end(self) -> int:
        return self.members[-1]


@dataclass
class Segment:
    """A detected OP/ED segment, ready to be cut from its source episode."""

    kind: Kind
    index: int
    #: Optional display title ("" = generic naming).
    title: str
    abs_start: int
    abs_end: int
    #: Episode the segment is extracted from.
    source_abs: int
    #: Start time in seconds (audio-based, before refinement).
    start: float
    end: float
    refined_start: float | None = None
    refined_end: float | None = None
    note: str = ""

    @property
    def cut_start(self) -> float:
        return self.refined_start if self.refined_start is not None else self.start

    @property
    def cut_end(self) -> float:
        return self.refined_end if self.refined_end is not None else self.end
