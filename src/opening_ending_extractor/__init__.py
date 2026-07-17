"""Detect and extract openings (OP) and endings (ED) from a series library.

Detection is deterministic and works purely on audio fingerprints (Chromaprint):
an OP/ED is the same audio segment across a range of episodes, so comparing two
neighboring episodes yields a long contiguous match run at the head (OP) or tail
(ED). As long as consecutive episodes share that run they belong to the same
OP/ED group; where it disappears there is a group boundary. Nothing about a
specific series is hardcoded — the groups and their episode ranges emerge from
the fingerprints alone (same principle as Jellyfin Intro Skipper / Plex).

The audio-based cut times (~±0.3 s) are then refined to the exact frame via
black-frame/scene-cut detection, and the segments are cut frame-accurately and
near-losslessly with ``smartcut`` (only the cut points are re-encoded).
"""

from __future__ import annotations

__version__ = "0.1.0"

from opening_ending_extractor.config import Config
from opening_ending_extractor.detection import (
    discover_groups,
    find_segment,
    segments_from_json,
    segments_to_json,
)
from opening_ending_extractor.episodes import discover_episodes
from opening_ending_extractor.extraction import extract_segment, output_name
from opening_ending_extractor.fingerprint import Fingerprinter
from opening_ending_extractor.matching import best_run
from opening_ending_extractor.models import FP, Episode, Group, Run, Segment
from opening_ending_extractor.refine import refine_segment

__all__ = [
    "FP",
    "Config",
    "Episode",
    "Fingerprinter",
    "Group",
    "Run",
    "Segment",
    "__version__",
    "best_run",
    "discover_episodes",
    "discover_groups",
    "extract_segment",
    "find_segment",
    "output_name",
    "refine_segment",
    "segments_from_json",
    "segments_to_json",
]
