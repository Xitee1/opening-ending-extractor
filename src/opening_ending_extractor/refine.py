"""Frame-accurate refinement of the audio-based cut boundaries."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Literal

from opening_ending_extractor.config import Config
from opening_ending_extractor.models import Episode, Segment

_BLACK_RE = re.compile(r"black_start:([\d.]+) black_end:([\d.]+)")
_PTS_RE = re.compile(r"pts_time:([\d.]+)")


def blackdetect(
    path: Path, t0: float, dur: float, pic_th: float = 0.97, d: float = 0.02
) -> list[tuple[float, float]]:
    """Black-frame intervals (absolute times) in the window [t0, t0+dur]."""
    out = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-ss",
            f"{t0:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(path),
            "-vf",
            f"blackdetect=d={d}:pic_th={pic_th}",
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    ).stderr
    return [(t0 + float(m.group(1)), t0 + float(m.group(2))) for m in _BLACK_RE.finditer(out)]


def scene_cuts(path: Path, t0: float, dur: float, threshold: float = 0.3) -> list[float]:
    """Hard scene cuts (absolute times) in the window."""
    out = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-ss",
            f"{t0:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(path),
            "-vf",
            f"select='gt(scene,{threshold})',showinfo",
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    ).stderr
    return [t0 + float(m.group(1)) for m in _PTS_RE.finditer(out)]


def refine_boundary(
    path: Path, t: float, edge: Literal["start", "end"], cfg: Config
) -> tuple[float, str]:
    """Snap a boundary ``t`` to the nearest black frame or scene cut.

    edge: 'start' (snap to end of black / cut) or 'end' (snap to start of
    black / cut). Falls back to the audio value if nothing suitable lies
    within the window.
    """
    if t <= 0.05:
        return 0.0, "file-start"
    w = cfg.refine_window
    blacks = blackdetect(path, max(0, t - w), 2 * w)
    if blacks:
        bs, be = min(blacks, key=lambda iv: min(abs(iv[0] - t), abs(iv[1] - t)))
        snap = be if edge == "start" else bs
        if abs(snap - t) <= w:
            return snap, f"blackframe({snap:.3f})"
    cuts = scene_cuts(path, max(0, t - w), 2 * w)
    if cuts:
        snap = min(cuts, key=lambda c: abs(c - t))
        if abs(snap - t) <= w:
            return snap, f"scene-cut({snap:.3f})"
    return t, "audio (no snap)"


def refine_segment(seg: Segment, episodes: dict[int, Episode], cfg: Config) -> None:
    """Refine both boundaries of a segment in place."""
    path = episodes[seg.source_abs].path
    new_start, note_start = refine_boundary(path, seg.start, "start", cfg)
    new_end, note_end = refine_boundary(path, seg.end, "end", cfg)
    seg.refined_start, seg.refined_end = new_start, new_end
    seg.note = (seg.note + f"; start:{note_start}; end:{note_end}").strip("; ")
