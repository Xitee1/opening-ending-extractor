"""Frame-accurate extraction of detected segments with smartcut."""

from __future__ import annotations

import subprocess
from pathlib import Path

from opening_ending_extractor.config import Config
from opening_ending_extractor.models import Episode, Segment


def output_name(seg: Segment, episodes: dict[int, Episode]) -> str:
    """Output filename, e.g. ``OP1_S01E01_-_S01E13.mkv``."""
    a, b = episodes[seg.abs_start], episodes[seg.abs_end]
    label = f"{seg.kind}{seg.index}"
    if seg.title:
        label += f" - {seg.title}"
    return f"{label}_{a.se}_-_{b.se}.mkv"


def extract_segment(seg: Segment, episodes: dict[int, Episode], cfg: Config) -> Path:
    """Cut a segment out of its source episode. Returns the output path."""
    src = episodes[seg.source_abs].path
    out = cfg.out_dir / output_name(seg, episodes)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["smartcut", str(src), str(out), "--keep", f"{seg.cut_start:.3f},{seg.cut_end:.3f}"],
        check=True,
    )
    return out
