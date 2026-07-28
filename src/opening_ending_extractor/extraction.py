"""Frame-accurate extraction of detected segments with smartcut."""

from __future__ import annotations

import json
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


def audio_languages(path: Path) -> list[str]:
    """Language tag per audio stream, in stream order (``""`` when untagged)."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream_tags=language",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(proc.stdout).get("streams", [])
    return [s.get("tags", {}).get("language", "") for s in streams]


def filter_audio_language(path: Path, lang: str) -> None:
    """Drop audio tracks not tagged ``lang`` via a lossless in-place remux.

    Leaves the file untouched when every track matches, or — with a warning —
    when none does.
    """
    tags = audio_languages(path)
    keep = [i for i, tag in enumerate(tags) if tag.lower() == lang.lower()]
    if not keep:
        found = ", ".join(sorted({t or "untagged" for t in tags})) or "no audio"
        print(f"  ! {path.name}: no '{lang}' audio track ({found}) — keeping all", flush=True)
        return
    if len(keep) == len(tags):
        return
    tmp = path.with_name(path.stem + ".remux" + path.suffix)
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-map", "0", "-map", "-0:a"]
    for i in keep:
        cmd += ["-map", f"0:a:{i}"]
    cmd += ["-c", "copy", str(tmp)]
    subprocess.run(cmd, check=True)
    tmp.replace(path)


def extract_segment(seg: Segment, episodes: dict[int, Episode], cfg: Config) -> Path:
    """Cut a segment out of its source episode. Returns the output path."""
    src = episodes[seg.source_abs].path
    out = cfg.out_dir / output_name(seg, episodes)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["smartcut", str(src), str(out), "--keep", f"{seg.cut_start:.3f},{seg.cut_end:.3f}"],
        check=True,
    )
    if cfg.audio_lang:
        filter_audio_language(out, cfg.audio_lang)
    return out
