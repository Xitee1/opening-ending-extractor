"""High-level commands tying the pipeline stages together."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from opening_ending_extractor.config import Config
from opening_ending_extractor.detection import (
    discover_groups,
    find_segment,
    segments_from_json,
    segments_to_json,
)
from opening_ending_extractor.episodes import discover_episodes
from opening_ending_extractor.extraction import extract_segment
from opening_ending_extractor.fingerprint import Fingerprinter
from opening_ending_extractor.models import Kind, Segment
from opening_ending_extractor.refine import refine_segment

DEFAULT_KINDS: tuple[Kind, ...] = ("OP", "ED")


def fingerprint_command(cfg: Config, workers: int = 2, only_abs: set[int] | None = None) -> None:
    """Fingerprint all (or the selected) episodes, using the cache."""
    # The default worker count is deliberately low: the work is I/O-bound and
    # high parallelism only pays off on SSD/NVMe storage.
    episodes = discover_episodes(cfg)
    fp = Fingerprinter(cfg)
    pool = [e for e in episodes.values() if only_abs is None or e.absolute in only_abs]
    todo = sorted((e for e in pool if not fp.is_fresh(e)), key=lambda e: e.absolute)
    print(
        f"{len(episodes)} episodes, {len(todo)} to fingerprint ({workers} workers) ...", flush=True
    )
    done = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for _ in ex.map(fp.compute, todo):
                done += 1
                if done % 10 == 0:
                    fp.save_manifest()
                    print(f"  {done}/{len(todo)}", flush=True)
    finally:
        fp.save_manifest()
    print("Fingerprinting done.", flush=True)


def detect_command(cfg: Config, kinds: tuple[Kind, ...] = DEFAULT_KINDS) -> list[Segment]:
    """Detect OP/ED groups and segments, refine them, write ``detection.json``."""
    episodes = discover_episodes(cfg)
    fp = Fingerprinter(cfg)
    segs: list[Segment] = []
    for kind in kinds:
        groups = discover_groups(kind, episodes, fp, cfg)
        print(f"{kind}: {len(groups)} group(s) detected", flush=True)
        for g in groups:
            seg = find_segment(g, episodes, fp, cfg)
            se_range = f"{episodes[g.abs_start].se}-{episodes[g.abs_end].se}"
            if seg is None:
                print(f"  ! {kind}{g.index} ({se_range}): no segment determined", flush=True)
                continue
            refine_segment(seg, episodes, cfg)
            segs.append(seg)
            print(
                f"  {kind}{g.index:>2}  {se_range} ({len(g.members):>2} episodes)"
                f"  src {episodes[seg.source_abs].se}"
                f"  {seg.cut_start:8.3f}-{seg.cut_end:8.3f}s"
                f" ({seg.cut_end - seg.cut_start:5.1f}s)",
                flush=True,
            )
    fp.save_manifest()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.detection_path.write_text(segments_to_json(segs, episodes))
    print(f"-> {cfg.detection_path}", flush=True)
    return segs


def extract_command(cfg: Config, segs: list[Segment] | None = None) -> list[Path]:
    """Extract segments; loads ``detection.json`` when none are passed in."""
    if segs is None:
        if not cfg.detection_path.exists():
            raise SystemExit(f"{cfg.detection_path} not found — run 'detect' first.")
        segs = segments_from_json(cfg.detection_path)
    episodes = discover_episodes(cfg)
    outputs = []
    for s in segs:
        out = extract_segment(s, episodes, cfg)
        outputs.append(out)
        print(f"  -> {out.name}", flush=True)
    return outputs


def run_command(
    cfg: Config,
    workers: int = 2,
    only_abs: set[int] | None = None,
    kinds: tuple[Kind, ...] = DEFAULT_KINDS,
) -> None:
    """Full pipeline: fingerprint, detect, extract."""
    fingerprint_command(cfg, workers=workers, only_abs=only_abs)
    segs = detect_command(cfg, kinds)
    extract_command(cfg, segs)
