"""Automatic OP/ED group discovery and segment determination."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from opening_ending_extractor.config import Config
from opening_ending_extractor.extraction import output_name
from opening_ending_extractor.fingerprint import Fingerprinter
from opening_ending_extractor.matching import best_run
from opening_ending_extractor.models import Episode, Group, Kind, Segment


def _shares_theme(kind: Kind, ep_a: Episode, ep_b: Episode, fp: Fingerprinter, cfg: Config) -> bool:
    """Do two episodes share the same OP/ED (a long match run)?"""
    run = best_run(fp.compute(ep_a).side(kind), fp.compute(ep_b).side(kind), cfg)
    return run.length >= cfg.min_theme_items


def discover_groups(
    kind: Kind, episodes: dict[int, Episode], fp: Fingerprinter, cfg: Config
) -> list[Group]:
    """Determine the OP/ED groups purely from fingerprints — no prior knowledge.

    OP/ED groups and their episode ranges emerge automatically: as long as
    consecutive episodes share a long match run they belong to the same group;
    where the run disappears there is a group boundary.
    """
    abss = sorted(episodes)
    # 1) Do neighboring episodes share the theme?
    shares = [
        _shares_theme(kind, episodes[abss[i]], episodes[abss[i + 1]], fp, cfg)
        for i in range(len(abss) - 1)
    ]
    # 2) Raw groups = maximal runs of neighboring episodes with a shared theme.
    raw: list[list[int]] = []
    start = 0
    for i in range(len(abss)):
        if i == len(abss) - 1 or not shares[i]:
            raw.append(abss[start : i + 1])
            start = i + 1
    # 3) Discard unconfirmed single episodes (no neighbor shares the theme).
    confirmed = [g for g in raw if len(g) >= 2]
    if not confirmed:
        return []
    # 4) Content-based merging: two consecutive groups whose representatives
    #    share the same theme and that are separated only by a few theme-less
    #    episodes (e.g. a recap) belong together.
    merged: list[list[int]] = [confirmed[0]]
    for g in confirmed[1:]:
        prev = merged[-1]
        rep_prev = episodes[prev[len(prev) // 2]]
        rep_g = episodes[g[len(g) // 2]]
        gap = g[0] - prev[-1] - 1
        if gap <= cfg.merge_gap and _shares_theme(kind, rep_prev, rep_g, fp, cfg):
            merged[-1] = [a for a in abss if prev[0] <= a <= g[-1]]
        else:
            merged.append(g)
    return [Group(kind, idx, members) for idx, members in enumerate(merged, 1)]


def find_segment(
    group: Group, episodes: dict[int, Episode], fp: Fingerprinter, cfg: Config
) -> Segment | None:
    """Determine the OP/ED segment of a group via the median of several
    neighbor comparisons within the range (robust against outliers)."""
    members = group.members
    mid = members[len(members) // 2]
    for ref_abs in [mid] + [a for a in members if a != mid][:2]:
        ref = fp.compute(episodes[ref_abs])
        base = ref.base(group.kind)
        starts, ends = [], []
        neighbors = sorted((a for a in members if a != ref_abs), key=lambda a: abs(a - ref_abs))[:3]
        for nb in neighbors:
            run = best_run(ref.side(group.kind), fp.compute(episodes[nb]).side(group.kind), cfg)
            if run.length < cfg.min_theme_items:
                continue
            starts.append(base + run.start_a / cfg.items_per_sec)
            ends.append(base + run.end_a / cfg.items_per_sec)
        if starts:
            title = cfg.titles.get(f"{group.kind}{group.index}", "")
            return Segment(
                group.kind,
                group.index,
                title,
                group.abs_start,
                group.abs_end,
                ref_abs,
                float(np.median(starts)),
                float(np.median(ends)),
                note=f"consensus of {len(starts)} neighbor(s)",
            )
    return None


def segments_to_json(segs: list[Segment], episodes: dict[int, Episode]) -> str:
    """Serialize detected segments to the ``detection.json`` format."""
    data = [
        {
            "kind": s.kind,
            "index": s.index,
            "title": s.title,
            "abs_start": s.abs_start,
            "abs_end": s.abs_end,
            "range": f"{episodes[s.abs_start].se}-{episodes[s.abs_end].se}",
            "source_se": episodes[s.source_abs].se,
            "source_abs": s.source_abs,
            "start": round(s.cut_start, 3),
            "end": round(s.cut_end, 3),
            "duration": round(s.cut_end - s.cut_start, 3),
            "filename": output_name(s, episodes),
            "note": s.note,
        }
        for s in segs
    ]
    return json.dumps(data, indent=2, ensure_ascii=False)


def segments_from_json(path: Path) -> list[Segment]:
    """Load segments from a ``detection.json`` written by :func:`segments_to_json`."""
    return [
        Segment(
            d["kind"],
            d["index"],
            d.get("title", ""),
            d["abs_start"],
            d["abs_end"],
            d["source_abs"],
            d["start"],
            d["end"],
            d["start"],
            d["end"],
            d.get("note", ""),
        )
        for d in json.loads(path.read_text())
    ]
