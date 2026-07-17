"""Episode discovery from the library's file layout."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from opening_ending_extractor.config import Config
from opening_ending_extractor.models import Episode

#: Matches "S01E02" with an optional absolute episode number ("S01E02 - 0002").
_EPISODE_RE = re.compile(r"S(\d{2,})E(\d{2,})(?:\s*-\s*(\d{3,4})\b)?", re.IGNORECASE)


def _candidate_files(cfg: Config) -> Iterator[Path]:
    """Episode files from season folders, or from the root if there are none."""
    season_dirs = [d for d in sorted(cfg.root.glob(cfg.season_glob)) if d.is_dir()]
    if season_dirs:
        for season_dir in season_dirs:
            yield from sorted(season_dir.glob(cfg.file_glob))
    else:
        yield from sorted(p for p in cfg.root.glob(cfg.file_glob) if p.is_file())


def discover_episodes(cfg: Config) -> dict[int, Episode]:
    """Read all episodes and map absolute number -> episode.

    Filenames must contain a season/episode tag ("S01E02"). An absolute episode
    number after it ("S01E02 - 0002") is used directly when every file has one;
    otherwise absolute numbers are assigned sequentially in (season, episode)
    order.
    """
    parsed: list[tuple[int, int, int | None, Path]] = []
    for f in _candidate_files(cfg):
        m = _EPISODE_RE.search(f.name)
        if not m:
            continue
        season, episode = int(m.group(1)), int(m.group(2))
        absolute = int(m.group(3)) if m.group(3) else None
        parsed.append((season, episode, absolute, f))
    if not parsed:
        raise SystemExit(
            f"No episodes found under {cfg.root} (glob {cfg.season_glob}/{cfg.file_glob})."
        )

    episodes: dict[int, Episode] = {}
    if all(absolute is not None for _, _, absolute, _ in parsed):
        for season, episode, absolute, f in parsed:
            assert absolute is not None
            episodes[absolute] = Episode(absolute, season, episode, f)
    else:
        ordered = sorted(parsed, key=lambda item: (item[0], item[1]))
        for absolute, (season, episode, _, f) in enumerate(ordered, 1):
            episodes[absolute] = Episode(absolute, season, episode, f)
    return episodes
