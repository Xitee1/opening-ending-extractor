"""Configuration shared by all pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#: Chromaprint emits ~8.007 fingerprint items per second of audio.
ITEMS_PER_SECOND = 8.007

#: Name of the output directory created inside the series root.
OUTPUT_DIR_NAME = ".op_ed"
#: Name of the fingerprint cache directory inside the output directory.
CACHE_DIR_NAME = ".cache"
#: Name of the detection result file inside the output directory.
DETECTION_FILENAME = "detection.json"


@dataclass
class Config:
    """All tunables for discovery, fingerprinting, detection, and extraction."""

    #: Series root folder (contains season folders such as S01, S02, ...).
    root: Path
    #: Target folder for extracted OP/ED files and ``detection.json``.
    out_dir: Path
    #: Fingerprint cache folder.
    cache_dir: Path
    #: Glob for season folders inside ``root``.
    season_glob: str = "S[0-9][0-9]"
    #: Glob for episode files inside a season folder.
    file_glob: str = "*.mkv"
    #: Fingerprint items per second (Chromaprint property, do not change).
    items_per_sec: float = ITEMS_PER_SECOND
    #: Search window (seconds) at the head of an episode for the OP.
    head_seconds: float = 240.0
    #: Search window (seconds) at the tail of an episode for the ED.
    tail_seconds: float = 260.0
    #: Maximum offset between two episodes (seconds) — absorbs cold opens and
    #: length differences.
    max_offset_seconds: float = 120.0
    #: Match threshold: maximum Hamming distance per 32-bit item (out of 32).
    bit_threshold: int = 8
    #: Tolerated gap (items) inside a match run (~1.5 s).
    gap_items: int = 12
    #: Minimum run length (seconds) for a match to count as an OP/ED.
    min_theme_seconds: float = 45.0
    #: Frame refine: search window (seconds) around the audio boundary.
    refine_window: float = 2.5
    #: Maximum episode gap across which two groups with the same theme are
    #: merged (e.g. a recap episode without an OP splitting a range).
    merge_gap: int = 3
    #: Full scan: fingerprint the whole episode (intro/outro at any position).
    #: The array is then split in half: first half = OP search, second = ED.
    full_scan: bool = False
    #: Overlap (seconds) of the two halves in full-scan mode so a theme in the
    #: middle is not cut exactly at the split point.
    full_margin_seconds: float = 30.0
    #: Optional display titles keyed by "<KIND><index>" in detection order,
    #: e.g. {"OP1": "R-O-C-K-S", "ED1": "Wind"}. Empty -> generic names.
    titles: dict[str, str] = field(default_factory=dict)
    #: Keep only audio tracks with this language tag (ISO 639-2, e.g. "jpn")
    #: in the extracted files. ``None`` keeps all tracks.
    audio_lang: str | None = None

    @classmethod
    def for_root(cls, root: Path | str, out_dir: Path | str | None = None) -> Config:
        """Build a config for a series root with the default folder layout."""
        root_path = Path(root)
        out_path = Path(out_dir) if out_dir is not None else root_path / OUTPUT_DIR_NAME
        return cls(root=root_path, out_dir=out_path, cache_dir=out_path / CACHE_DIR_NAME)

    @property
    def max_offset_items(self) -> int:
        return int(self.max_offset_seconds * self.items_per_sec)

    @property
    def min_theme_items(self) -> int:
        return int(self.min_theme_seconds * self.items_per_sec)

    @property
    def detection_path(self) -> Path:
        return self.out_dir / DETECTION_FILENAME
