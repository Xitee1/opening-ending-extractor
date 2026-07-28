"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from opening_ending_extractor import __version__
from opening_ending_extractor.config import Config
from opening_ending_extractor.models import Kind
from opening_ending_extractor.pipeline import (
    DEFAULT_KINDS,
    detect_command,
    extract_command,
    fingerprint_command,
    run_command,
)

#: External programs each command needs on PATH.
REQUIRED_BINARIES = {
    "fingerprint": ["ffprobe", "ffmpeg", "fpcalc"],
    "detect": ["ffprobe", "ffmpeg", "fpcalc"],
    "extract": ["smartcut"],
    "run": ["ffprobe", "ffmpeg", "fpcalc", "smartcut"],
}


def check_dependencies(command: str, audio_lang: str | None = None) -> None:
    """Fail early with a clear message instead of a traceback mid-run."""
    needed = list(REQUIRED_BINARIES.get(command, []))
    if audio_lang:
        needed += ["ffprobe", "ffmpeg"]
    missing = [b for b in dict.fromkeys(needed) if shutil.which(b) is None]
    if missing:
        raise SystemExit(
            "Missing required programs: " + ", ".join(missing) + "\n"
            "Install them:\n"
            "  smartcut       -> pip install smartcut (installed with this package)\n"
            "  fpcalc         -> package 'libchromaprint-tools' (Debian/Ubuntu)"
            " or 'chromaprint'\n"
            "  ffmpeg/ffprobe -> package 'ffmpeg'"
        )


def parse_abs_spec(spec: str) -> set[int]:
    """Parse an absolute-episode spec like ``12,14-16`` into a set of numbers."""
    result: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            result.update(range(int(lo), int(hi) + 1))
        else:
            result.add(int(part))
    return result


def load_titles(path: Path) -> dict[str, str]:
    """Load an optional titles map, e.g. ``{"OP1": "R-O-C-K-S", "ED1": "Wind"}``."""
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read titles file {path}: {exc}") from exc
    if not isinstance(data, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in data.items()
    ):
        raise SystemExit(f"Titles file {path} must map strings to strings.")
    return data


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "root",
        nargs="?",
        default=".",
        help="Series root folder containing the season folders (default: cwd).",
    )
    common.add_argument(
        "--out",
        default=None,
        help="Output folder for OP/ED files and detection.json (default: <root>/.op_ed).",
    )
    common.add_argument(
        "--season-glob",
        default=None,
        help="Glob for season folders inside the root (default: 'S[0-9][0-9]')."
        " If nothing matches, files are searched in the root itself.",
    )
    common.add_argument(
        "--file-glob", default=None, help="Glob for episode files (default: '*.mkv')."
    )
    common.add_argument(
        "--full",
        action="store_true",
        help="Full scan: fingerprint whole episodes (intro/outro at any position). More I/O.",
    )
    common.add_argument(
        "--head-seconds",
        type=float,
        default=None,
        help="Override the head window (s) for the OP search (default: 240).",
    )
    common.add_argument(
        "--tail-seconds",
        type=float,
        default=None,
        help="Override the tail window (s) for the ED search (default: 260).",
    )

    fingerprint_opts = argparse.ArgumentParser(add_help=False)
    fingerprint_opts.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel fpcalc processes. HDD/NAS: 1-2 (more causes seek thrashing)."
        " SSD/NVMe: 8+. (default: 2)",
    )
    fingerprint_opts.add_argument(
        "--abs",
        default=None,
        metavar="SPEC",
        help="Only fingerprint these absolute episode numbers, e.g. '12,13,14' or '12-20'.",
    )

    detect_opts = argparse.ArgumentParser(add_help=False)
    detect_opts.add_argument(
        "--only", default=None, choices=["OP", "ED"], help="Detect only openings or only endings."
    )
    detect_opts.add_argument(
        "--titles",
        default=None,
        metavar="JSON",
        help='JSON file mapping segment keys to display titles, e.g. {"OP1": "R-O-C-K-S"}.',
    )

    extract_opts = argparse.ArgumentParser(add_help=False)
    extract_opts.add_argument(
        "--audio-lang",
        default=None,
        metavar="LANG",
        help="Keep only audio tracks with this language tag (ISO 639-2, e.g. 'jpn', 'ger')"
        " in the extracted files, dropped losslessly via ffmpeg remux."
        " If no track matches, all tracks are kept.",
    )

    parser = argparse.ArgumentParser(
        prog="opening-ending-extractor",
        description="Detect openings/endings via audio fingerprinting and extract them"
        " frame-accurately.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "fingerprint",
        parents=[common, fingerprint_opts],
        help="Compute Chromaprint fingerprints of all episodes (cached).",
    )
    sub.add_parser(
        "detect",
        parents=[common, detect_opts],
        help="Detect OP/ED groups and episode ranges -> detection.json.",
    )
    sub.add_parser(
        "extract",
        parents=[common, extract_opts],
        help="Cut the segments from detection.json frame-accurately.",
    )
    sub.add_parser(
        "run",
        parents=[common, fingerprint_opts, detect_opts, extract_opts],
        help="All three steps in sequence.",
    )
    return parser


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config.for_root(Path(args.root).resolve(), args.out)
    cfg.full_scan = args.full
    if args.season_glob is not None:
        cfg.season_glob = args.season_glob
    if args.file_glob is not None:
        cfg.file_glob = args.file_glob
    if args.head_seconds is not None:
        cfg.head_seconds = args.head_seconds
    if args.tail_seconds is not None:
        cfg.tail_seconds = args.tail_seconds
    if getattr(args, "titles", None):
        cfg.titles = load_titles(Path(args.titles))
    if getattr(args, "audio_lang", None):
        cfg.audio_lang = args.audio_lang
    return cfg


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    check_dependencies(args.command, getattr(args, "audio_lang", None))
    cfg = build_config(args)

    kinds: tuple[Kind, ...] = DEFAULT_KINDS
    if getattr(args, "only", None):
        kinds = (args.only,)
    only_abs = parse_abs_spec(args.abs) if getattr(args, "abs", None) else None

    if args.command == "fingerprint":
        fingerprint_command(cfg, workers=args.workers, only_abs=only_abs)
    elif args.command == "detect":
        detect_command(cfg, kinds)
    elif args.command == "extract":
        extract_command(cfg)
    elif args.command == "run":
        run_command(cfg, workers=args.workers, only_abs=only_abs, kinds=kinds)
