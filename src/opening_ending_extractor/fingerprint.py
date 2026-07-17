"""Chromaprint fingerprinting of episode heads/tails, with an on-disk cache."""

from __future__ import annotations

import json
import re
import subprocess
import threading
from pathlib import Path

import numpy as np

from opening_ending_extractor.config import Config
from opening_ending_extractor.models import FP, Episode

_FP_RE = re.compile(r"FINGERPRINT=([\-\d,]+)")


def _fpcalc_parse(stdout: str) -> np.ndarray:
    m = _FP_RE.search(stdout)
    if not m:
        raise RuntimeError("fpcalc returned no fingerprint:\n" + stdout[:200])
    return np.array([int(x) & 0xFFFFFFFF for x in m.group(1).split(",")], dtype=np.uint32)


def probe_duration(path: Path) -> float:
    """Total duration of a media file in seconds (via ffprobe)."""
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return float(out)


class Fingerprinter:
    """Computes raw Chromaprint fingerprints (head + tail) and caches them.

    Deliberately does not fingerprint the whole file: the OP sits in the head
    (first ``head_seconds``), the ED in the tail (last ``tail_seconds``). That
    saves a lot of I/O. Cache layout::

        <cache_dir>/<abs>_head.npy   uint32 array (head)
        <cache_dir>/<abs>_tail.npy   uint32 array (tail)
        <cache_dir>/<abs>_full.npy   uint32 array (full scan mode)
        <cache_dir>/manifest.json    {abs: [size, mtime, duration, tail_base]}
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = cfg.cache_dir / "manifest.json"
        self._manifest: dict[str, list] = {}
        # In-memory cache, avoids repeated npy loads within one process.
        self._mem: dict[int, FP] = {}
        self._lock = threading.Lock()
        if self._manifest_path.exists():
            self._manifest = json.loads(self._manifest_path.read_text())

    def _head_path(self, ep: Episode) -> Path:
        return self.cfg.cache_dir / f"{ep.absolute:04d}_head.npy"

    def _tail_path(self, ep: Episode) -> Path:
        return self.cfg.cache_dir / f"{ep.absolute:04d}_tail.npy"

    def _full_path(self, ep: Episode) -> Path:
        return self.cfg.cache_dir / f"{ep.absolute:04d}_full.npy"

    def is_fresh(self, ep: Episode) -> bool:
        """True if the cache holds an up-to-date fingerprint for the episode."""
        key = str(ep.absolute)
        if key not in self._manifest:
            return False
        if self.cfg.full_scan:
            if not self._full_path(ep).exists():
                return False
        elif not (self._head_path(ep).exists() and self._tail_path(ep).exists()):
            return False
        st = ep.path.stat()
        size, mtime = self._manifest[key][0], self._manifest[key][1]
        return size == st.st_size and abs(mtime - st.st_mtime) < 1.0

    def _split_full(self, arr: np.ndarray, duration: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Split a whole-file fingerprint into two overlapping halves:
        head (for the OP search) and tail (for the ED search)."""
        n = len(arr)
        margin = int(self.cfg.full_margin_seconds * self.cfg.items_per_sec)
        mid = n // 2
        head = arr[: mid + margin]
        lo = max(0, mid - margin)
        tail = arr[lo:]
        return head, tail, lo / self.cfg.items_per_sec

    def _compute_head(self, ep: Episode) -> np.ndarray:
        out = subprocess.run(
            ["fpcalc", "-raw", "-length", str(int(self.cfg.head_seconds)), str(ep.path)],
            capture_output=True,
            text=True,
        )
        return _fpcalc_parse(out.stdout)

    def _compute_tail(self, ep: Episode, duration: float) -> tuple[np.ndarray, float]:
        tail_base = max(0.0, duration - self.cfg.tail_seconds)
        ff = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{tail_base:.3f}",
                "-i",
                str(ep.path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "11025",
                "-f",
                "wav",
                "-",
            ],
            stdout=subprocess.PIPE,
        )
        fc = subprocess.run(
            ["fpcalc", "-raw", "-length", str(int(self.cfg.tail_seconds) + 40), "-"],
            stdin=ff.stdout,
            capture_output=True,
            text=True,
        )
        ff.stdout.close()
        ff.wait()
        return _fpcalc_parse(fc.stdout), tail_base

    def _compute_full(self, ep: Episode) -> np.ndarray:
        out = subprocess.run(
            ["fpcalc", "-raw", "-length", "100000", str(ep.path)],
            capture_output=True,
            text=True,
        )
        return _fpcalc_parse(out.stdout)

    def compute(self, ep: Episode) -> FP:
        """Fingerprint (head + tail) of an episode — from memory/cache or fresh.

        In full-scan mode (``cfg.full_scan``) the whole episode is
        fingerprinted and split into two overlapping halves (head/tail).
        """
        if ep.absolute in self._mem:
            return self._mem[ep.absolute]
        if self.is_fresh(ep):
            _, _, duration, tail_base = self._manifest[str(ep.absolute)]
            if self.cfg.full_scan:
                head, tail, tail_base = self._split_full(np.load(self._full_path(ep)), duration)
            else:
                head, tail = np.load(self._head_path(ep)), np.load(self._tail_path(ep))
            fp = FP(head, tail, duration, tail_base)
            self._mem[ep.absolute] = fp
            return fp
        duration = probe_duration(ep.path)
        if self.cfg.full_scan:
            arr = self._compute_full(ep)
            head, tail, tail_base = self._split_full(arr, duration)
            np.save(self._full_path(ep), arr)
        else:
            head = self._compute_head(ep)
            tail, tail_base = self._compute_tail(ep, duration)
            np.save(self._head_path(ep), head)
            np.save(self._tail_path(ep), tail)
        st = ep.path.stat()
        with self._lock:
            self._manifest[str(ep.absolute)] = [st.st_size, st.st_mtime, duration, tail_base]
        fp = FP(head, tail, duration, tail_base)
        self._mem[ep.absolute] = fp
        return fp

    def save_manifest(self) -> None:
        with self._lock:
            self._manifest_path.write_text(json.dumps(self._manifest))
