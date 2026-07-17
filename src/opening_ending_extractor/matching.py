"""Match-run detection via Hamming distance on 32-bit fingerprint items."""

from __future__ import annotations

import numpy as np

from opening_ending_extractor.config import Config
from opening_ending_extractor.models import Run

_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bitwise Hamming distance of two equally long uint32 arrays (vectorized)."""
    x = np.bitwise_xor(a, b).view(np.uint8).reshape(-1, 4)
    return _POPCOUNT8[x].sum(axis=1)


def longest_gapped_run(ok: np.ndarray, gap: int) -> tuple[int, int, int]:
    """Longest run of ``True`` in ``ok`` tolerating up to ``gap`` consecutive
    ``False``. Returns (length, start, end_inclusive) in local indices."""
    best = (0, 0, -1)
    cur_start: int | None = None
    last_true = -1
    misses = 0
    for i, v in enumerate(ok):
        if v:
            if cur_start is None:
                cur_start = i
            last_true = i
            misses = 0
        elif cur_start is not None:
            misses += 1
            if misses > gap:
                length = last_true - cur_start + 1
                if length > best[0]:
                    best = (length, cur_start, last_true)
                cur_start = None
                misses = 0
    if cur_start is not None:
        length = last_true - cur_start + 1
        if length > best[0]:
            best = (length, cur_start, last_true)
    return best


def best_run(a: np.ndarray, b: np.ndarray, cfg: Config) -> Run:
    """Longest gap-tolerant match run across all offsets.

    Two stages for speed: first count the number of matching items per offset
    (vectorized) and pick the best offset, then determine the actual run only
    there.
    """
    max_off = cfg.max_offset_items
    best_off, best_cnt = 0, -1
    for off in range(-max_off, max_off + 1):
        lo = max(0, -off)
        hi = min(len(a), len(b) - off)
        if hi - lo < 2:
            continue
        d = hamming(a[lo:hi], b[lo + off : hi + off])
        cnt = int(np.count_nonzero(d <= cfg.bit_threshold))
        if cnt > best_cnt:
            best_cnt, best_off = cnt, off
    off = best_off
    lo = max(0, -off)
    hi = min(len(a), len(b) - off)
    if hi - lo < 2:
        return Run(0, 0, -1, 0)
    d = hamming(a[lo:hi], b[lo + off : hi + off])
    ok = d <= cfg.bit_threshold
    length, start, end = longest_gapped_run(ok, cfg.gap_items)
    return Run(length, lo + start, lo + end, off)
