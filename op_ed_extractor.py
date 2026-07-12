#!/usr/bin/env python3
"""
op_ed_extractor.py
==================

Erkennt und extrahiert Openings (OP) und Endings (ED) einer beliebigen Anime-/
Serien-Mediathek *deterministisch* per Audio-Fingerprinting (Chromaprint) und
schneidet sie *frame-genau* mit ``smartcut`` heraus (verlustarm – es wird nur an
den Schnittpunkten neu kodiert).

Serienunabhängig
----------------
Es ist **nichts** über die konkrete Serie hardcodiert. Die OP/ED-Gruppen und ihre
Folgenbereiche werden automatisch aus den Fingerprints ermittelt:

OP/ED sind über einen Folgenbereich hinweg dasselbe Audio-Segment. Vergleicht man
zwei benachbarte Folgen, entsteht am Anfang (OP) bzw. am Ende (ED) ein langer
zusammenhängender Übereinstimmungs-Lauf. Solange aufeinanderfolgende Folgen diesen
Lauf teilen, gehören sie zur selben OP/ED-Gruppe; wo er verschwindet, liegt eine
Gruppengrenze. Daraus ergeben sich die Folgenbereiche von ganz allein. Die
Schnittzeiten (~±0,3 s) werden danach per ``blackdetect``/Szenenschnitt auf den
exakten Frame nachgeschärft. Gleiches Prinzip wie Jellyfin *Intro Skipper* / Plex.

Benennung
---------
Generisch: ``OP1``, ``OP2`` … bzw. ``ED1``, ``ED2`` … in Reihenfolge des ersten
Auftretens. Songtitel sind aus Audio nicht ableitbar – optional über die Tabelle
``TITLES`` ergänzbar, sonst einfach hinterher umbenennen.

Pipeline (CLI)
--------------
* ``fingerprint`` – Chromaprint-Fingerprints (Kopf+Ende) aller Folgen + Cache.
* ``detect``      – OP/ED-Gruppen + Folgenbereiche erkennen -> detection.json.
* ``extract``     – erkannte Segmente frame-genau mit smartcut schneiden.
* ``run``         – alle drei nacheinander.

Abhängigkeiten: python3, numpy, ffmpeg/ffprobe, fpcalc (Chromaprint), smartcut.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Optionale Klartext-Titel. Schlüssel = "<KIND><Nr>" in Erkennungsreihenfolge.
# Leer lassen -> generische Namen (OP1, ED1, ...). Beispiel (Naruto):
#   TITLES = {"OP1": "R-O-C-K-S", "ED1": "Wind", ...}
# ---------------------------------------------------------------------------
TITLES: dict[str, str] = {}

# Externe Programme, die je Kommando vorhanden sein müssen.
_REQUIRED_BINARIES = {
    "fingerprint": ["ffprobe", "ffmpeg", "fpcalc"],
    "detect": ["ffprobe", "ffmpeg", "fpcalc"],
    "extract": ["smartcut"],
    "run": ["ffprobe", "ffmpeg", "fpcalc", "smartcut"],
}


def check_dependencies(command: str) -> None:
    """Prüft früh, ob alle nötigen Programme im PATH liegen, und bricht mit
    klarer Meldung ab statt mit einem Traceback mitten im Lauf."""
    missing = [b for b in _REQUIRED_BINARIES.get(command, []) if shutil.which(b) is None]
    if missing:
        raise SystemExit(
            "Fehlende Programme: " + ", ".join(missing) + "\n"
            "Installation:\n"
            "  pip install smartcut          (liefert 'smartcut')\n"
            "  fpcalc  -> Paket 'libchromaprint-tools' (Debian/Ubuntu) bzw. 'chromaprint'\n"
            "  ffmpeg/ffprobe -> Paket 'ffmpeg'"
        )


# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    root: Path                                   # Serien-Stammordner (enthält S01, S02, ...)
    out_dir: Path                                # Zielordner für OP/ED (.op_ed)
    cache_dir: Path                              # Fingerprint-Cache
    season_glob: str = "S[0-9][0-9]"             # Staffel-Ordner
    file_glob: str = "*.mkv"
    # Chromaprint liefert ~8,007 Fingerprint-Items pro Sekunde.
    items_per_sec: float = 8.007
    # Such-Fenster (Sekunden) für OP (Kopf) bzw. ED (Ende).
    head_seconds: float = 240.0
    tail_seconds: float = 260.0
    # Maximaler Versatz zwischen zwei Folgen (Sek.) – fängt Cold-Open-/Längenunterschiede ab.
    max_offset_seconds: float = 120.0
    # Match-Schwelle: max. Hamming-Distanz pro 32-Bit-Item (von 32).
    bit_threshold: int = 8
    # Erlaubte Lücke (Items) innerhalb eines Laufs (~1,5 s).
    gap_items: int = 12
    # Mindestlänge, ab der ein Lauf als OP/ED gilt (Sekunden).
    min_theme_seconds: float = 45.0
    # Frame-Refine: Suchfenster (Sek.) um die Audio-Grenze.
    refine_window: float = 2.5
    # Max. Folgen-Lücke, über die zwei Gruppen mit gleichem Thema verbunden werden
    # (z. B. Recap-Folge ohne OP, die einen Bereich künstlich teilt).
    merge_gap: int = 3
    # Voll-Scan: ganze Folge fingerprinten (Intro/Outro an beliebiger Position).
    # Dann wird das Array hälftig geteilt: erste Hälfte = OP-Suche, zweite = ED.
    full_scan: bool = False
    # Überlappung (Sek.) der beiden Hälften im Voll-Scan, damit ein mittiges
    # Thema nicht genau an der Trennlinie zerschnitten wird.
    full_margin_seconds: float = 30.0

    @property
    def max_offset_items(self) -> int:
        return int(self.max_offset_seconds * self.items_per_sec)

    @property
    def min_theme_items(self) -> int:
        return int(self.min_theme_seconds * self.items_per_sec)


# ---------------------------------------------------------------------------
# Folgen-Erkennung
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Episode:
    absolute: int   # absolute Folgennummer (z. B. 0010 -> 10)
    season: int
    episode: int    # Folge innerhalb der Staffel
    path: Path

    @property
    def se(self) -> str:
        return f"S{self.season:02d}E{self.episode:02d}"


_FNAME_RE = re.compile(r"S(\d\d)E(\d\d)\s*-\s*(\d{3,4})")


def discover_episodes(cfg: Config) -> dict[int, Episode]:
    """Liest alle Folgen ein und mappt absolute Nummer -> Episode.

    Erwartet Dateinamen mit ``S01E02 - 0002`` (Staffel/Folge + absolute Nummer).
    """
    episodes: dict[int, Episode] = {}
    for season_dir in sorted(cfg.root.glob(cfg.season_glob)):
        if not season_dir.is_dir():
            continue
        for f in sorted(season_dir.glob(cfg.file_glob)):
            m = _FNAME_RE.search(f.name)
            if not m:
                continue
            season, ep, absolute = int(m.group(1)), int(m.group(2)), int(m.group(3))
            episodes[absolute] = Episode(absolute, season, ep, f)
    if not episodes:
        raise SystemExit(f"Keine Folgen unter {cfg.root} (glob {cfg.season_glob}/{cfg.file_glob}) gefunden.")
    return episodes


# ---------------------------------------------------------------------------
# Fingerprinting (mit Cache)
# ---------------------------------------------------------------------------

_FP_RE = re.compile(r"FINGERPRINT=([\-\d,]+)")


@dataclass
class FP:
    """Fingerprints einer Folge: getrennt für Kopf (OP) und Ende (ED)."""
    head: np.ndarray      # Items ab Sekunde 0
    tail: np.ndarray      # Items ab Sekunde ``tail_base``
    duration: float       # Gesamtdauer (s)
    tail_base: float      # absolute Startzeit des Tail-Fensters (s)

    def side(self, kind: str) -> np.ndarray:
        return self.head if kind == "OP" else self.tail

    def base(self, kind: str) -> float:
        return 0.0 if kind == "OP" else self.tail_base


def _fpcalc_parse(stdout: str) -> np.ndarray:
    m = _FP_RE.search(stdout)
    if not m:
        raise RuntimeError("fpcalc lieferte keinen Fingerprint:\n" + stdout[:200])
    return np.array([int(x) & 0xFFFFFFFF for x in m.group(1).split(",")], dtype=np.uint32)


def _probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True,
    ).stdout.strip()
    return float(out)


class Fingerprinter:
    """Berechnet Chromaprint-Roh-Fingerprints (Kopf + Ende) und cacht sie.

    Es wird bewusst nicht die ganze Datei fingerprintet: das OP liegt im Kopf
    (erste ``head_seconds``), das ED im Ende (letzte ``tail_seconds``). Das spart
    massiv I/O. Cache-Layout::

        <cache_dir>/<abs>_head.npy   uint32-Array (Kopf)
        <cache_dir>/<abs>_tail.npy   uint32-Array (Ende)
        <cache_dir>/manifest.json    {abs: [size, mtime, duration, tail_base]}
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.cfg.cache_dir.mkdir(parents=True, exist_ok=True)
        self._manifest_path = cfg.cache_dir / "manifest.json"
        self._manifest: dict[str, list] = {}
        self._mem: dict[int, FP] = {}      # In-Memory-Cache (vermeidet wiederholtes npy-Laden)
        self._lock = threading.Lock()
        if self._manifest_path.exists():
            self._manifest = json.loads(self._manifest_path.read_text())

    def _head_path(self, ep: Episode) -> Path:
        return self.cfg.cache_dir / f"{ep.absolute:04d}_head.npy"

    def _tail_path(self, ep: Episode) -> Path:
        return self.cfg.cache_dir / f"{ep.absolute:04d}_tail.npy"

    def _full_path(self, ep: Episode) -> Path:
        return self.cfg.cache_dir / f"{ep.absolute:04d}_full.npy"

    def _is_fresh(self, ep: Episode) -> bool:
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
        """Teilt einen Ganzdatei-Fingerprint in zwei überlappende Hälften:
        Kopf (für OP-Suche) und Ende (für ED-Suche)."""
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
            capture_output=True, text=True,
        )
        return _fpcalc_parse(out.stdout)

    def _compute_tail(self, ep: Episode, duration: float) -> tuple[np.ndarray, float]:
        tail_base = max(0.0, duration - self.cfg.tail_seconds)
        ff = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{tail_base:.3f}",
             "-i", str(ep.path), "-vn", "-ac", "1", "-ar", "11025", "-f", "wav", "-"],
            stdout=subprocess.PIPE,
        )
        fc = subprocess.run(
            ["fpcalc", "-raw", "-length", str(int(self.cfg.tail_seconds) + 40), "-"],
            stdin=ff.stdout, capture_output=True, text=True,
        )
        ff.stdout.close()
        ff.wait()
        return _fpcalc_parse(fc.stdout), tail_base

    def _compute_full(self, ep: Episode) -> np.ndarray:
        out = subprocess.run(
            ["fpcalc", "-raw", "-length", "100000", str(ep.path)],
            capture_output=True, text=True,
        )
        return _fpcalc_parse(out.stdout)

    def compute(self, ep: Episode) -> FP:
        """Fingerprint (Kopf+Ende) einer Folge – aus Speicher/Cache oder neu.

        Im Voll-Scan-Modus (``cfg.full_scan``) wird die ganze Folge gefingerprintet
        und in zwei überlappende Hälften (Kopf/Ende) zerlegt.
        """
        if ep.absolute in self._mem:
            return self._mem[ep.absolute]
        if self._is_fresh(ep):
            _, _, dur, tail_base = self._manifest[str(ep.absolute)]
            if self.cfg.full_scan:
                head, tail, tail_base = self._split_full(np.load(self._full_path(ep)), dur)
            else:
                head, tail = np.load(self._head_path(ep)), np.load(self._tail_path(ep))
            fp = FP(head, tail, dur, tail_base)
            self._mem[ep.absolute] = fp
            return fp
        duration = _probe_duration(ep.path)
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


# ---------------------------------------------------------------------------
# Lauf-Erkennung (Hamming-Distanz auf 32-Bit-Fingerprint-Items)
# ---------------------------------------------------------------------------

_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bitweise Hamming-Distanz zweier gleichlanger uint32-Arrays (vektorisiert)."""
    x = np.bitwise_xor(a, b).view(np.uint8).reshape(-1, 4)
    return _POPCOUNT8[x].sum(axis=1)


@dataclass
class Run:
    """Ein zusammenhängender Übereinstimmungs-Lauf zwischen zwei Folgen."""
    length: int        # Items
    start_a: int       # Start-Index in Array a
    end_a: int         # End-Index (inklusive) in Array a
    offset: int        # Versatz (b-Index = a-Index + offset)

    @property
    def seconds(self) -> float:
        return self.length / 8.007


def _longest_gapped_run(ok: np.ndarray, gap: int) -> tuple[int, int, int]:
    """Längster Lauf von ``True`` in ``ok``, der bis zu ``gap`` aufeinander-
    folgende ``False`` toleriert. Gibt (länge, start, end_inklusive) lokal zurück."""
    best = (0, 0, -1)
    cur_start: Optional[int] = None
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
    """Längster gap-toleranter Match-Lauf über alle Offsets.

    Zweistufig (schnell): erst je Offset die *Anzahl* Treffer vektorisiert zählen
    und den besten Offset wählen, dann nur dort den eigentlichen Lauf bestimmen.
    """
    max_off = cfg.max_offset_items
    best_off, best_cnt = 0, -1
    for off in range(-max_off, max_off + 1):
        lo = max(0, -off)
        hi = min(len(a), len(b) - off)
        if hi - lo < 2:
            continue
        d = _hamming(a[lo:hi], b[lo + off:hi + off])
        cnt = int(np.count_nonzero(d <= cfg.bit_threshold))
        if cnt > best_cnt:
            best_cnt, best_off = cnt, off
    off = best_off
    lo = max(0, -off)
    hi = min(len(a), len(b) - off)
    if hi - lo < 2:
        return Run(0, 0, -1, 0)
    d = _hamming(a[lo:hi], b[lo + off:hi + off])
    ok = d <= cfg.bit_threshold
    length, s, e = _longest_gapped_run(ok, cfg.gap_items)
    return Run(length, lo + s, lo + e, off)


# ---------------------------------------------------------------------------
# Automatische Gruppen-Erkennung (welche Folgen teilen ein OP/ED)
# ---------------------------------------------------------------------------

@dataclass
class Group:
    kind: str            # OP / ED
    index: int           # 1-basiert, in Reihenfolge des Auftretens
    members: list[int]   # absolute Folgennummern dieses Bereichs

    @property
    def abs_start(self) -> int:
        return self.members[0]

    @property
    def abs_end(self) -> int:
        return self.members[-1]


def _shares_theme(kind: str, ep_a: Episode, ep_b: Episode,
                  fp: Fingerprinter, cfg: Config) -> bool:
    """Teilen zwei Folgen dasselbe OP/ED (langer Match-Lauf)?"""
    run = best_run(fp.compute(ep_a).side(kind), fp.compute(ep_b).side(kind), cfg)
    return run.length >= cfg.min_theme_items


def discover_groups(kind: str, episodes: dict[int, Episode],
                    fp: Fingerprinter, cfg: Config) -> list[Group]:
    """Ermittelt die OP/ED-Gruppen rein aus den Fingerprints – ohne Vorwissen."""
    abss = sorted(episodes)
    # 1) Teilen benachbarte Folgen das Thema?
    shares = [_shares_theme(kind, episodes[abss[i]], episodes[abss[i + 1]], fp, cfg)
              for i in range(len(abss) - 1)]
    # 2) Rohgruppen = maximale Läufe benachbarter Folgen mit gemeinsamem Thema.
    raw: list[list[int]] = []
    start = 0
    for i in range(len(abss)):
        if i == len(abss) - 1 or not shares[i]:
            raw.append(abss[start:i + 1])
            start = i + 1
    # 3) Unbestätigte Einzelfolgen (kein Nachbar teilt das Thema) verwerfen.
    confirmed = [g for g in raw if len(g) >= 2]
    if not confirmed:
        return []
    # 4) Inhaltliches Zusammenführen: zwei aufeinanderfolgende Gruppen, deren
    #    Repräsentanten dasselbe Thema haben und die nur durch wenige themenlose
    #    Folgen (z. B. Recap) getrennt sind, gehören zusammen.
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


# ---------------------------------------------------------------------------
# Segment-Bestimmung pro Gruppe (Konsens mehrerer Nachbarvergleiche)
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    kind: str
    index: int
    title: str           # optionaler Klartext-Titel ("" = generisch)
    abs_start: int
    abs_end: int
    source_abs: int      # Folge, aus der extrahiert wird
    start: float         # Sekunden (Audio, vor Refine)
    end: float
    refined_start: Optional[float] = None
    refined_end: Optional[float] = None
    note: str = ""

    @property
    def cut_start(self) -> float:
        return self.refined_start if self.refined_start is not None else self.start

    @property
    def cut_end(self) -> float:
        return self.refined_end if self.refined_end is not None else self.end


def find_segment(group: Group, episodes: dict[int, Episode],
                 fp: Fingerprinter, cfg: Config) -> Optional[Segment]:
    """Bestimmt das OP/ED-Segment einer Gruppe via Median mehrerer
    Nachbarvergleiche innerhalb des Bereichs (robust gegen Ausreißer)."""
    members = group.members
    mid = members[len(members) // 2]
    for ref_abs in [mid] + [a for a in members if a != mid][:2]:
        ref = fp.compute(episodes[ref_abs])
        base = ref.base(group.kind)
        starts, ends = [], []
        for nb in sorted([a for a in members if a != ref_abs], key=lambda a: abs(a - ref_abs))[:3]:
            run = best_run(ref.side(group.kind), fp.compute(episodes[nb]).side(group.kind), cfg)
            if run.length < cfg.min_theme_items:
                continue
            starts.append(base + run.start_a / cfg.items_per_sec)
            ends.append(base + run.end_a / cfg.items_per_sec)
        if starts:
            title = TITLES.get(f"{group.kind}{group.index}", "")
            return Segment(group.kind, group.index, title, group.abs_start, group.abs_end,
                           ref_abs, float(np.median(starts)), float(np.median(ends)),
                           note=f"konsens aus {len(starts)} nachbarn")
    return None


# ---------------------------------------------------------------------------
# Frame-genaues Nachschärfen der Schnittgrenzen
# ---------------------------------------------------------------------------

def _blackdetect(path: Path, t0: float, dur: float,
                 pic_th: float = 0.97, d: float = 0.02) -> list[tuple[float, float]]:
    """Schwarzbild-Intervalle (absolut) im Fenster [t0, t0+dur]."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
         "-i", str(path), "-vf", f"blackdetect=d={d}:pic_th={pic_th}",
         "-an", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    return [(t0 + float(m.group(1)), t0 + float(m.group(2)))
            for m in re.finditer(r"black_start:([\d.]+) black_end:([\d.]+)", out)]


def _scene_cuts(path: Path, t0: float, dur: float, threshold: float = 0.3) -> list[float]:
    """Harte Szenenschnitte (absolute Zeit) im Fenster."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}",
         "-i", str(path), "-vf", f"select='gt(scene,{threshold})',showinfo",
         "-an", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    return [t0 + float(m.group(1)) for m in re.finditer(r"pts_time:([\d.]+)", out)]


def refine_boundary(path: Path, t: float, edge: str, cfg: Config) -> tuple[float, str]:
    """Schärft eine Grenze ``t`` auf den nächsten Schwarzbild-/Szenenschnitt.

    edge: 'start' (auf Black-Ende / Cut schnappen) oder 'end' (auf Black-Anfang /
    Cut). Fällt auf den Audio-Wert zurück, wenn nichts Passendes im Fenster liegt.
    """
    if t <= 0.05:
        return 0.0, "datei-start"
    w = cfg.refine_window
    blacks = _blackdetect(path, max(0, t - w), 2 * w)
    if blacks:
        bs, be = min(blacks, key=lambda iv: min(abs(iv[0] - t), abs(iv[1] - t)))
        snap = be if edge == "start" else bs
        if abs(snap - t) <= w:
            return snap, f"blackframe({snap:.3f})"
    cuts = _scene_cuts(path, max(0, t - w), 2 * w)
    if cuts:
        snap = min(cuts, key=lambda c: abs(c - t))
        if abs(snap - t) <= w:
            return snap, f"szenenschnitt({snap:.3f})"
    return t, "audio (kein snap)"


def refine_segment(seg: Segment, episodes: dict[int, Episode], cfg: Config) -> None:
    path = episodes[seg.source_abs].path
    rs, m1 = refine_boundary(path, seg.start, "start", cfg)
    re_, m2 = refine_boundary(path, seg.end, "end", cfg)
    seg.refined_start, seg.refined_end = rs, re_
    seg.note = (seg.note + f"; start:{m1}; end:{m2}").strip("; ")


# ---------------------------------------------------------------------------
# Extraktion mit smartcut
# ---------------------------------------------------------------------------

def output_name(seg: Segment, episodes: dict[int, Episode]) -> str:
    a, b = episodes[seg.abs_start], episodes[seg.abs_end]
    label = f"{seg.kind}{seg.index}"
    if seg.title:
        label += f" - {seg.title}"
    return f"{label}_{a.se}_-_{b.se}.mkv"


def extract(seg: Segment, episodes: dict[int, Episode], cfg: Config) -> Path:
    src = episodes[seg.source_abs].path
    out = cfg.out_dir / output_name(seg, episodes)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["smartcut", str(src), str(out),
         "--keep", f"{seg.cut_start:.3f},{seg.cut_end:.3f}"],
        check=True,
    )
    return out


# ---------------------------------------------------------------------------
# Persistenz
# ---------------------------------------------------------------------------

def segments_to_json(segs: list[Segment], episodes: dict[int, Episode]) -> str:
    data = []
    for s in segs:
        data.append({
            "kind": s.kind, "index": s.index, "title": s.title,
            "abs_start": s.abs_start, "abs_end": s.abs_end,
            "range": f"{episodes[s.abs_start].se}-{episodes[s.abs_end].se}",
            "source_se": episodes[s.source_abs].se, "source_abs": s.source_abs,
            "start": round(s.cut_start, 3), "end": round(s.cut_end, 3),
            "duration": round(s.cut_end - s.cut_start, 3),
            "filename": output_name(s, episodes), "note": s.note,
        })
    return json.dumps(data, indent=2, ensure_ascii=False)


def segments_from_json(path: Path) -> list[Segment]:
    segs = []
    for d in json.loads(path.read_text()):
        segs.append(Segment(d["kind"], d["index"], d.get("title", ""),
                            d["abs_start"], d["abs_end"], d["source_abs"],
                            d["start"], d["end"], d["start"], d["end"], d.get("note", "")))
    return segs


# ---------------------------------------------------------------------------
# Kommandos
# ---------------------------------------------------------------------------

def cmd_fingerprint(cfg: Config, workers: int = 2, only_abs: Optional[set[int]] = None) -> None:
    # Default bewusst niedrig: I/O-gebunden; hohe Parallelität lohnt nur bei SSD/NVMe.
    episodes = discover_episodes(cfg)
    fp = Fingerprinter(cfg)
    pool = [e for e in episodes.values() if only_abs is None or e.absolute in only_abs]
    todo = [e for e in pool if not fp._is_fresh(e)]
    print(f"{len(episodes)} Folgen, {len(todo)} zu fingerprinten ({workers} parallel) ...", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for _ in ex.map(fp.compute, sorted(todo, key=lambda e: e.absolute)):
            done += 1
            if done % 10 == 0:
                fp.save_manifest()
                print(f"  {done}/{len(todo)}", flush=True)
    fp.save_manifest()
    print("Fingerprints fertig.", flush=True)


def cmd_detect(cfg: Config, kinds: tuple[str, ...] = ("OP", "ED")) -> list[Segment]:
    episodes = discover_episodes(cfg)
    fp = Fingerprinter(cfg)
    segs: list[Segment] = []
    for kind in kinds:
        groups = discover_groups(kind, episodes, fp, cfg)
        print(f"{kind}: {len(groups)} Gruppen erkannt", flush=True)
        for g in groups:
            seg = find_segment(g, episodes, fp, cfg)
            if seg is None:
                print(f"  ! {kind}{g.index} ({episodes[g.abs_start].se}-{episodes[g.abs_end].se}): "
                      f"kein Segment bestimmbar", flush=True)
                continue
            refine_segment(seg, episodes, cfg)
            segs.append(seg)
            print(f"  {kind}{g.index:>2}  {episodes[g.abs_start].se}-{episodes[g.abs_end].se}"
                  f" ({len(g.members):>2} Folgen)  src {episodes[seg.source_abs].se}  "
                  f"{seg.cut_start:8.3f}-{seg.cut_end:8.3f}s ({seg.cut_end-seg.cut_start:5.1f}s)", flush=True)
    fp.save_manifest()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "detection.json").write_text(segments_to_json(segs, episodes))
    print(f"-> {cfg.out_dir / 'detection.json'}", flush=True)
    return segs


def cmd_extract(cfg: Config, segs: list[Segment]) -> None:
    episodes = discover_episodes(cfg)
    for s in segs:
        out = extract(s, episodes, cfg)
        print(f"  -> {out.name}", flush=True)


def build_config(root: str) -> Config:
    root_p = Path(root)
    out = root_p / ".op_ed"
    return Config(root=root_p, out_dir=out, cache_dir=out / ".cache")


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="OP/ED automatisch erkennen und frame-genau extrahieren.")
    p.add_argument("command", choices=["fingerprint", "detect", "extract", "run"])
    p.add_argument("--root", default=str(Path(__file__).resolve().parent.parent),
                   help="Serien-Stammordner (Default: Elternordner von .op_ed)")
    p.add_argument("--only", default=None, choices=["OP", "ED"], help="Nur OP oder nur ED")
    p.add_argument("--abs", default=None,
                   help="Nur diese absoluten Folgennummern fingerprinten, z. B. '12,13,14'")
    p.add_argument("--workers", type=int, default=2,
                   help="Parallele fpcalc-Prozesse. HDD/NAS: 1-2 (höher = Seek-Thrashing). SSD/NVMe: 8+.")
    p.add_argument("--full", action="store_true",
                   help="Voll-Scan: ganze Folge fingerprinten (Intro/Outro an beliebiger Stelle). Mehr I/O.")
    p.add_argument("--head-seconds", type=float, default=None,
                   help="Kopf-Fenster (s) für die OP-Suche überschreiben (Default 240).")
    p.add_argument("--tail-seconds", type=float, default=None,
                   help="End-Fenster (s) für die ED-Suche überschreiben (Default 260).")
    args = p.parse_args(argv)

    cfg = build_config(args.root)
    cfg.full_scan = args.full
    if args.head_seconds is not None:
        cfg.head_seconds = args.head_seconds
    if args.tail_seconds is not None:
        cfg.tail_seconds = args.tail_seconds
    kinds = (args.only,) if args.only else ("OP", "ED")
    only_abs = {int(x) for x in args.abs.split(",")} if args.abs else None

    check_dependencies(args.command)

    if args.command == "fingerprint":
        cmd_fingerprint(cfg, workers=args.workers, only_abs=only_abs)
    elif args.command == "detect":
        cmd_detect(cfg, kinds)
    elif args.command == "extract":
        cmd_extract(cfg, segments_from_json(cfg.out_dir / "detection.json"))
    elif args.command == "run":
        cmd_fingerprint(cfg, workers=args.workers, only_abs=only_abs)
        segs = cmd_detect(cfg, kinds)
        cmd_extract(cfg, segs)


if __name__ == "__main__":
    main()
