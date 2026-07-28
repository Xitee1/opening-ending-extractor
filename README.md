# opening-ending-extractor

Detect and extract openings (OP) and endings (ED) from a series/anime library — deterministically via audio fingerprinting (Chromaprint), cut frame-accurately and near-losslessly with [smartcut](https://github.com/skeskinen/smartcut) (only the cut points are re-encoded).

Successor of [chapter-extractor](https://github.com/Xitee1/chapter-extractor), which relied on chapter markers being present and accurate. This tool needs no chapters and no prior knowledge about the series.

## How it works

Nothing about a specific series is hardcoded. The OP/ED groups and their episode ranges are derived automatically from the fingerprints:

An OP/ED is the same audio segment across a range of episodes. Comparing two neighboring episodes therefore yields a long contiguous match run at the head (OP) or tail (ED). As long as consecutive episodes share that run, they belong to the same OP/ED group; where it disappears, there is a group boundary. The episode ranges emerge on their own — same principle as Jellyfin *Intro Skipper* / Plex. The audio-based cut times (~±0.3 s) are then refined to the exact frame via black-frame/scene-cut detection.

The pipeline:

1. **fingerprint** — compute Chromaprint fingerprints (head + tail) of all episodes, cached on disk.
2. **detect** — discover OP/ED groups and episode ranges, determine the cut times (neighbor consensus + frame refinement) → `detection.json`.
3. **extract** — cut the detected segments frame-accurately with smartcut.
4. **run** — all three in sequence.

Segments are named generically (`OP1`, `OP2`, … / `ED1`, `ED2`, … in order of first appearance) — song titles cannot be derived from audio. Optionally, pass a titles file (see below) or rename afterwards.

## Requirements

- Python 3.11+
- `ffmpeg` / `ffprobe` on PATH
- `fpcalc` on PATH — package `libchromaprint-tools` (Debian/Ubuntu) or `chromaprint` (Arch, Homebrew)
- [smartcut](https://pypi.org/project/smartcut/) — installed automatically as a Python dependency

## Installation

Install as an isolated CLI tool with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install git+https://github.com/Xitee1/opening-ending-extractor
```

or with [pipx](https://pipx.pypa.io/):

```bash
pipx install git+https://github.com/Xitee1/opening-ending-extractor
```

Try it once without installing:

```bash
uvx --from git+https://github.com/Xitee1/opening-ending-extractor opening-ending-extractor run /media/anime/show
```

From a local checkout: `uv tool install .`

## Usage

```
opening-ending-extractor <command> [root] [options]
```

`root` is the series root folder (default: current directory). Episodes are expected in season folders matching `S01`, `S02`, … or directly in the root. Filenames must contain a season/episode tag (`S01E02`); an absolute episode number after it (`S01E02 - 0002`) is used when every file has one, otherwise episodes are numbered sequentially in (season, episode) order.

Output goes to `<root>/.op_ed/` (extracted files + `detection.json`), the fingerprint cache to `<root>/.op_ed/.cache/`.

### Examples

Full pipeline over a library:

```bash
opening-ending-extractor run /media/anime/show
```

Fast fingerprinting on SSD/NVMe storage, then detect only openings:

```bash
opening-ending-extractor fingerprint /media/anime/show --workers 8
opening-ending-extractor detect /media/anime/show --only OP
```

Review/adjust `detection.json`, then cut — keeping only the Japanese audio track:

```bash
opening-ending-extractor extract /media/anime/show --audio-lang jpn
```

Intros/outros at unusual positions (fingerprint whole episodes):

```bash
opening-ending-extractor run /media/anime/show --full
```

With display titles in the output filenames:

```bash
echo '{"OP1": "R-O-C-K-S", "ED1": "Wind"}' > titles.json
opening-ending-extractor detect /media/anime/show --titles titles.json
```

### Options

| Option | Commands | Default | Description |
|---|---|---|---|
| `--out DIR` | all | `<root>/.op_ed` | Output folder for OP/ED files and `detection.json` |
| `--season-glob GLOB` | all | `S[0-9][0-9]` | Glob for season folders; if nothing matches, files are searched in the root |
| `--file-glob GLOB` | all | `*.mkv` | Glob for episode files |
| `--full` | all | off | Fingerprint whole episodes (intro/outro at any position). More I/O |
| `--head-seconds N` | all | 240 | Search window at the episode head for the OP |
| `--tail-seconds N` | all | 260 | Search window at the episode tail for the ED |
| `--workers N` | fingerprint, run | 2 | Parallel fpcalc processes. HDD/NAS: 1–2 (more causes seek thrashing), SSD/NVMe: 8+ |
| `--abs SPEC` | fingerprint, run | all | Only fingerprint these absolute episode numbers, e.g. `12,13,14` or `12-20` |
| `--only OP\|ED` | detect, run | both | Detect only openings or only endings |
| `--audio-lang LANG` | extract, run | all tracks | Keep only audio tracks with this language tag (ISO 639-2, e.g. `jpn`, `ger`) in the extracts, dropped losslessly via ffmpeg remux. If no track matches, all tracks are kept |
| `--titles JSON` | detect, run | — | JSON file mapping segment keys to display titles, e.g. `{"OP1": "R-O-C-K-S"}` |

### Output

`detect` prints a summary and writes `detection.json`:

```
OP: 2 group(s) detected
  OP 1  S01E01-S01E13 (13 episodes)  src S01E07    89.966- 179.988s ( 90.0s)
  OP 2  S01E14-S02E24 (35 episodes)  src S02E05     0.000-  89.977s ( 90.0s)
-> /media/anime/show/.op_ed/detection.json
```

`extract` writes one MKV per segment, named `<label>_<first>_-_<last>.mkv`, e.g. `OP1_S01E01_-_S01E13.mkv` (with a titles file: `OP1 - R-O-C-K-S_S01E01_-_S01E13.mkv`).

`detection.json` is human-editable — you can tweak cut times or delete unwanted segments before running `extract`.

## Library usage

The package can also be used programmatically:

```python
from opening_ending_extractor import Config, Fingerprinter, discover_episodes, discover_groups

cfg = Config.for_root("/media/anime/show")
episodes = discover_episodes(cfg)
groups = discover_groups("OP", episodes, Fingerprinter(cfg), cfg)
```

## Development

```bash
uv sync
uv run pytest
uv run ruff check
```
