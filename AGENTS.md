# AGENTS.md

## Detection and matching
- The thresholds and the matching and grouping logic in `src/opening_ending_extractor/matching.py` and `src/opening_ending_extractor/detection.py` are validated. Do not change them unless explicitly asked.

## Installation docs
- Document installation from Git:
  - primary: `uv tool install git+https://github.com/Xitee1/opening-ending-extractor`
  - alternative: `pipx install git+https://github.com/Xitee1/opening-ending-extractor`
  - one-off run: `uvx --from git+https://github.com/Xitee1/opening-ending-extractor opening-ending-extractor`
  - from a checkout: `uv tool install .`
