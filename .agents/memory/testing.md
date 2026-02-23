# Testing

- Use unit tests around `src/proteinmpnn_worker/indexing.py` for position normalization rules.
- Current focused regression coverage is in `tests/test_indexing.py`:
  - valid 1-based positions
  - out-of-range rejection
  - zero-indexed rejection path
  - auto-detected fixed-position clipping
  - bounds checks for omit-aa and aa-bias maps

## Running Tests

- `pixi run -e dev python -m pytest -q tests/test_indexing.py`
