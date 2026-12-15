# TODO

## Task rules

- Write one task per checkbox with a clear outcome and acceptance criteria.
- Record scope and dependencies only when they affect implementation.
- Keep long-term ideas here until they are accepted, rejected, or completed.
- A task may be a broad direction with optional sub-items nested two spaces under it (`  - [ ]`). Put acceptance on the parent when the sub-items are steps toward it, or on each sub-item when they ship separately.
- Check a parent only after every sub-item is checked or removed; `python3 tools/check_docs.py` flags a checked item with an unchecked sub-item.

## Task classification

- `P0..P4` describe importance and impact, not implementation cost.
- `Agent-friendly`: clear rules and acceptance; can be delegated with little confirmation.
- `Author-driven`: depends on the owner's judgment, taste, naming, direction, or writing intent.

## Agent-friendly

- [ ] P1 Make `training/train_trocr.py` runnable
  - **Context:** `train_df`/`val_df` are never defined; `HandwritingDataset` is called with `cache_path` but takes `cache_dir`; `output_dir` joins a `datetime` object; `training/metrics.py` uses `processor` without importing it and `datasets.load_metric` (removed in recent `datasets`); `datasets` is not in `requirements.txt`.
  - **Scope:** `training/`, `requirements.txt`.
  - **Acceptance:** a short training run on a small landlord subset completes and reports CER.
- [ ] P2 Fix `HandwritingDataset` caching
  - **Context:** it creates `cache_dir` as a directory and then calls `torch.load`/`torch.save` on that directory path.
  - **Scope:** `training/dataset.py`.
  - **Acceptance:** first run writes a cache file; second run loads it.
- [ ] P2 Make `scripts/download_dataset.sh` path-independent
  - **Context:** it only works when run from `scripts/` (mixes `./` and `../data`). The old README said `chmod 600 ./scripts/download_dataset.sh`, which looks like a mix-up with `chmod 600 ~/.kaggle/kaggle.json`.
  - **Acceptance:** the script works from any folder; `docs/workflows/dataset-download-workflow.md` updated.
- [ ] P3 Add a minimal test suite and ignore `cache/` and `__pycache__/` in `.gitignore`
  - **Acceptance:** `pytest` runs at least a dataset and metric smoke test; `AGENTS.md` Commands updated.

## Author-driven

- [ ] Build out the target layout (`preprocessing/`, `experiments/`, `data/processed/v<N>/`, `models/<name>/model.py`, Donut training)
  - **Decision needed:** order and scope; see `docs/design/target-layout-design.md`.
  - **Acceptance:** README Repository Map matches the tree.
- [ ] Write the inference instructions and decide what `main.py` and `config/config.yaml` should hold
  - **Decision needed:** inference entry point and config format (both files are empty).
  - **Acceptance:** README Quick start has a working inference step.
