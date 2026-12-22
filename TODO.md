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

- [ ] P1 Make `experiments/Recognition/TrOCR/baseline/train.py` runnable
  - **Context:** `train_df`/`val_df` are never defined; `HandwritingDataset` is called with `cache_path` but takes `cache_dir`; `output_dir` joins a `datetime` object; `metrics.py` uses `processor` without importing it and `datasets.load_metric` (removed in recent `datasets`); `datasets` is not in `requirements.txt`.
  - **Scope:** `experiments/Recognition/TrOCR/baseline/`.
  - **Acceptance:** a short training run on a small landlord subset completes and reports CER.
- [ ] P2 Fix `HandwritingDataset` caching
  - **Context:** it creates `cache_dir` as a directory and then calls `torch.load`/`torch.save` on that directory path.
  - **Scope:** `experiments/Recognition/TrOCR/baseline/dataset.py`.
  - **Acceptance:** first run writes a cache file; second run loads it.
- [ ] P2 Make `scripts/download_dataset.sh` path-independent
  - **Context:** it only works when run from `scripts/` (mixes `./` and `../experiments/data`). The old README said `chmod 600 ./scripts/download_dataset.sh`, which looks like a mix-up with `chmod 600 ~/.kaggle/kaggle.json`.
  - **Acceptance:** the script works from any folder; `docs/workflows/dataset-download-workflow.md` updated.
- [ ] P2 Run the `trocr` candidate on real images
  - **Context:** `node.py` was adapted from the single-image demo and has not been run with the real model; `load_cases` cannot read the landlord CSV files yet.
  - **Scope:** `experiments/core/data.py`, `experiments/Pipeline/Recognize/`.
  - **Acceptance:** a validation run on a landlord subset reports CER.

## Author-driven

- [ ] Choose the first pipeline for `app/Recognize/`
  - **Decision needed:** after the `trocr` candidate has a CER result.
  - **Acceptance:** `python3 app/cli.py Recognize <request.json>` returns text; README Inference updated.
- [ ] Decide on processed splits and Donut training
  - **Decision needed:** order and scope; see `docs/design/target-layout-design.md`.
