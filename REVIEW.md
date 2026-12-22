# REVIEW

## Awaiting review

- [ ] Split the repository into `experiments/` and `app/`
  - **Delivered:** Models and training code moved to `experiments/Recognition/`, data to `experiments/data/`, `config/config.py` to `experiments/core/config.py`. Added CER scoring, the pipeline runner, and a `trocr` candidate. Removed the empty `main.py` and `config/config.yaml`.
  - **Evidence:** Unit tests pass. TrOCR itself was not run (no PyTorch or weights on this machine), and training still does not run.
  - **Review focus:** the new layout and the stage name `Recognition`.

- [ ] Adopt the portable documentation paradigm
  - **Delivered:** New `AGENTS.md`, `HANDOFF.md`, `TODO.md`, `REVIEW.md`, `docs/README.md`; README restructured (current Repository Map, Terminology, Documentation ownership); the planned folder tree moved to `docs/design/target-layout-design.md`; download instructions moved to `docs/workflows/dataset-download-workflow.md`; empty `DevNotes.md` removed.
  - **Evidence:** `python -m compileall -q config models training main.py` passes; links checked by hand.
  - **Review focus:** whether the planned tree in `target-layout-design.md` still reflects your intent, and the Terminology wording.
