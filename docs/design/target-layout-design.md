# Target layout design

Why the repository is laid out this way. The current folders are in the root [README.md](../../README.md) Repository Map; the working rules are in [experiments/README.md](../../experiments/README.md).

- **Experiments and app are separate**: many models can be compared without making it unclear which one is in use. The chosen one is copied into `app/`.
- **One folder per variant**: a model's code, tests, requirements, and runs stay together, so an old result can still be explained after newer variants appear. This replaces the earlier plan of separate `models/`, `training/`, and `experiments/<model>_v<N>/` folders.
- **Preprocessing is a stage when it is studied**: if image cleanup is compared on its own, it becomes `experiments/Preprocessing/<Family>/<variant>/` and a pipeline connects it to a recognizer. Until then it stays inside the variant that uses it.
- **Raw and processed data**: downloads stay untouched under `experiments/data/raw/<source>/`. Derived splits go to `experiments/data/processed/v<N>/`, so a run can name the exact version it used.

Not built yet: processed splits, `load_cases` for them in `experiments/core/data.py`, and Donut training.
