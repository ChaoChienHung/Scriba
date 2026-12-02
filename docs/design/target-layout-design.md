# Target layout design

The planned repository layout for Scriba. It is a **target**, not the current state: several folders and files below (`preprocessing/`, `experiments/`, `training/evaluate.py`, `training/train_donut.py`, `models/<name>/model.py` and `config.py`, `data/processed/<version>/`) do not exist yet. The current folders are in the root [README.md](../../README.md) Repository Map.

## Why this shape

- **Sandbox first, application later**: model architectures, preprocessing pipelines, and decoding strategies are kept as separate, swappable modules so experiments can compare them, while the same modules can back a real application.
- **Raw vs processed data**: downloaded datasets stay untouched under `data/raw/<source>/`; derived, versioned splits live under `data/processed/v<N>/` so every experiment can name the exact data version it used.
- **One folder per experiment**: each run (`experiments/<model>_v<N>/`) keeps its checkpoints, metrics, and the config that produced them.
- **Model wrappers**: each architecture under `models/<name>/` exposes a `model.py` (encapsulation / abstraction) and a `config.py`.

## Planned tree

```text
repo/
│
├── cache/                                  # Tokenizers, Weights, etc.
│
├── data/
│   ├── processed/
│   │   ├── v1/
│   │   │   ├── test/
│   │   │   │   ├── images/
│   │   │   │   └── labels.csv
│   │   │   ├── train/
│   │   │   │   ├── images/
│   │   │   │   └── labels.csv
│   │   │   └── val/
│   │   │       ├── images/
│   │   │       └── labels.csv
│   │   ├── v2/
│   │   │   ├── test/
│   │   │   │   ├── images/
│   │   │   │   └── labels.csv
│   │   │   ├── train/
│   │   │   │   ├── images/
│   │   │   │   └── labels.csv
│   │   │   └── val/
│   │   │       ├── images/
│   │   │       └── labels.csv
│   │   └── README.md
│   │
│   └── raw/
│       └── landlord/
│           ├── test                        # Testing Data
│           │   ├── images/
│           │   └── label.csv
│           ├── train                       # Training Data
│           │   ├── images/
│           │   └── label.csv
│           └── validation                  # Validation Data
│               ├── images/
│               └── label.csv
│
├── preprocessing/                          # Data Transformations
│   ├── image.py
│   ├── text.py
│   ├── tokenizer.py
│   └── __init__.py
│
├── models/                                 # Model Architectures
│   ├── donut/
│   │   ├── model.py                        # Encapsulation / Abstraction
│   │   └── config.py
│   ├── trocr/
│   │   ├── model.py                        # Encapsulation / Abstraction
│   │   └── config.py
│   └── __init__.py
│
├── training/                               # Training and Evaluation Logic
│   ├── common.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── metrics.py
│   ├── train_donut.py
│   └── train_trocr.py
│
├── experiments/                            # Experiment Result
│   ├── trocr_v1/
│   │   ├── checkpoints/
│   │   ├── metrics.json
│   │   └── config.yaml
│   └── donut_v1/
│
├── scripts/
│   └── download_dataset.sh
│
├── utils/
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Notes

- The original plan listed `models/` twice: once with lowercase `donut/` and `trocr/` wrappers, once with the current `Donut/` and `TrOCR/` folders. The lowercase wrappers are the target; the capitalized folders are what exists today.
- The original plan also listed a root `DevNotes.md` (empty); its role is now covered by `HANDOFF.md`, `TODO.md`, and `REVIEW.md`.
