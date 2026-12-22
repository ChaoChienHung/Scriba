# Scriba

This repository serves as a **sandbox** for **building**, **training**, and **evaluating handwritten text** parsing models, while **also supporting the development of real-world applications**. It contains experiments with **different model architectures**, **preprocessing pipelines**, and **decoding strategies** for **recognizing** and **structuring handwritten text**. Stack: Python, PyTorch, and Hugging Face Transformers (TrOCR, Donut).

## Quick start

1. Install Python 3 and the dependencies: `pip install -r requirements.txt` (per-model pins in each variant's `requirements.txt`).
2. Download the training data: follow [docs/workflows/dataset-download-workflow.md](docs/workflows/dataset-download-workflow.md). **Optional**: you can also prepare your own dataset and place it inside `experiments/data/`.
3. Train: `experiments/Recognition/TrOCR/baseline/train.py` is the TrOCR training entry point (work in progress, see `TODO.md`).

### Inference

No model has been chosen for `app/` yet. TrOCR can be called through the `trocr` candidate in [`experiments/Pipeline/Recognize/`](experiments/Pipeline/Recognize/README.md) (not yet run with the real model); `experiments/Recognition/Donut/baseline/demo.py` is a single-image demo.

## Terminology

- **TrOCR**: Microsoft's transformer OCR model (`VisionEncoderDecoderModel` + `TrOCRProcessor`); the main training target, in `experiments/Recognition/TrOCR/`.
- **Donut**: NAVER Clova's OCR-free document understanding model; demo in `experiments/Recognition/Donut/`.
- **landlord dataset**: the Kaggle Handwriting Recognition dataset (handwritten names), stored raw in `experiments/data/raw/landlord/{test,train,validation}/` as `images/` + `label.csv`.
- **Raw vs processed data**: `experiments/data/raw/` holds downloaded data untouched; `experiments/data/processed/v<N>/` (planned) holds versioned train/val/test splits.
- **CER**: character error rate, the main metric, computed in `experiments/core/scoring.py`.

## Repository Map

Methods are compared in [`experiments/`](experiments/README.md); the chosen one is copied to [`app/`](app/README.md). Why it is split this way: [docs/design/target-layout-design.md](docs/design/target-layout-design.md).

```text
Scriba/
├── app/                       # What people and agents use
│   ├── cli.py                 # Run a feature on a JSON request
│   ├── core/                  # Pipeline runner, shared by features
│   ├── Recognize/             # Image to text (no pipeline chosen yet)
│   └── tests/
├── experiments/               # Compare methods
│   ├── core/                  # Datasets, runs, CER scoring, comparison, cache paths
│   ├── Recognition/           # Models: TrOCR/baseline/, Donut/baseline/
│   ├── Pipeline/Recognize/    # Candidate pipelines
│   ├── data/                  # raw/<source>/ and processed/v<N>/ (git-ignored)
│   └── cache/                 # Model weights and dataset caches (git-ignored)
├── scripts/                   # Helper scripts (download_dataset.sh)
├── docs/                      # design/, workflows/
│   └── README.md              # docs/ classification, placement rules, and navigation
├── tools/                     # check_docs.py
├── requirements.txt           # Shared Python dependencies
├── AGENTS.md                  # Root agent instructions and repo-wide invariants
├── HANDOFF.md                 # Latest stopping point for agent handoff
├── TODO.md                    # Unfinished and long-term tasks
├── REVIEW.md                  # Completed work awaiting human review
└── README.md                  # Project entry point and everyday workflow
```

## Everyday workflow

1. Get data into `experiments/data/raw/` (download workflow above).
2. Edit a variant under `experiments/Recognition/<Family>/<variant>/`; copy it first if it already has a logged result.
3. Train or run it, then record the result in the family's `Experiment-log.md`.

### Common commands

```bash
pip install -r requirements.txt           # Install dependencies
cd scripts && bash download_dataset.sh    # Download the landlord dataset
python3 -m unittest discover -s app/tests
python3 -m unittest discover -s experiments -t experiments
```

## Documentation ownership

This is the only full map of which file owns what; other files link here in one line instead of copying it. `docs/` internal classification lives in [docs/README.md](docs/README.md).

- **Project and documentation entry points**
  - `README.md`: Shared entry point (quick start, terminology, repository map, everyday workflow, this map).
  - [docs/README.md](docs/README.md): `docs/` classification, placement rules, and task navigation.

- **Agent guidance and detailed docs**
  - `AGENTS.md`: Agent essentials, repo-wide invariants, and entry points.
  - `docs/workflows/`: Step-by-step repo procedures (dataset download).
  - `docs/design/`: Design rationale and the reasons for the layout.

- **Work tracking**
  - `HANDOFF.md`: Latest stopping point.
  - `TODO.md`: Unfinished and long-term tasks.
  - `REVIEW.md`: Completed work awaiting human review.

## References

1. [Handwriting Recognition Data](https://www.kaggle.com/datasets/landlord/handwriting-recognition/data)
