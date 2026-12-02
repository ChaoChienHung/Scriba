# Scriba

This repository serves as a **sandbox** for **building**, **training**, and **evaluating handwritten text** parsing models, while **also supporting the development of real-world applications**. It contains experiments with **different model architectures**, **preprocessing pipelines**, and **decoding strategies** for **recognizing** and **structuring handwritten text**. Stack: Python, PyTorch, and Hugging Face Transformers (TrOCR, Donut).

## Quick start

1. Install Python 3 and the dependencies: `pip install -r requirements.txt` (per-model pins in `models/<Name>/requirements.txt`).
2. Download the training data: follow [docs/workflows/dataset-download-workflow.md](docs/workflows/dataset-download-workflow.md). **Optional**: you can also prepare your own dataset and place it inside the `data/` folder.
3. Train: `training/train_trocr.py` is the TrOCR training entry point (work in progress, see `TODO.md`).

### Inference

Not documented yet. `models/TrOCR/trocr.py` and `models/Donut/donut.py` are single-image demo scripts (`microsoft/trocr-base-handwritten`, `naver-clova-ix/donut-base`).

## Terminology

- **TrOCR**: Microsoft's transformer OCR model (`VisionEncoderDecoderModel` + `TrOCRProcessor`); the main training target, in `models/TrOCR/` and `training/train_trocr.py`.
- **Donut**: NAVER Clova's OCR-free document understanding model; demo in `models/Donut/`.
- **landlord dataset**: the Kaggle Handwriting Recognition dataset (handwritten names), stored raw in `data/raw/landlord/{test,train,validation}/` as `images/` + `label.csv`.
- **Raw vs processed data**: `data/raw/` holds downloaded data untouched; `data/processed/v<N>/` (planned) holds versioned train/val/test splits.
- **CER**: character error rate, the evaluation metric in `training/metrics.py`.

## Repository Map

Current folders. The planned full layout (preprocessing, experiments, versioned data) is in [docs/design/target-layout-design.md](docs/design/target-layout-design.md).

```text
Scriba/
├── cache/                     # Tokenizers, model weights, dataset caches (local)
├── config/                    # Settings dataclass (paths) and config.yaml
├── data/
│   ├── raw/                   # Downloaded datasets (landlord/ is git-ignored)
│   └── processed/             # Versioned processed splits (planned)
├── models/                    # Model demos and per-model requirements (Donut/, TrOCR/)
├── training/                  # Dataset, metrics, and training scripts
├── scripts/                   # Helper scripts (download_dataset.sh)
├── utils/                     # Shared utilities (empty)
├── docs/                      # design/, workflows/
│   └── README.md              # docs/ classification, placement rules, and navigation
├── main.py                    # Application entry point (empty)
├── requirements.txt           # Python dependencies
├── AGENTS.md                  # Root agent instructions and repo-wide invariants
├── HANDOFF.md                 # Latest stopping point for agent handoff
├── TODO.md                    # Unfinished and long-term tasks
├── REVIEW.md                  # Completed work awaiting human review
└── README.md                  # Project entry point and everyday workflow
```

## Everyday workflow

1. Get data into `data/raw/` (download workflow above).
2. Edit model, dataset, or training code under `models/`, `training/`, `config/`.
3. Run a training script and record results (planned: `experiments/<model>_v<N>/`).

### Common commands

```bash
pip install -r requirements.txt           # Install dependencies
cd scripts && bash download_dataset.sh    # Download the landlord dataset
python -m compileall -q config models training main.py   # Syntax check (no test suite yet)
```

## Documentation ownership

This is the only full map of which file owns what; other files link here in one line instead of copying it. `docs/` internal classification lives in [docs/README.md](docs/README.md).

- **Project and documentation entry points**
  - `README.md`: Shared entry point (quick start, terminology, repository map, everyday workflow, this map).
  - [docs/README.md](docs/README.md): `docs/` classification, placement rules, and task navigation.

- **Agent guidance and detailed docs**
  - `AGENTS.md`: Agent essentials, repo-wide invariants, and entry points.
  - `docs/workflows/`: Step-by-step repo procedures (dataset download).
  - `docs/design/`: Design rationale and the planned target layout.

- **Work tracking**
  - `HANDOFF.md`: Latest stopping point.
  - `TODO.md`: Unfinished and long-term tasks.
  - `REVIEW.md`: Completed work awaiting human review.

## References

1. [Handwriting Recognition Data](https://www.kaggle.com/datasets/landlord/handwriting-recognition/data)
