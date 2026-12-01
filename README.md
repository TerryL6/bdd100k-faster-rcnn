# BDD100K Faster R-CNN Baseline

Fine-tunes and evaluates a COCO-pretrained Torchvision Faster R-CNN (ResNet50-FPN) on a fixed 10,000-image BDD100K subset. This is the Faster R-CNN part of a group project that compares object detectors under different weather and lighting conditions.

## Results

Full validation split (1,000 images), COCO bbox metrics:

| Model | mAP (0.50:0.95) | AP50 | AP75 |
|---|---:|---:|---:|
| Five-epoch run, epoch 4 (reference) | 0.2554 | 0.5171 | 0.2149 |
| Augmentation run, epoch 8 (highest observed) | 0.2565 | 0.5093 | 0.2287 |

Reference model by condition (`mAP_major4` = mean AP of person, car, traffic light, traffic sign):

| Condition | Images | mAP | mAP_major4 | Change vs clear daytime |
|---|---:|---:|---:|---:|
| Clear daytime | 176 | 0.2695 | 0.3086 | - |
| Night | 394 | 0.2023 | 0.2586 | -16.22% |
| Dawn/dusk | 77 | 0.3465 | 0.2928 | -5.14% |
| Rainy | 74 | 0.2402 | 0.2563 | -16.96% |
| Overcast | 124 | 0.3529 | 0.3185 | +3.21% |

Subsets overlap and are small, so these are descriptive differences. No final model has been selected and the test split has not been evaluated. All runs and exact values: [Experiment Log](docs/EXPERIMENT_LOG.md).

## Setup

- **Environment:** the project uses `.venv` with Python 3.13, Torch 2.14.0+cu130 and Torchvision 0.29.0+cu130; see [Environment](docs/ENVIRONMENT.md) to recreate it.
- **Data:** `data/bdd100k_subset_10k/` is supplied by the group and is not in Git. Never modify it.
- **Weights:** the official COCO_V1 weights must already be cached in `outputs/torch/hub/checkpoints/`; the scripts refuse to download them.

## Usage

Run from the repository root. The training recipe lives in [src/config.py](src/config.py).

Train a new run (creates `outputs/training/<timestamp>/`):

```powershell
& .\.venv\Scripts\python.exe -m src.train
```

Train with the mild training-only augmentation (flip plus brightness/contrast):

```powershell
& .\.venv\Scripts\python.exe -m src.train --augmentation mild
```

Continue a run to a larger total number of epochs, with unchanged settings:

```powershell
& .\.venv\Scripts\python.exe -m src.train --resume outputs/training/<run>/latest.pth --epochs 12
```

Evaluate a saved checkpoint on full validation, plus the five condition subsets:

```powershell
& .\.venv\Scripts\python.exe -m src.evaluate --checkpoint outputs/training/<run>/best.pth --subsets
```

Score an existing predictions file with the group's script directly:

```powershell
& .\.venv\Scripts\python.exe evaluate_team.py --root data/bdd100k_subset_10k --predictions <predictions.json> --split val --output <result.json>
```

Run the synthetic unit tests (no dataset or GPU needed):

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Code

| File | Responsibility |
|---|---|
| [src/config.py](src/config.py) | Paths and the training recipe: epochs, batch sizes, SGD values, seed and device |
| [src/dataset.py](src/dataset.py) | Read the fixed train/val COCO annotations; detection batching |
| [src/augmentation.py](src/augmentation.py) | Training-only horizontal flip with matching boxes, and mild brightness/contrast |
| [src/model.py](src/model.py) | COCO_V1 Faster R-CNN with a new 11-class head (10 classes plus background) |
| [src/train.py](src/train.py) | Training loop, full validation every epoch, checkpoints and resume |
| [src/evaluate.py](src/evaluate.py) | Inference, COCO export with original IDs, scoring, condition subsets, checkpoint command |
| [evaluate_team.py](evaluate_team.py) | The group's shared COCO scorer (kept as the common standard) |
| [tests/](tests) | Synthetic unit tests |

The core loop is `train_one_epoch()` in [src/train.py](src/train.py): move a batch to the GPU, compute the detector's four losses, backpropagate and take an SGD step. The detector normalizes and resizes images itself (short edge 800, long edge at most 1333), so the Dataset returns original-size images and boxes.

## Run Outputs

Each run directory contains:

- `run_config.json`: effective settings, target epochs and any resume source.
- `latest.pth`: the last completed epoch, with everything needed to resume.
- `best.pth`: model weights of the epoch with the highest validation mAP (ties keep the earlier epoch).
- `history.csv`: per-epoch losses, learning rate and all 12 COCO summary metrics.
- `validation.json` / `predictions.json`: report and predictions of the latest epoch.
- `best_validation.json` / `best_predictions.json`: the same for the best epoch.

Runs trained before the 2026-11-30 cleanup use an older layout: their `best.pth` also holds optimizer state, `history.csv` has only mAP/AP50/AP75, and there are no `best_*.json` files.

## Rules

- Train on the training split; select models and tune only on validation; evaluate the test split once, after everything is fixed.
- Keep original image and category IDs in predictions; report classes without ground truth (railway `train` on validation) as `Not evaluable`, never zero.
- `data/` and `outputs/` stay out of Git; every commit and push needs explicit confirmation.

Full rules are in [AGENTS.md](AGENTS.md).

## Documentation

- [Current Status](docs/CURRENT_STATUS.md): where the work stands and what comes next.
- [Experiment Log](docs/EXPERIMENT_LOG.md): every run, metric and evaluation.
- [Project Context](docs/PROJECT_CONTEXT.md): dataset contract, evaluation protocol and decisions.
- [Environment](docs/ENVIRONMENT.md): host, dependencies and setup.

The code before the cleanup, including the removed development checks and the 640-canvas helpers, is at Git tag `pre-cleanup`.
