"""Paths and the training recipe shared by training and evaluation.

The recipe values are the provisional settings used by every completed main
run, not tuned hyperparameters. Edit them here; each run records them in its
run_config.json and checkpoints.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data" / "bdd100k_subset_10k"
OUTPUT_ROOT = REPO_ROOT / "outputs"
TORCH_HUB_DIR = OUTPUT_ROOT / "torch" / "hub"  # Cache of the official detection weights.

EPOCHS = 10  # Observation window; convergence is not established.
BATCH_SIZE = 2
VAL_BATCH_SIZE = 2
LEARNING_RATE = 0.005  # Constant: no scheduler, warmup or AMP.
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
SEED = 42
DEVICE = "cuda:0"
PRINT_EVERY = 50  # Batches between progress lines.
