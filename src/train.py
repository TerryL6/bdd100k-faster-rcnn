"""Train Faster R-CNN on the fixed BDD100K training split, validating after every epoch.

Run from the repository root; the recipe lives in src/config.py:
    python -m src.train
    python -m src.train --augmentation mild
    python -m src.train --resume outputs/training/<run>/latest.pth --epochs 12

Each run directory receives run_config.json, latest.pth (full state for resume),
best.pth (weights with the highest validation mAP; ties keep the earlier epoch),
history.csv (losses and all 12 COCO summary metrics per epoch), the latest
epoch's validation.json and predictions.json, and the best epoch's
best_validation.json and best_predictions.json.
"""

import argparse
import csv
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .augmentation import TrainingAugmentation
from .config import (BATCH_SIZE, DATA_ROOT, DEVICE, EPOCHS, LEARNING_RATE, MOMENTUM,
                     OUTPUT_ROOT, PRINT_EVERY, SEED, VAL_BATCH_SIZE, WEIGHT_DECAY)
from .dataset import BDD100KDataset, make_dataloader
from .evaluate import METRICS, evaluate, write_json
from .model import WEIGHTS_FILE, build_model, model_settings


def train_one_epoch(model, loader, optimizer, device, *, epoch=1, print_every=PRINT_EVERY):
    """Read each batch, calculate loss, backpropagate, and update parameters."""
    model.train()
    loss_sums = {}
    image_count = 0
    steps = 0
    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = [image.to(device) for image in images]
        targets = [{key: value.to(device) for key, value in target.items()} for target in targets]

        optimizer.zero_grad(set_to_none=True)
        losses = model(images, targets)  # Two RPN and two ROI-head losses.
        total_loss = sum(losses.values())
        if not torch.isfinite(total_loss).item():
            raise RuntimeError(f"Non-finite loss at epoch {epoch}, batch {batch_index}.")
        total_loss.backward()
        optimizer.step()

        for name, value in losses.items():
            loss_sums[name] = loss_sums.get(name, 0.0) + value.item() * len(images)
        image_count += len(images)
        steps += 1
        if print_every and (batch_index % print_every == 0 or batch_index == len(loader)):
            print(f"epoch={epoch} batch={batch_index}/{len(loader)} "
                  f"loss={total_loss.item():.4f} lr={optimizer.param_groups[0]['lr']}", flush=True)

    if image_count == 0 or image_count != len(loader.dataset):
        raise RuntimeError("Training must visit every sample, including the final partial batch.")
    mean_losses = {name: value / image_count for name, value in loss_sums.items()}
    return {"losses": mean_losses, "total_loss": sum(mean_losses.values()),
            "steps": steps, "images": image_count}


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the environment or DEVICE in src/config.py.")
    if not WEIGHTS_FILE.is_file():
        raise FileNotFoundError(f"The official pretrained weights must already be cached at {WEIGHTS_FILE}.")
    seed_everything(SEED)

    # 1. Read the fixed splits; the detector normalizes and resizes internally.
    augmentation = TrainingAugmentation() if args.augmentation == "mild" else None
    train_dataset = BDD100KDataset(DATA_ROOT, "train", train_augmentation=augmentation)
    val_dataset = BDD100KDataset(DATA_ROOT, "val")
    train_loader = make_dataloader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = make_dataloader(val_dataset, batch_size=VAL_BATCH_SIZE)

    # 2. Load the pretrained detector and create SGD over its trainable parameters.
    model = build_model(progress=False).to(device)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    settings = {
        "seed": SEED, "batch_size": BATCH_SIZE, "val_batch_size": VAL_BATCH_SIZE,
        "num_workers": 0, "device": DEVICE,
        "optimizer": {"name": "SGD", "lr": LEARNING_RATE, "momentum": MOMENTUM,
                      "weight_decay": WEIGHT_DECAY},
        "augmentation": augmentation.settings() if augmentation is not None else None,
        "model": model_settings(model),
    }
    if args.resume:
        output_dir, state = resume(args.resume, model, optimizer, settings)
        if args.epochs <= state["epoch"]:
            raise ValueError(f"The run already has {state['epoch']} epochs; pass a larger --epochs.")
    else:
        output_dir = args.output_dir or OUTPUT_ROOT / "training" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_dir.mkdir(parents=True, exist_ok=False)
        state = {"epoch": 0, "global_step": 0, "best_mAP": -1.0, "best_epoch": 0, "history": []}
    write_json(output_dir / "run_config.json", {
        "target_epochs": args.epochs,
        "resumed_from": str(args.resume.resolve()) if args.resume else None,
        "settings": settings,
        "train_images": len(train_dataset), "val_images": len(val_dataset),
        "steps_per_epoch": len(train_loader),
        "selection_metric": "full-validation bbox mAP (IoU 0.50:0.95)",
    })
    print(f"Run: {output_dir}\nTrain images={len(train_dataset)}, validation images={len(val_dataset)}, "
          f"epochs {state['epoch'] + 1}-{args.epochs}, augmentation={args.augmentation}", flush=True)

    # 3. Train a complete epoch, validate on the full split, and save.
    categories = train_dataset.coco.dataset["categories"]
    history, global_step = state["history"], state["global_step"]
    best_map, best_epoch = state["best_mAP"], state["best_epoch"]
    for epoch in range(state["epoch"] + 1, args.epochs + 1):
        training = train_one_epoch(model, train_loader, optimizer, device, epoch=epoch)
        global_step += training["steps"]
        validation, predictions = evaluate(model, val_loader, val_dataset, device)
        metrics = validation["metrics"]
        score = metrics["bbox_mAP"]
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise RuntimeError("Validation mAP is not evaluable; no checkpoint can be selected.")
        improved = score > best_map  # Ties keep the earlier epoch.
        if improved:
            best_map, best_epoch = score, epoch
        history.append({"epoch": epoch, "global_step": global_step, **training["losses"],
                        "total_loss": training["total_loss"], "lr": optimizer.param_groups[0]["lr"],
                        **{name: metrics[key] for key, name in METRICS.items()}})
        checkpoint = {"epoch": epoch, "global_step": global_step, "best_mAP": best_map,
                      "best_epoch": best_epoch, "history": history, "settings": settings,
                      "categories": categories, "model_state_dict": model.state_dict(),
                      "optimizer_state_dict": optimizer.state_dict(), "rng_state": capture_rng_state()}
        save_checkpoint(output_dir / "latest.pth", checkpoint)
        report = {"epoch": epoch, **validation}
        files = {"validation.json": report, "predictions.json": predictions}
        if improved:
            save_best(output_dir / "best.pth", checkpoint)
            files.update({"best_validation.json": report, "best_predictions.json": predictions})
        write_history(output_dir / "history.csv", history)
        for name, value in files.items():
            write_json(output_dir / name, value)
        print(f"epoch={epoch} mean_loss={training['total_loss']:.4f} mAP={score:.4f} "
              f"AP50={metrics['bbox_AP50']:.4f} AP75={metrics['bbox_AP75']:.4f} best_epoch={best_epoch}",
              flush=True)


# Small support functions are kept below the training flow.
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--resume", type=Path, metavar="LATEST_PTH",
                             help="continue a run from its latest.pth, in the same directory")
    destination.add_argument("--output-dir", type=Path,
                             help="new run directory inside outputs/ (default: outputs/training/<timestamp>)")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help=f"total epochs, including resumed ones (default: {EPOCHS})")
    parser.add_argument("--augmentation", choices=("none", "mild"), default="none",
                        help="training-only horizontal flip and brightness/contrast (default: none)")
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.resume and (args.resume.name != "latest.pth" or not args.resume.is_file()):
        parser.error("--resume needs an existing latest.pth")
    if args.output_dir:
        args.output_dir = args.output_dir.resolve()
        if not args.output_dir.is_relative_to(OUTPUT_ROOT.resolve()):
            parser.error("--output-dir must be inside outputs/")
        if args.output_dir.exists():
            parser.error(f"--output-dir already exists: {args.output_dir}")
    return args


def resume(path, model, optimizer, settings):
    """Restore the last completed epoch of a run; only the epoch target may grow."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("settings") != settings:
        raise ValueError("Checkpoint settings differ from src/config.py and the given --augmentation; "
                         "resume needs identical settings, so start a fresh run instead.")
    model.load_state_dict(saved["model_state_dict"])
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    output_dir = path.resolve().parent
    if saved["best_epoch"] == saved["epoch"]:
        save_best(output_dir / "best.pth", saved)  # Also repairs an interrupted best.pth write.
    elif not (output_dir / "best.pth").is_file():
        raise FileNotFoundError(f"Missing {output_dir / 'best.pth'}; keep it next to latest.pth.")
    # Building the model consumed random numbers; restore right before the next shuffled epoch.
    restore_rng_state(saved["rng_state"])
    return output_dir, {key: saved[key] for key in ("epoch", "global_step", "best_mAP", "best_epoch", "history")}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state():
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), *state[2:]],
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng_state(state):
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(state["cpu"])
    if len(state["cuda"]) != torch.cuda.device_count():
        raise RuntimeError("Resume requires the same CUDA device count.")
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, checkpoint):
    """Write atomically, so an interrupted save never corrupts the previous file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_best(path, checkpoint):
    """best.pth is only for evaluation, so it leaves out optimizer and RNG state."""
    save_checkpoint(path, {key: value for key, value in checkpoint.items()
                           if key not in ("optimizer_state_dict", "rng_state")})


def write_history(path, history):
    if history:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)


if __name__ == "__main__":
    main()
