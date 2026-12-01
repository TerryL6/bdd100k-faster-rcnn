"""Validate a Faster R-CNN model and score it with the shared team evaluator.

Evaluate a saved checkpoint from the repository root:
    python -m src.evaluate --checkpoint outputs/training/<run>/best.pth
    python -m src.evaluate --checkpoint outputs/training/<run>/best.pth --subsets

Results go to a new directory under outputs/evaluation/. Only the validation
split is available; the test split stays reserved until the final model is fixed.
"""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import torch
from torchvision.ops import box_convert

from evaluate_team import evaluate as team_evaluate
from evaluate_team import evaluate_validation

from .config import DATA_ROOT, DEVICE, OUTPUT_ROOT, REPO_ROOT, VAL_BATCH_SIZE
from .dataset import BDD100KDataset, make_dataloader
from .model import WEIGHTS_FILE, build_model, model_settings

NOT_EVALUABLE = "Not evaluable"
# Report names of evaluate_team.py's twelve COCO summary metrics.
METRICS = {
    "bbox_mAP": "mAP", "bbox_AP50": "AP50", "bbox_AP75": "AP75",
    "bbox_AP_small": "AP_small", "bbox_AP_medium": "AP_medium", "bbox_AP_large": "AP_large",
    "bbox_AR_max1": "AR1", "bbox_AR_max10": "AR10", "bbox_AR_max100": "AR100",
    "bbox_AR_small": "AR_small", "bbox_AR_medium": "AR_medium", "bbox_AR_large": "AR_large",
}
# Frequent classes present in every condition subset; the reports compare their mean AP.
MAJOR4 = ("person", "car", "traffic light", "traffic sign")


def evaluate(model, loader, dataset, device):
    """Predict every dataset image exactly once, then score; return (report, predictions)."""
    predictions, image_ids = predict(model, loader, device)
    if sorted(image_ids) != sorted(dataset.image_ids):
        raise ValueError("Evaluation must predict every dataset image exactly once.")
    report = score(dataset.coco.dataset, predictions)
    report["split"] = dataset.split
    report["settings"]["device"] = str(device)
    report["settings"]["model"] = model_settings(model)
    return report, predictions


def predict(model, loader, device):
    """Return COCO prediction rows and the image IDs seen, restoring the model's mode."""
    was_training = model.training
    model.eval()
    predictions, image_ids = [], []
    try:
        with torch.inference_mode():
            for images, targets in loader:
                outputs = model([image.to(device) for image in images])
                for target, output in zip(targets, outputs, strict=True):
                    image_id = int(target["image_id"].item())
                    image_ids.append(image_id)
                    # Boxes are already in original image pixels; COCO uses xywh.
                    boxes = box_convert(output["boxes"].cpu(), in_fmt="xyxy", out_fmt="xywh")
                    predictions.extend(
                        {"image_id": image_id, "category_id": label, "bbox": box, "score": confidence}
                        for box, label, confidence in zip(
                            boxes.tolist(), output["labels"].tolist(), output["scores"].tolist()))
    finally:
        model.train(was_training)
    return predictions, image_ids


def score(ground_truth, predictions):
    """Score COCO predictions with evaluate_team.py; undefined values become Not evaluable."""
    result = team_evaluate(ground_truth, predictions)

    def label(value):
        return NOT_EVALUABLE if value is None else value

    return {
        "image_count": result["images"],
        "object_count": result["objects"],
        "prediction_count": len(predictions),
        "metrics": {name: label(result[key]) for name, key in METRICS.items()},
        "per_category": [{**row, "AP": label(row["AP"]), "AP50": label(row["AP50"]),
                          "AP75": label(row["AP75"])} for row in result["per_category"]],
        "settings": {**result["settings"], "shared_evaluator": "evaluate_team.py",
                     "undefined_metric": NOT_EVALUABLE},
        "coco_summary": result["coco_summary"],
    }


def score_conditions(predictions, data_root):
    """Score full validation and the five fixed condition subsets; return (raw, summary rows).

    Subsets overlap, so differences are descriptive, not causal. mAP_major4 is the
    mean AP of MAJOR4; its change is 100 * (subset - clear daytime) / clear daytime.
    """
    raw = evaluate_validation(data_root, predictions)
    rows = []
    for subset, result in raw["results"].items():
        values = [result["per_class"][name] for name in MAJOR4]
        rows.append({"subset": subset, "images": result["images"], "objects": result["objects"],
                     "mAP": result["mAP"], "AP50": result["AP50"], "AP75": result["AP75"],
                     "mAP_major4": None if None in values else sum(values) / len(values)})
    clear = next(row["mAP_major4"] for row in rows if row["subset"] == "val_clear_daytime")
    for row in rows:
        defined = row["subset"] != "val_all" and clear and row["mAP_major4"] is not None
        row["major4_change_vs_clear_pct"] = 100 * (row["mAP_major4"] - clear) / clear if defined else None
    return raw, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="a run's best.pth or latest.pth")
    parser.add_argument("--output-dir", type=Path,
                        help="new directory inside outputs/ (default: outputs/evaluation/<time>_<run>_<file>)")
    parser.add_argument("--subsets", action="store_true",
                        help="also score the five validation condition subsets, with mAP_major4")
    args = parser.parse_args(argv)
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")
    default_name = f"{datetime.now():%Y%m%d_%H%M%S}_{checkpoint.parent.name}_{checkpoint.stem}"
    output_dir = (args.output_dir or OUTPUT_ROOT / "evaluation" / default_name).resolve()
    if not output_dir.is_relative_to(OUTPUT_ROOT.resolve()) or output_dir.exists():
        parser.error(f"--output-dir must be a new directory inside outputs/: {output_dir}")
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the environment or DEVICE in src/config.py.")
    if not WEIGHTS_FILE.is_file():
        raise FileNotFoundError(f"The official pretrained weights must already be cached at {WEIGHTS_FILE}.")

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = build_model(progress=False)
    check_input_rule(saved, model)
    model.load_state_dict(saved["model_state_dict"])
    model.to(device)
    dataset = BDD100KDataset(DATA_ROOT, "val")
    report, predictions = evaluate(model, make_dataloader(dataset, batch_size=VAL_BATCH_SIZE), dataset, device)
    report["checkpoint"] = {"path": display_path(checkpoint), "sha256": sha256(checkpoint),
                            "epoch": saved.get("epoch"), "global_step": saved.get("global_step")}
    output_dir.mkdir(parents=True)
    write_json(output_dir / "validation.json", report)
    write_json(output_dir / "predictions.json", predictions)
    metrics = report["metrics"]
    print(f"{display_path(checkpoint)} (epoch {saved.get('epoch')}): mAP={metrics['bbox_mAP']:.4f} "
          f"AP50={metrics['bbox_AP50']:.4f} AP75={metrics['bbox_AP75']:.4f}")
    if args.subsets:
        raw, rows = score_conditions(predictions, DATA_ROOT)
        write_json(output_dir / "conditions.json", {**raw, "summary": rows})
        with (output_dir / "conditions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            change = row["major4_change_vs_clear_pct"]
            print(f"  {row['subset']:<18} images={row['images']:<5} mAP={row['mAP']:.4f} "
                  f"mAP_major4={row['mAP_major4']:.4f} change={'n/a' if change is None else f'{change:+.2f}%'}")
    print(f"Saved to {output_dir}")


# Small support functions are kept below the main flow.
def check_input_rule(saved, model):
    """Refuse checkpoints trained with another input rule, such as the historical 640 canvas."""
    settings = saved.get("settings", {})
    recorded = settings.get("model") or settings.get("transform") or {}  # Cleaned or older format.
    expected = {"min_size": list(model.transform.min_size), "max_size": model.transform.max_size}
    if (any(key in recorded and recorded[key] != value for key, value in expected.items())
            or recorded.get("resize_policy", "torchvision_default") != "torchvision_default"):
        raise ValueError("This checkpoint used a different input rule (for example the historical 640 "
                         "square canvas); evaluate it with the code at Git tag pre-cleanup.")


def display_path(path):
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else str(path)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
