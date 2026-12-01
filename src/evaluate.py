"""Run inference on the validation split and score it with the shared team evaluator."""

import torch
from torchvision.ops import box_convert

from evaluate_team import evaluate as team_evaluate

from .model import model_settings

NOT_EVALUABLE = "Not evaluable"
# Report names of evaluate_team.py's twelve COCO summary metrics.
METRICS = {
    "bbox_mAP": "mAP", "bbox_AP50": "AP50", "bbox_AP75": "AP75",
    "bbox_AP_small": "AP_small", "bbox_AP_medium": "AP_medium", "bbox_AP_large": "AP_large",
    "bbox_AR_max1": "AR1", "bbox_AR_max10": "AR10", "bbox_AR_max100": "AR100",
    "bbox_AR_small": "AR_small", "bbox_AR_medium": "AR_medium", "bbox_AR_large": "AR_large",
}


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
