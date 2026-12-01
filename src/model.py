"""Build the pretrained Faster R-CNN baseline with a new head for the ten classes."""

from pathlib import Path

import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .config import TORCH_HUB_DIR

WEIGHTS = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
WEIGHTS_FILE = TORCH_HUB_DIR / "checkpoints" / Path(WEIGHTS.url).name
NUM_CLASSES = 11  # Dataset category IDs 1-10, plus background 0.


def build_model(progress=True):
    """Load the official COCO_V1 detector, then attach a new 11-class predictor.

    Normalization and resizing stay inside the detector with Torchvision's
    defaults: short edge 800, long edge at most 1333, batch padding to
    multiples of 32. The Dataset supplies original-size RGB tensors in [0, 1],
    and predictions come back in original image pixels.
    """
    torch.hub.set_dir(str(TORCH_HUB_DIR))
    model = fasterrcnn_resnet50_fpn(weights=WEIGHTS, weights_backbone=None, progress=progress)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    return model


def model_settings(model):
    """Return the preprocessing and inference settings recorded with every run."""
    transform, heads = model.transform, model.roi_heads
    return {
        "architecture": "fasterrcnn_resnet50_fpn",
        "initial_weights": f"{type(WEIGHTS).__name__}.{WEIGHTS.name}",
        "num_classes": heads.box_predictor.cls_score.out_features,
        "min_size": list(transform.min_size),
        "max_size": transform.max_size,
        "image_mean": list(transform.image_mean),
        "image_std": list(transform.image_std),
        "score_threshold": heads.score_thresh,
        "nms_threshold": heads.nms_thresh,
        "detections_per_image": heads.detections_per_img,
    }
