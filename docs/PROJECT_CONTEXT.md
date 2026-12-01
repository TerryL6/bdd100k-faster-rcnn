# Project Context

Last updated: 2026-11-30. Lasting facts and decisions. Progress is in [Current Status](CURRENT_STATUS.md), results in [Experiment Log](EXPERIMENT_LOG.md), and working rules in [AGENTS.md](../AGENTS.md).

## Project and Responsibility

University deep-learning group project: *Improving Robustness of Object Detection under Diverse Driving Conditions*. The group compares YOLOv8s, Faster R-CNN and RT-DETRv2-S on a shared BDD100K subset. This repository is the Faster R-CNN part: train and evaluate a reproducible baseline and analyze it under different weather and lighting conditions. Group members prepared the dataset and supplied the shared evaluator; dataset preparation is outside this repository.

## Dataset (`data/bdd100k_subset_10k/`, not in Git)

The supplied `README.md`, `class_mapping.json` and cleaned COCO annotations are the authoritative contract. Never modify, resample or repartition the dataset; cleaning, sampling, label conversion and split creation are already done. The group sampled within the original splits, approximately proportional to weather by time of day, with seed 18794; this describes the preparation, not a training seed.

| Split | Images | Valid boxes | Use |
|---|---:|---:|---|
| train | 7,000 | 128,949 | Fine-tuning |
| val | 1,000 | 18,465 | Model selection, tuning and condition analysis |
| test | 2,000 | 36,951 | Final evaluation only, after all choices are fixed |
| Total | 10,000 | 184,365 | |

Preparation removed 44 boxes with non-positive width or height (dataset README and `reports/conversion_summary.json`).

```text
bdd100k_subset_10k/
|-- README.md, class_mapping.json, data.yaml, sampling_config.json
|-- images/{train,val,test}/            original JPG images
|-- annotations/{train,val,test}.json    cleaned COCO detection labels
|-- annotations/subsets/val_*.json       COCO labels of the validation condition subsets
|-- subsets/val_*.txt                    file lists of those subsets
|-- labels/{train,val,test}/             YOLO labels (not used here)
|-- labels_original/{train,val,test}/    original JSON, provenance only
|-- manifests/{train,val,test}.txt       fixed image IDs
|-- metadata_clean.csv, metadata.csv     per-image attributes (prefer the clean file)
|-- reports/                             preparation statistics and checks
`-- preview/, preview_converted/         annotation visualizations, not inputs
```

COCO contract:

- Each JSON has `images`, `annotations` and `categories`. Image records carry numeric COCO IDs (validation 9001-10000), the JPG basename in `file_name`, the size, and weather, time of day and scene. Join `file_name` with `images/<split>/`.
- `bbox` is `[x_min, y_min, width, height]` in absolute pixels, with `area` and `iscrowd = 0`.
- Keep every supplied image and category ID in predictions; use `metadata_clean.csv` (`coco_image_id`) or `reports/image_id_map.csv` when mapping files to IDs, never batch indices.
- Do not rebuild labels from `labels_original/`, and do not edit `data.yaml` or `sampling_config.json`.

| Name | YOLO ID | COCO ID |
|---|---:|---:|
| person | 0 | 1 |
| rider | 1 | 2 |
| car | 2 | 3 |
| truck | 3 | 4 |
| bus | 4 | 5 |
| train | 5 | 6 |
| motor | 6 | 7 |
| bike | 7 | 8 |
| traffic light | 8 | 9 |
| traffic sign | 9 | 10 |

The category `train` is a railway train (the directory `train/` is the training split). Keep `bike` and `motor` as supplied. Never reuse the COCO-pretrained model's category IDs.

Validation condition subsets (they overlap and share `images/val/`; never add their counts):

| Name | Selection | Images | Valid boxes |
|---|---|---:|---:|
| val_all | All validation images | 1,000 | 18,465 |
| val_clear_daytime | `weather=clear` and `timeofday=daytime` | 176 | 3,241 |
| val_night | `timeofday=night` | 394 | 6,537 |
| val_dawn_dusk | `timeofday=dawn/dusk` | 77 | 1,499 |
| val_rainy | `weather=rainy` | 74 | 1,311 |
| val_overcast | `weather=overcast` | 124 | 2,604 |

Limitations reported with the dataset: validation has no `train` objects; only two validation images are foggy (no fog group); images with undefined attributes stay only in `val_all`; attributes may be noisy; no near-duplicate or video-source leakage audit was done; subsets differ in size and class mix. `reports/condition_counts.csv` and `reports/class_counts_clean.csv` help interpret condition and class distributions. `reports/evaluation_validation.json` is an evaluator check, not a model result.

## Model and Preprocessing

- Torchvision `fasterrcnn_resnet50_fpn` with `FasterRCNN_ResNet50_FPN_Weights.COCO_V1` (the original ResNet50-FPN detector, not V2), `weights_backbone=None`, then a new `FastRCNNPredictor` with 11 classification and 44 box outputs. Official file: <https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth>, cached at `outputs/torch/hub/checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth` (167,502,836 bytes, SHA-256 `258fb6c638b15964ddcdd1ae0748c5eef1be9e732750120cc857feed3faac384`). Training and evaluation refuse to start without the cached file rather than download it. References: [Torchvision model documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html) and the [official predictor-replacement tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html).
- Factory defaults kept and never tuned: FrozenBatchNorm2d, trainable backbone stages `layer2`-`layer4` (earlier stages frozen), score threshold 0.05, NMS IoU 0.5, at most 100 detections per image.
- The Dataset returns original-size RGB float32 images in [0, 1] and float32 xyxy pixel boxes, converted in memory only; boxes are not clipped, rounded or filtered, and source files are never written.
- Inside the detector: one normalization (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`), aspect-preserving bilinear resize with short edge 800 and long edge at most 1333 (`align_corners=False`), and zero padding of the batch to multiples of 32. A 720x1280 image becomes 749x1333 content in a 768x1344 batch. Predictions return in original pixels and are exported as COCO xywh with original IDs.

## Evaluation Protocol

- Scoring uses the shared root-level `evaluate_team.py`, supplied by the group on 2026-10-20 and adopted as the standard. Its original `images`, `objects`, `mAP`, `AP50`, `per_class` and subset definitions are preserved. Local compatibility changes: no project-external runtime path, copies of inputs before pycocotools mutates them, support for missing `info` and empty predictions or ground truth, explicit UTF-8, and added AP75, size AP, recall and per-class AP50/AP75 fields.
- pycocotools COCOeval, bbox, category-aware: IoU 0.50:0.05:0.95, 101 recall points, maxDets 1/10/100, standard small/medium/large areas, 0-1 scale. The evaluator adds no score filter, NMS, clipping or ID remapping.
- A class without ground truth in an evaluated set is null in the shared JSON and `Not evaluable` in reports, excluded from means, never zero. This always applies to railway `train` on validation.
- Validation must cover all 1,000 images. Checkpoints are selected by full-validation mAP (IoU 0.50:0.95); ties keep the earlier epoch.
- `mAP_major4` is the mean AP of person, car, traffic light and traffic sign, which exist in every condition group; it supplements standard mAP and does not replace it. Signed relative change is `100 * (condition - clear daytime) / clear daytime` (negative means lower); relative drop reverses the sign, and percentage-point drop is `100 * (clear daytime - condition)`. The shared `mAP_drop_vs_clear_daytime` stays clear-daytime mAP minus subset mAP on the 0-1 scale. Condition comparisons are descriptive because subsets overlap and differ in size and class mix.
- COCO AR is not the same quantity as the precision/recall reported by the YOLO validator.
- Open group question: prediction export rules differ between models. This Faster R-CNN exports at most 100 detections per image with score at least 0.05, while RT-DETR exports its top 300 per image without a score filter. A shared scorer does not undo model-side filtering.

## Decisions

- **2026-10-19:** an isolated `.venv` with the verified Torch pair; see [Environment](ENVIRONMENT.md).
- **2026-10-20:** the provisional recipe (SGD LR 0.005, momentum 0.9, weight decay 0.0005, batch size 2, seed 42, constant LR) is a starting point, not a tuned choice. The shared evaluator became the scoring standard.
- **2026-10-21:** after the fixed-640 run scored lower, the user restored Torchvision's default 800/1333 input rule. This validation-informed decision must be reported as such, with the 640 run kept as supplementary evidence; its different budget means it is not a strict resolution ablation. Main comparisons use each detector's documented input rule with shared data, classes, evaluator and selection rule, so they compare configured systems, not architectures alone or equal compute.
- **2026-11-08:** one combined training-only augmentation policy (flip plus mild brightness/contrast) was compared against the baseline; it does not measure each component separately.
- **2026-11-30:** code cleanup on branch `cleanup` without changing training or evaluation behavior; Git tag `pre-cleanup` (`ef67fc63`) keeps the earlier code. Removed: early development check scripts, the one-time legacy continuation tool, and the square-canvas helpers used only by the 640 run (reproducing that run needs the tagged code). The recipe and paths live in `src/config.py`. Resume requires identical recorded settings and only accepts checkpoints written by the cleaned trainer. New runs save `best.pth` without optimizer/RNG state, keep the best epoch's report and predictions, and record all 12 COCO summary metrics per epoch. `python -m src.evaluate --checkpoint ...` is the standard way to evaluate a saved checkpoint (validation and condition subsets only).

## Fixed Rules

- Fine-tune on the training split; use validation for selection, tuning and condition analysis.
- Never use the test split or its results for any choice. Run the final test evaluation once, after the model and hyperparameters are fixed.
- Keep `data/` and `outputs/` ignored by Git; store checkpoints, predictions and other artifacts under `outputs/`.
