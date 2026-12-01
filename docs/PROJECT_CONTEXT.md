# Project Context

Last updated: 2026-11-30.

## Code Cleanup Decision (2026-11-30)

- The user chose to simplify the code on branch `cleanup` without changing training or evaluation behavior; Git tag `pre-cleanup` (`ef67fc63`) preserves the earlier code. Recorded experiments and their artifacts are unaffected.
- Removed: the early development check scripts, the one-time legacy continuation tool, and the square-canvas helpers that existed only to reproduce the historical 640 run. Reproducing that run requires the tagged code.
- Recipe constants and paths now live in `src/config.py`. Resume requires identical recorded settings and accepts only checkpoints written by the cleaned trainer. New `best.pth` files contain weights and run metadata without optimizer/RNG state.
- New runs keep the best epoch's report and predictions (`best_validation.json`, `best_predictions.json`) and record all 12 COCO summary metrics per epoch. `python -m src.evaluate --checkpoint ...` is the standard way to evaluate a saved checkpoint (validation and condition subsets only); one-off evaluation scripts are no longer needed.
- Sections below still describe the pre-cleanup code where they mention `IMAGE_SIZE`, square-canvas helpers, check scripts or legacy resume metadata; they will be condensed in a later cleanup step.

## Completed Augmentation Observation (2026-11-08)

The user manually completed independent `20261108_aug_flip_bc_10ep`: ten epochs / 35,000 updates with the prepared train-only flip/brightness/contrast policy and unchanged native-input recipe. Best is epoch 8 / step 28,000, mAP/AP50/AP75 0.2565383097396621 / 0.5092643787078364 / 0.22867297271462705. The mAP gain over the original epoch-4 reference is only 0.1093788901297632 percentage points, while AP50 decreases 0.781832085821843 points and AP75 increases 1.3786027886302983 points. The mAP gain over the other independent unaugmented ten-epoch best is 0.45874748799023535 points. This is the highest observed mAP, not a demonstrated stable policy benefit or an automatic final baseline selection. Preserve both reference and candidate.

Latest epoch 10 has mAP 0.23906873377249918; current JSON/predictions belong to epoch 10 and cover all 1,000 validation IDs with 62,112 detections. Epoch-8 detailed per-class/size/recall and predictions were not retained separately. Augmented condition results are `Not measured`; final test remains `Not evaluated`; duration/peak memory are `Not measured`. Review inspected saved state on CPU without model execution/inference/scoring. The preparation and manual-launch descriptions below are historical; the experiment directory now exists and training is complete. No further execution, setting change or final selection is authorized by this review.

## Augmentation Preparation Decision (2026-11-08, Historical)

The user authorized code preparation, CPU synthetic checks, syntax checks and documentation for one independent ten-epoch augmentation comparison. Training is **Not started** and must remain user-executed unless the user explicitly asks the assistant to execute training. Preparation also excludes real-model inference/scoring/benchmarking, dependency installation, weight downloads, test access, dataset edits, commits/pushes, report edits and cloud migration.

The selected combined policy is training-only horizontal flip with probability 0.5, followed independently with probability 0.5 by Torchvision ColorJitter brightness/contrast magnitudes 0.1/0.1. Each factor is sampled from [0.9, 1.1]; the two color operations use random order, without saturation/hue. Flips synchronously map continuous xyxy boxes with `W-x2, W-x1`; labels, IDs, area and iscrowd remain unchanged. Validation rejects augmentation. Dataset outputs keep original dimensions and [0,1] float32 values before the unchanged internal normalization/resize.

Initialize from existing cached COCO_V1 weights with a fresh 11-output head. Do not resume an old epoch-4 or epoch-10 checkpoint. Use ten complete 7,000-train/1,000-val cycles, native 800/1333 preprocessing, batches 2/2, constant SGD LR 0.005 / momentum 0.9 / weight decay 0.0005, seed 42, workers 0, cuda:0 and float32. Keep no scheduler/warmup/AMP/crop and inference score 0.05 / NMS 0.5 / maximum 100 detections. Team export alignment is separate. The original epoch-4 mAP 0.25544452083836444 remains the baseline; improvement is unmeasured.

The explicit entry is `python -m src.train --epochs 10 --augmentation mild --output-dir outputs/training/20261108_aug_flip_bc_10ep`. Fresh destinations must not exist and must be below `outputs/training/`; no old experiment is overwritten. `run_config.json` records the current total budget, initialization, augmentation and effective training settings. Augmented checkpoints include the full policy in `settings.augmentation`; reports include `training_settings`. Resume requires the same `--augmentation mild`, strict settings/categories/transform/history/best/SGD/RNG validation and a larger total target. Baseline `none` retains the historical settings identity; no saved missing metadata is filled automatically. This is a policy comparison, not a separate-component ablation or a causal/statistical robustness claim. Older preparation/experiment entries below retain their historical boundaries.

Preparation is complete: 34 targeted CPU synthetic tests, syntax and CLI-help checks passed. The ten-epoch check used a tiny model and stub validation, with no real detector or scoring. All 32 protected existing artifact/cache/contract files retained hashes/sizes/mtimes; five prior document edits are preserved. The formal training directory does not exist. See current status and experiment log for test scope, manual command and unmeasured results.

## Project and Responsibility

**Project:** Improving Robustness of Object Detection under Diverse Driving Conditions.

This is a university Deep Learning group project. The repository owner's responsibility is training and evaluating the Faster R-CNN baseline. Group members have already prepared the shared dataset. Dataset preparation is outside this repository's current implementation scope.

The goal is to establish a reproducible baseline and analyze object detection performance under different driving conditions. Hyperparameters and model choices must be determined using validation results before final test evaluation.

## Authoritative Local Dataset

Dataset root: `data/bdd100k_subset_10k/`.

The supplied `README.md`, `class_mapping.json`, and cleaned COCO annotations define the data contract. Their existing content must remain untouched. Cleaning, sampling, label conversion, and split creation are already complete; do not repeat them.

```text
bdd100k_subset_10k/
|-- README.md
|-- images/{train,val,test}/
|-- annotations/
|   |-- train.json
|   |-- val.json
|   |-- test.json
|   `-- subsets/val_*.json
|-- labels/{train,val,test}/
|-- labels_original/{train,val,test}/
|-- subsets/val_*.txt
|-- manifests/{train,val,test}.txt
|-- metadata_clean.csv
|-- metadata.csv
|-- class_mapping.json
|-- data.yaml
|-- sampling_config.json
|-- reports/
|-- preview/
`-- preview_converted/
```

Brace expressions and wildcards above summarize existing paths; they are not literal directory names.

### Fixed Splits

| Split | Images | Valid detection boxes | Intended use |
|---|---:|---:|---|
| train | 7,000 | 128,949 | Fine-tuning |
| val | 1,000 | 18,465 | Model selection, tuning, and condition analysis |
| test | 2,000 | 36,951 | Final evaluation after choices are fixed |
| Total | 10,000 | 184,365 | Fixed prepared dataset |

The dataset README reports a sampling seed of 18794 and sampling approximately proportional to weather by time of day within source splits. This describes the existing preparation process; it does not select a future training seed or authorize resampling.

### COCO Annotation Contract

- Use `annotations/train.json`, `annotations/val.json`, and eventually `annotations/test.json` with their matching `images/<split>/` directories.
- Each JSON contains `images`, `annotations`, and `categories`.
- Image `file_name` contains the JPG basename, not a path relative to the dataset root. Join it to the appropriate split image directory.
- Image records include numeric COCO IDs, dimensions, weather, time of day, and scene attributes.
- Annotation `bbox` values use absolute pixel coordinates in `[x_min, y_min, width, height]` format. Annotations include `area` and `iscrowd`; the supplied detection annotations have `iscrowd=0`.
- Preserve all supplied image IDs. Use annotation image IDs, `metadata_clean.csv`'s `coco_image_id`, or `reports/image_id_map.csv` for prediction export. Never substitute batch indices or newly assigned IDs.
- The future model adapter must handle the model's required box representation in memory; COCO prediction export must use COCO box format and original IDs. Do not rewrite source annotations.

### Fixed Categories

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

`train` as a category means a railway train; `train/` as a directory means the training split. Preserve `motor` and `bike` exactly. Pretrained COCO model category IDs do not define this dataset's mapping.

### Validation Condition Subsets

Each subset has a filename list at `subsets/<name>.txt` and COCO ground truth at `annotations/subsets/<name>.json`. All reference images in `images/val/`. Their image IDs and category IDs match the full validation annotations.

| Name | Selection | Images | Valid boxes |
|---|---|---:|---:|
| val_all | All validation images | 1,000 | 18,465 |
| val_clear_daytime | `weather=clear` and `timeofday=daytime` | 176 | 3,241 |
| val_night | `timeofday=night` | 394 | 6,537 |
| val_dawn_dusk | `timeofday=dawn/dusk` | 77 | 1,499 |
| val_rainy | `weather=rainy` | 74 | 1,311 |
| val_overcast | `weather=overcast` | 124 | 2,604 |

Subsets overlap, so their counts cannot be added together. For example, an image can be both rainy and night. Images with undefined attributes remain in `val_all`. The dataset README reports only two foggy validation images, with no separate foggy evaluation group.

### Supporting Files and Limitations

- `labels/` and `data.yaml` support YOLO consumers; Faster R-CNN will use the cleaned COCO annotations. No changes to `data.yaml` are needed for this project.
- `labels_original/` preserves original JSON annotations for provenance and may include non-detection tasks or boxes removed during cleaning. Do not use it to recreate training labels.
- `metadata_clean.csv` describes the 10,000 prepared images and valid objects. Prefer it over the pre-cleaning `metadata.csv` for analysis.
- `manifests/` records fixed image IDs without `.jpg`. `sampling_config.json` records preparation provenance and source-machine paths; leave it unchanged.
- `reports/condition_counts.csv` and `reports/class_counts_clean.csv` support interpretation of condition and category distributions.
- The dataset README and `reports/conversion_summary.json` report 44 removed invalid boxes and 184,365 valid boxes. The README also reports image decode checks and original-file hash checks from preparation. These are preparation-stage findings, not newly executed model experiments or a new full image-integrity audit.
- No near-duplicate or video-source leakage audit was reported in the dataset README. Environment attributes may be noisy.
- Validation has zero `train` category objects. Its AP must be labeled `Not evaluable`, not zero; apply the same rule to any category without ground truth in a particular evaluated subset.
- Condition subsets differ in size and class distribution. Interpret metric differences alongside sample and object counts.
- `reports/evaluation_validation.json` is an evaluator validation summary, not a trained model result or the shared evaluation program itself.
- `preview/` and `preview_converted/` contain annotated visualizations, not input images for training.

## Model and Evaluation Plan

- Frameworks: PyTorch and Torchvision.
- Baseline: Torchvision `fasterrcnn_resnet50_fpn` initialized with explicit `FasterRCNN_ResNet50_FPN_Weights.COCO_V1`, then a new `FastRCNNPredictor` for 11 outputs (foreground IDs 1-10, background 0). Four user-run independent experiments are preserved: one and five epochs at 800/1333, ten epochs with a fixed 640 canvas, then ten epochs at restored 800/1333. The old five-epoch best mAP is 0.25544452083836444; the 640 best is 0.17773109411680846. On 2026-10-21 the user chose to restore the default 800/1333 input rule for the main Faster R-CNN work. That independent ten-epoch run `20261021_022856_226381` completed with best mAP 0.2519508348597597 at epoch 7. The user subsequently completed a separate continuation of the old five-epoch latest state through total epoch 10, adding five epochs / 17,500 updates. Its inherited epoch-4 best remains 0.25544452083836444; latest epoch-10 mAP is 0.24465600637621113. This is four independent experiments plus one continuation branch, with no final baseline or new recipe selected. Never use the pretrained COCO category mapping for this dataset.
- Keep the implementation small and use existing framework functionality where practical.
- Fine-tune on training only. Use validation for checkpoint selection and justified hyperparameter changes.
- The group supplied root-level `evaluate_team.py` on 2026-10-20. Use it as the shared bbox scoring standard; `src/evaluate.py` delegates to its `evaluate()` rather than duplicating metric computation. Preserve the original COCO AP protocol and document compatibility fixes/extensions.
- Plan to report bounding-box COCO mAP at IoU 0.50:0.95, AP50, AP75, size-based AP, recall, and per-class AP where evaluable, along with full and condition-specific validation results.
- Preserve evaluation settings, prediction export conventions, configurations, seeds, dependency versions, and checkpoint identity so runs can be compared fairly.
- Freeze model and hyperparameters before final test evaluation. Never tune or choose a model based on test performance.
- Record genuine configurations, results, observations, and limitations in `docs/EXPERIMENT_LOG.md` after each training experiment. Keep generated artifacts in ignored `outputs/`.

## Environment Decision

The 2026-10-19 inspection found Windows 11 x64, an RTX 5070 with approximately 12 GB VRAM, driver 617.42, and standard CPython 3.13.15. The existing global Torch 2.14.0+cu130 and Torchvision 0.29.0+cu130 passed CPU/CUDA tensor and detection-operator checks, including NMS and ROIAlign.

That working pair is now independently installed in a clean local `.venv`, with NumPy 2.5.3, Pillow 12.3.0, and pycocotools 2.0.11. Global site-packages are not inherited, and the existing global packages were not changed. Isolated dependency, CPU/CUDA operator, in-memory image conversion, and synthetic COCOeval checks passed. No BDD100K images or model predictions were used for these checks.

`requirements.txt` pins direct dependencies; `requirements-lock.txt` captures all 15 resolved installed distribution versions, including packaging tools. [Environment Setup and Verification](ENVIRONMENT.md) records official compatibility evidence, installation order, interpreter usage, completed checks, and their limits. Use the project's `.venv` interpreter for subsequent work.

## Current Scope and Open Decisions

Repository initialization, isolated environment setup/verification, and the training/validation Dataset and DataLoader stage are complete. `src/dataset.py` reads only the fixed cleaned COCO `train` and `val` splits, keeps their original image/category IDs and category order, and checks categories against `class_mapping.json`. Images are original-size RGB float32 tensors in `[0, 1]`; boxes become float32 `xyxy` only in memory. Targets retain source `area` and `iscrowd`, along with int64 labels and a one-element int64 image ID. No source boxes are clipped, filtered, or rounded.

Detection collation returns image and target lists so object counts may differ within a batch. `make_dataloader` keeps the final partial batch and exposes batch size, shuffling, and worker count. `src/check_data.py` provides a small CPU-only training/validation smoke check with optional previews in ignored `outputs/data_check/`. Its sample selection and batch defaults are checking settings, not new dataset definitions or training choices. The source dataset remains unchanged. See the root README for commands and the current status for actual verification scope.

The separately authorized model-integration stage is complete. `src/model.py` loads the official COCO_V1 detection weights before replacing the head; Torch Hub's process-wide cache is set to `outputs/torch/hub/`, with weights under its `checkpoints/` directory. The exact source URL and downloaded-file SHA-256 are recorded in current status and the local check report. No additional ImageNet backbone weights are needed.

`src/check_model.py` reuses the existing Dataset and DataLoader for one two-image training-mode loss/backward check and one two-image validation inference check on CUDA. It verifies finite individual/total losses, finite gradients with a nonzero backbone/head signal, public prediction shapes/types/ranges, and coordinate restoration from internal resized boxes. Every model parameter and buffer is compared exactly before/after; no optimizer is constructed or stepped. The head remains untrained. These are integration checks, not training experiments or performance measurements. No test data is loaded and no AP is calculated.

Images remain original-size RGB float32 in `[0, 1]` until entering the detector. Historical integration checks and the first two completed runs used mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`, `min_size=(800,)`, `max_size=1333`, aspect-preserving bilinear interpolation (`align_corners=False`), and batch padding to multiples of 32. Their checked `720 x 1280` images became `749 x 1333`, padded to `768 x 1344`. Those historical results must remain associated with that preprocessing. Do not interpret weight metadata's `min_size=(1, 1)` as the detector resize setting.

The historical 640 experiment called `build_model(image_size=640)` and used `SquarePadTransform` for a fixed square canvas. Its single normalization, aspect-preserving bilinear resize, actual-content box scaling, top-left alignment and right/bottom normalized-zero padding are preserved in code and records for reproduction. Its 720 x 1280 inputs became 360 x 640 content with 280 bottom-padding pixels. These helpers are no longer active in normal training. Dataset resizing, direct stretching and duplicate normalization remain forbidden.

Current normal training passes `IMAGE_SIZE=None` to `build_model`, retaining the factory `GeneralizedRCNNTransform` and native `MultiScaleRoIAlign` without either square adapter. Mean/std remain unchanged; the short edge targets 800 with a 1333 long-edge limit, bilinear interpolation and native padding to multiples of 32. A synthetic 720 x 1280 image produces 749 x 1333 content and 768 x 1344 padded input in the pinned runtime. Unpadded content sizes drive clipping and native postprocess back to original pixel xyxy, then the adapter exports COCO xywh with original IDs. Reports/checkpoints retain actual preprocessing identity. The optional historical `SquareCanvasRoIAlign` remains available only with an explicit square size.

Main comparisons can use each detector's documented official input rule while sharing fixed splits/classes, evaluator, condition definitions and validation-based checkpoint selection. YOLO letterboxing and RT-DETRv2 direct Resize already differ despite nominal 640 targets. Record all effective input rules, training recipes and budgets; this compares configured systems, not architecture alone or equal compute budgets. The return to 800/1333 was chosen after viewing the lower 640 result and must be reported transparently. Preserve the 640 run as supplementary evidence; different five-/ten-epoch budgets mean the existing comparison is not a strict resolution-only ablation. Official defaults are a starting point, not a guarantee of the best BDD100K setting. Normalization, backbone trainability and inference thresholds remain unchanged.

Retain the pretrained factory defaults for this integration stage: FrozenBatchNorm2d, trainable backbone body stages `layer2`/`layer3`/`layer4`, inference score threshold 0.05, NMS IoU 0.5, and maximum 100 detections per image. These settings have not been tuned. The check uses seed 0, batch size 2, no shuffling, no workers, float32, and no AMP; these are checking settings rather than selected training hyperparameters, and deterministic algorithms are not enforced.

The separately authorized bounded training/checkpoint stage is also complete. `src/check_training.py` reuses the original model and loader without changing `src/check_model.py`. It performs real SGD updates, checks finite losses/gradients/parameters, verifies parameter changes and frozen-parameter preservation, saves model/optimizer/RNG/config/data-position state, then rebuilds and restores before the final update. Defaults in `configs/training_check.json` are seed 0, three two-image steps, SGD learning rate 0.001, momentum 0.9, and weight decay 0.0005. Use only the first six fixed training images in annotation order, no shuffling or workers, float32, no AMP/scheduler/augmentation. These are process-check settings, not a tuned baseline configuration.

Store all check runs under unique `outputs/training_check/<timestamp>/` directories. Save `state_dict` tensors and basic Python values, load with `weights_only=True`, and restore CPU/CUDA RNG after model and DataLoader iterator construction. Model state, SGD momentum/hyperparameters/devices, category mapping, transform settings, configuration, batch position, and RNG restoration were checked, followed by one successful continued update. This covers the current sequential single-worker check only; arbitrary shuffled/multi-worker resume and bitwise agreement with an uninterrupted trajectory have not been verified. Checkpoints contain a few real updates, not a trained or validation-selected baseline. `build_model()` still creates a fresh official-weight model with a new predictor on each call and does not load these checkpoints automatically.

The user requested a readability refactor after the initial epoch-driver implementation. The primary implementation consists of `src/train.py` and `src/evaluate.py`, alongside Dataset/model modules that were unchanged during that historical refactor. The historical 640 preparation changed the model transform/pooler while leaving Dataset unchanged; normal training now selects the native transform/pooler again. `training.py` and `evaluation.py` have been merged into the primary files; the external baseline JSON configuration has been removed. The original bounded check keeps its independent SGD constructor. Older code/experiment records below or in status describe the earlier implementation, not the current command interface.

Current settings were used for the completed default-input ten-epoch independent run and old-five-epoch continuation: `IMAGE_SIZE=None`, seed 42, train/val batch size 2, SGD LR 0.005, momentum 0.9, weight decay 0.0005, CUDA device 0 and print interval 50. Loaders use workers 0, training shuffles and retains partial batches; float32, no scheduler/warmup/AMP/augmentation. Only the input rule is restored, not an entire official training recipe. Both reached epoch 10; the independent run's best is epoch 7, while the continuation retains its inherited epoch-4 best. Exact elapsed duration is `Not measured`. A user-run command without `--resume` still creates a separate directory from cached COCO_V1 and a new 11-class head. Do not restore or migrate any old checkpoint automatically. The strict resume guard continues to reject missing legacy transform metadata and explicit 640 settings. The separately authorized, evidence-based CPU conversion described below supports only the audited five-epoch source in a new directory. All completed artifacts and saving/selection rules are preserved. The assistant must not execute or click training unless explicitly instructed to execute training. No further training recipe, final baseline, cloud resources or paid tasks are authorized.

`train_one_epoch()` visibly contains image/target transfer, zero_grad, model forward, finite-total-loss check, backward, and optimizer step. `main()` creates loaders/model/SGD, optionally restores a boundary, and repeats full-epoch training, complete validation, and saving. Support helpers are below this flow. Keep basic terminal progress and native error tracebacks. Remove detailed per-step logging, custom report lifecycles, code/data hashes, environment snapshots and strict environment matching. Generated artifacts remain under a unique `outputs/training/<timestamp>/`: latest/best checkpoints, one-row-per-epoch `history.csv`, and latest `validation.json`/`predictions.json`. JSON validation/prediction files are overwritten each epoch; their report contains the evaluated epoch. Checkpoint/history state is the recovery authority if auxiliary-file writing is interrupted.

`src/evaluate.py` handles eval/inference mode, original-ID output, in-memory xyxy-to-xywh conversion and complete coverage, then delegates scoring to root-level `evaluate_team.py`. Record all 12 summary values and per-class AP/AP50/AP75 plus GT counts, evaluator IoU/recall/area/maxDets settings and actual detector settings. Use `Not evaluable` for absent-GT/other undefined metrics, excluded from the COCO mean. Keep score/NMS/100-detection defaults with no extra score filter. Passing explicit image IDs is reserved for sampled functionality checks and marks the report as non-performance. The adapter has no separate CLI. The supplied team script scores exported COCO predictions and provides its own CLI for full validation and fixed condition subsets. Its test option is reserved for final evaluation after choices are fixed; it is not invoked by training. The retained epoch-4 checkpoint's saved predictions have now been scored for full validation and five conditions; final test remains `Not evaluated`.

Save latest atomically after a full training-and-validation epoch; update best only on improved complete-validation bbox mAP, retaining the earlier epoch on ties. Ordinary continuation reuses the checkpoint's directory via `--resume <run>/latest.pth` after increasing EPOCHS. Checkpoints contain model/SGD, epoch/global step, best mAP/epoch, settings/categories, compact history and Python/NumPy/Torch CPU/all-CUDA RNG. Settings include workers and full preprocessing identity; directly loading missing/different metadata remains rejected. Restore RNG after constructors, before the next shuffled iterator. If latest itself was best, it can reconstruct best after an interrupted best write; otherwise validate the earlier sibling best against history/settings/identity before keeping it. The format remains `bdd100k_simple_training_v1`; history, counters, best, momentum and complete RNG fields are checked rather than falling back to model-only loading. Resume expects unchanged data/code/environment/settings and workers 0, but content hashes and environment identity are not compared by the trainer. Partial epochs replay; batch/distributed/multi-worker and cross-hardware/version bitwise continuation are unsupported. Deterministic algorithms are not forced.

On 2026-10-21 the user authorized preparation, without assistant-executed training, of `outputs/training/20261021_legacy5_to_epoch10/` from `20261020_182545_580059/latest.pth` (epoch 5 / step 17,500). `src.prepare_continuation` restricts explicit conversion to the audited parent and five artifact SHA-256 fingerprints. The parent's saved validation transform fields, historical `a65cd736` train/model code and installed native Torchvision source establish the absent transform/worker fields; conversion changes only those settings and adds `continuation` / `best_source`, preserving all model, SGD/momentum, counters, history and RNG values. The user then manually completed epochs 6-10. Rows 1-5 remain inherited; five new epochs add 17,500 updates to total 35,000, without another independent initialization. No new validation score exceeded the parent's epoch-4 / step-14,000 best mAP 0.25544452083836444, whose original source path/hash remain selected. Current latest/history/report are epoch 10; the report's `epoch` identifies the evaluated model separately from its inherited `best_model`. Parent JSON files remain epoch 5. Preparation-only `continuation.json` / `checkpoint_verification.json` retain their original Prepared status and are not current completion reports. The original run did not record executed source/runtime/data hashes; metadata reconstruction and CPU state inspection do not prove exact original execution identity or bitwise CUDA trajectory. All four original runs and the completed continuation branch are preserved.

The continuation's best new epoch was 7, mAP 0.24794138977720387, below the inherited best by 0.7503131061160573 percentage points. Latest epoch 10 mAP/AP50/AP75 are 0.24465600637621113 / 0.4986412390330815 / 0.20920142467848557. Training loss decreased from epoch-5 0.8152584325985185 to epoch-10 0.7575437616668641, while validation fluctuated without sustained improvement. Report this as a validation plateau under the unchanged constant-LR 0.005 recipe, not proof of strict optimization convergence, a theoretical performance ceiling or a new model/recipe selection. No alternative recipe or final baseline has been selected. There are 31 actual full-validation cycles across the four independent experiments and five added continuation epochs, excluding duplicated inherited history.

The historical refactor passed nine synthetic tests and a bounded real-data GPU check. The user-launched one-epoch run measured full-validation mAP 0.20033579847015223. The independent five-epoch run completed 17,500 updates with mAP values 0.1834592123086974, 0.22445889409023706, 0.23896501467662432, 0.25544452083836444 and 0.23822375438048712. Its best checkpoint is epoch 4 / step 14,000 (AP50 0.5170826995660548, AP75 0.21488694482832407); original latest checkpoint and validation/prediction JSON remain epoch 5 / step 17,500. Epoch-4 detailed reports were not retained during training. A later separately authorized full-validation pass of the original epoch-4 checkpoint now supplies these details under `outputs/evaluation/20261021_143617_089705_epoch4_best/`, reproducing mAP/AP50/AP75 exactly with 69,740 predictions over all 1,000 original validation IDs. Keep this checkpoint-evaluation output separate from training-run latest JSON and historical preparation records. It changes no checkpoint, training result, model choice or recipe. See `docs/EXPERIMENT_LOG.md` for actual results and limitations.

The historical 640 preparation passed 32 synthetic tests, and the user completed ten epochs / 35,000 updates in `20261021_002448_944703`. Its epoch-4 best mAP/AP50/AP75 are 0.17773109411680846 / 0.3619035810493331 / 0.15257382817657714; latest/JSON are epoch 10 (mAP 0.17702375663177553). Epoch-4 details/predictions were not retained separately. The best is 7.7713426721555985 percentage points below the old five-epoch best. Several later epochs without a new best support a validation-plateau interpretation; they do not identify a cause or prove strict convergence. Exact start/end/duration remain unmeasured. Historical default-input restoration passed 34 synthetic tests and continuation preparation passed 41 CPU synthetic tests, with compilation and CLI help. The completed-continuation review inspected saved artifacts and CPU states without detector execution, new inference/scoring, benchmark or test access; those historical test suites were not rerun. Condition analysis is now separately recorded below and test remains `Not evaluated`. Preserve all source data, environment and artifacts; no cloud migration or report PDF edits are included.

Every user-facing chat response must use Simplified Chinese. All new or edited project-owned content must use English. Git commits and pushes require explicit user confirmation.

On 2026-10-21, authorized CPU condition analysis reused the retained epoch-4 best predictions in `outputs/evaluation/20261021_143617_089705_epoch4_best/`, scoring full validation and the five fixed supplied subsets once through the unchanged shared evaluator. New results are in `outputs/condition_evaluation/20261021_150421_745134_epoch4_best/`; no model, new inference, image decoding, training or test data was involved. Preserve standard COCO mAP and raw shared `mAP_drop_vs_clear_daytime` unchanged. The supplemental `mAP_major4` averages AP for fixed classes `person`, `car`, `traffic light`, `traffic sign`, all evaluable in all groups. Separately record signed relative change `100 * (condition - clear_daytime) / clear_daytime`, relative drop `100 * (clear_daytime - condition) / clear_daytime` and drop in percentage points `100 * (clear_daytime - condition)`; derived full-validation relative fields are undefined. Major4 signed changes are night -16.21709540725704%, dawn/dusk -5.14226721183319%, rainy -16.956311683346293% and overcast +3.21304129981854%. Overlapping subsets, class composition, sample size and unequal metric definitions limit interpretation; this is not a causal effect or cross-model ranking. COCO AR is not the teammate report's YOLO precision/recall. The teammate PDF is preserved, with no new final baseline or recipe selected.

Checkpoint-only evaluation may write new artifacts to a unique `outputs/evaluation/` directory when explicitly authorized. The epoch-4 pass reused existing native model/evaluator code with batch size 2, workers 0, seed 42 and `cuda:0`, reading only validation data. It performed zero training updates, no condition/test analysis, and preserved all 295 model-state tensors without creating gradients. The 31 training-associated complete validation cycles remain distinct from this additional checkpoint-validation pass. This does not authorize further execution or final baseline selection.

The shared evaluator preserves original `images`, `objects`, `mAP`, `AP50`, `per_class`, five condition subsets and `clear_daytime mAP - subset mAP` definition. Additive AP75/size/recall/per-class AP50/AP75 fields do not change existing metric values. Shared JSON uses null for non-evaluable metrics and excludes absent classes from its mean; the training adapter renders null as `Not evaluable`. Only model-specific inference/output adaptation remains in `src/evaluate.py`. Keep the existing model score 0.05/NMS 0.5/max 100 unchanged and recorded; the shared evaluator adds no score filter. The group must agree prediction-export rules across models. Matching a scoring script alone does not establish matching model-side filtering. Compatibility fixes isolate pycocotools input mutation, remove external runtime-path injection and use explicit UTF-8 without changing source dataset files.

Shared evaluator integration was verified with 18 synthetic tests and archived predictions for two validation images; all 12 metrics matched the previous COCOeval report within 1e-14. No training, new image inference, complete validation, real condition analysis or test evaluation was performed. Evidence is under `outputs/team_evaluator_check/20261020_152251_464791/`. Earlier experiment/check records retain their actual provisional-evaluator history.
