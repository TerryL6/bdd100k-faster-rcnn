# BDD100K Faster R-CNN Baseline

Train and evaluate Torchvision Faster R-CNN ResNet50-FPN on the supplied fixed BDD100K subset. Normal training uses Torchvision's default aspect-preserving 800/1333 input rule and native batch padding/ROI pooling. The user completed five independent experiments and one continuation branch from the old five-epoch run through epoch 10. The augmentation run's epoch-8 mAP 0.2565383097396621 is now the highest observed validation result, slightly above the original epoch-4 reference 0.25544452083836444. All runs are preserved; final baseline selection is pending. Synthetic checks and historical preparation plans are separate from measured results.

**Cleanup in progress (branch `cleanup`, 2026-11-30).** The training recipe now lives in `src/config.py`; the abandoned 640 square-canvas helpers and the legacy-resume metadata checks were removed; new runs save `best.pth` without optimizer state, keep the best epoch's report and predictions, and record all 12 COCO summary metrics per epoch; `python -m src.evaluate --checkpoint <path>` evaluates a saved checkpoint. Recorded results are unaffected. Narrative sections below that mention `IMAGE_SIZE`, square-canvas helpers, legacy resume metadata or earlier test counts describe the pre-cleanup code (Git tag `pre-cleanup`) until the documentation rewrite in a later cleanup step.

## Completed Augmentation Comparison (2026-11-08)

The user completed all ten epochs / 35,000 updates in `outputs/training/20261108_aug_flip_bc_10ep/`. Configuration matches the prepared independent initialization, augmentation and unchanged recipe. CPU checkpoint inspection confirms `best.pth` is epoch 8 / step 28,000; `latest.pth`, `validation.json` and `predictions.json` are epoch 10 / step 35,000.

| Model | Selected epoch | mAP50-95 | AP50 | AP75 |
|---|---:|---:|---:|---:|
| Original baseline reference | 4 | 0.25544452083836444 | 0.5170826995660548 | 0.21488694482832407 |
| Unaugmented independent ten-epoch run | 7 | 0.2519508348597597 | 0.5155850158288147 | 0.2030129302252958 |
| Augmentation best | 8 | 0.2565383097396621 | 0.5092643787078364 | 0.22867297271462705 |
| Augmentation latest | 10 | 0.23906873377249918 | 0.48519332201008036 | 0.2081420344137761 |

Relative to the original reference, best mAP gains only 0.1093788901297632 percentage points; AP50 loses 0.781832085821843 points and AP75 gains 1.3786027886302983 points. The best mAP is 0.45874748799023535 points above the other independent unaugmented ten-epoch run. These are small single-run comparisons, not established repeatable augmentation gains. Late validation declined despite decreasing training loss. Epoch-8 per-class/size/recall detail and predictions were not retained separately; current detailed JSON is epoch 10. Condition results remain `Not measured`, test `Not evaluated`, and training duration `Not measured`. This review reads saved artifacts only and does not run training/inference/scoring. See [Experiment Log](docs/EXPERIMENT_LOG.md).

## Historical Augmentation Preparation (2026-11-08)

Code preparation is complete; training is **Not started**. The independent experiment uses ten full epochs from cached COCO_V1 weights and a new 11-output head, without resuming an old checkpoint. The original epoch-4 baseline remains mAP50-95 0.25544452083836444. No new performance or duration has been measured.

Enable `--augmentation mild` explicitly: horizontal flip probability 0.5, followed by an independent probability 0.5 of `ColorJitter(brightness=0.1, contrast=0.1)`. Brightness and contrast factors are independently sampled from [0.9, 1.1], with random operation order. No saturation/hue change is enabled. A flip uses `x1'=W-x2, x2'=W-x1` for continuous pixel-edge boxes. Augmentation runs only on training tensors before model-internal preprocessing; validation rejects training augmentation. Source files and splits are unchanged.

The user manually executed the command below for the completed run. It was not executed by the assistant. Its output directory now exists, so this is a historical launch record:

```powershell
& .\.venv\Scripts\python.exe -m src.train --epochs 10 --augmentation mild --output-dir .\outputs\training\20261108_aug_flip_bc_10ep
```

Every epoch trains all 7,000 images (3,500 updates) and validates all 1,000 images; ten epochs mean 35,000 updates if completed. Retain native 800/1333 resize, batches 2/2, constant SGD 0.005/0.9/0.0005, seed 42, workers 0, `cuda:0`, float32 and score/NMS/max detections 0.05/0.5/100. No scheduler, warmup, AMP or crop is added. Select best by full-validation mAP50-95; this jointly tests the augmentation policy, not the separate effect of each component.

`--augmentation none` remains the default baseline path. `--output-dir` must be a nonexistent directory below this project's `outputs/training/` and cannot be combined with `--resume`. New runs save `run_config.json`; augmented checkpoints save the complete policy under `settings.augmentation`, and validation reports include `training_settings`. For a later continuation of this experiment, use `--resume <run>/latest.pth --augmentation mild --epochs <larger-total-target>`. Only the epoch target may increase. Missing/different augmentation metadata is rejected for augmented resume; baseline settings retain their historical identity without silently adding saved fields. Existing transform/category/history/best/SGD/RNG checks remain active.

Verification passed: 34 targeted CPU synthetic tests across augmentation, Dataset geometry, training/resume, continuation and model-transform modules, plus syntax and training CLI-help checks. This includes nine new tests and a ten-epoch tiny-model flow with stub validation; it is not a real detector run or a measured experiment. All 32 protected existing training-artifact/cache/contract files retained their SHA-256, sizes and modification times. See [Current Status](docs/CURRENT_STATUS.md) for scope and limits. Preparation is not authorization for assistant-executed training, real-model inference/scoring/benchmarking, test access, dependency installation/download, publication, report edits or cloud migration.

## Start Here

A [validation prediction handoff ZIP](outputs/handoff/20261107_epoch4_validation/faster_rcnn_epoch4_validation.zip) is prepared for the team's initial comparison on 2026-11-07. It includes `prediction_val.json` (an exact copy of the epoch-4 best predictions), actual inference configuration and provenance notes. The existing export remains 100 detections per image, score threshold 0.05 and NMS IoU 0.5; it has not been regenerated with a 300-box limit. All 1,000 validation IDs and 69,740 prediction rows are preserved. See the [handoff README](outputs/handoff/20261107_epoch4_validation/README.md). Preparation ran no inference/training/scoring and has not sent files externally.

The Faster R-CNN material has been inserted into a separate [LaTeX report source](outputs/latex_report_20261021_faster_rcnn/main.tex), preserving the supplied original and teammate sections. Content and numbers have been reviewed. PDF compilation/layout remains unverified because the supplied source references a missing `style.sty`; use the original complete template project for the final compilation check.

Condition analysis of the retained epoch-4 best is complete in `outputs/condition_evaluation/20261021_150421_745134_epoch4_best/`. The [readable condition summary](outputs/condition_evaluation/20261021_150421_745134_epoch4_best/condition_summary.md) and [summary CSV](outputs/condition_evaluation/20261021_150421_745134_epoch4_best/condition_summary.csv) preserve standard COCO mAP and add the fixed-four-class `mAP_major4` supplement; the [English report insert draft](outputs/condition_evaluation/20261021_150421_745134_epoch4_best/faster_rcnn_report_draft.md) is ready for review while the original PDF is unchanged. Analysis reuses the saved 69,740 predictions for full validation plus five supplied subsets, with no new inference or training. Relative to clear daytime, major4 changes are night -16.22%, dawn/dusk -5.14%, rainy -16.96% and overcast +3.21%. These overlapping groups differ in size/class distribution; the differences are descriptive and do not establish weather's causal effect. No final baseline or new training recipe is selected; test remains `Not evaluated`.

The old five-epoch run's epoch-4 best checkpoint has now completed one separately authorized full-validation pass. See the [readable validation summary](outputs/evaluation/20261021_143617_089705_epoch4_best/validation_summary.md); the same separate directory contains raw JSON/CSV, predictions and source/integrity records. The pass covered all 1,000 validation images and exported 69,740 predictions. Its mAP/AP50/AP75 exactly reproduce the original 0.25544452083836444 / 0.5170826995660548 / 0.21488694482832407. Previously missing epoch-4 per-category/size/recall details are now available in this separate directory. This is checkpoint evaluation, with zero training updates and no new baseline or recipe selection.

The user has **completed** `outputs/training/20261021_legacy5_to_epoch10/`, continuing `20261020_182545_580059/latest.pth` from epoch 5 / step 17,500 through epochs 6-10. The branch added five full epochs and 17,500 updates; its epoch-10 / step-35,000 latest state includes the parent's first five epochs, so it is not a fifth independent initialization or ten additional epochs. Each new epoch trained all 7,000 images and validated all 1,000 images. The retained best remains the parent's epoch 4 / step 14,000, mAP 0.25544452083836444. Latest `validation.json` / `predictions.json` belong to epoch 10, mAP 0.24465600637621113; they are not the best model's detailed results.

The best new epoch was 7, mAP 0.24794138977720387, below the inherited best by 0.7503131061160573 percentage points. Training loss continued to decrease while validation fluctuated without sustained improvement. This supports a validation-plateau interpretation under the unchanged constant LR 0.005; it does not establish strict optimization convergence or the model's performance ceiling. No further training recipe or final baseline is selected. Exact training duration remains `Not measured`. The continuation review inspected saved artifacts only; the assistant has not executed training.

| Setting in `src/config.py` | Current value |
|---|---:|
| `EPOCHS` (or `--epochs`) | 10 |
| Resize / padding | Short edge target 800, long edge limit 1333; batch padding to multiples of 32 |
| `BATCH_SIZE` / `VAL_BATCH_SIZE` | 2 / 2 |
| `LEARNING_RATE` | 0.005 |
| `MOMENTUM` | 0.9 |
| `WEIGHT_DECAY` | 0.0005 |
| `SEED` | 42 |
| `DEVICE` | `cuda:0` |
| `num_workers` | 0 |
| `PRINT_EVERY` | 50 batches |

These remain provisional settings, not a selected final baseline. Ten epochs are an observation window, not a convergence claim. Only the input rule is restored; this does not adopt an entire official training recipe. SGD remains constant-LR/float32 with no scheduler/warmup/AMP/augmentation and zero workers. The official weights must already be cached under `outputs/torch/hub/checkpoints/`; the trainer refuses to start if they are missing. All four experiments remain separate and preserved. Exact historical durations are `Not measured` because the trainer does not log them.

The input decision was made after inspecting the lower 640 result. Main comparisons may retain each detector's documented official input rule while sharing data, classes, evaluator and checkpoint-selection rules. This compares configured detection systems, not architecture alone or equal compute budgets. The 640 run remains a supplementary result. Its ten-epoch budget differs from the old five-epoch budget, so their best-score gap is not a strict resolution-only ablation. Official defaults are a justified starting point, not a guarantee of the best BDD100K score.

## Completed Experiments

The first two, fourth and fifth independent runs used aspect-preserving short-edge target 800, long-edge limit 1333 and batch padding to multiples of 32. The third used aspect-preserving resize and right/bottom padding to a fixed 640 x 640 canvas. The fifth adds the recorded train-only mild augmentation policy.

| Run under `outputs/training/` | Completed epochs / updates | Best validation mAP | Best / latest epoch |
|---|---:|---:|---:|
| `20261020_155352_056862` | 1 / 3,500 | 0.20033579847015223 | 1 / 1 |
| `20261020_182545_580059` | 5 / 17,500 | 0.25544452083836444 | 4 / 5 |
| `20261021_002448_944703` | 10 / 35,000 | 0.17773109411680846 | 4 / 10 |
| `20261021_022856_226381` | 10 / 35,000 | 0.2519508348597597 | 7 / 10 |
| `20261021_legacy5_to_epoch10` (continuation) | 10 / 35,000 total; 5 / 17,500 new | 0.25544452083836444 (inherited) | 4 / 10 |
| `20261108_aug_flip_bc_10ep` | 10 / 35,000 | 0.2565383097396621 | 8 / 10 |

The continuation row inherits the five-epoch parent's first five history rows and best checkpoint; it is not another independent experiment. Across the five independent runs and five newly continued epochs, 41 training-associated complete validation cycles were executed, without counting inherited history twice. The separately authorized epoch-4 checkpoint evaluation remains an additional validation pass.

Five-epoch best: `best.pth` is epoch 4 / step 14,000, AP50 0.5170826995660548 and AP75 0.21488694482832407. The original training directory's `latest.pth`, `validation.json` and `predictions.json` remain epoch 5 / step 17,500, mAP 0.23822375438048712. Those latest files must not be presented as best-model output. Intermediate detailed reports were overwritten during training; the separate epoch-4 evaluation above now supplies new per-class/size/recall results and predictions without replacing original files. See [Experiment Log](docs/EXPERIMENT_LOG.md) for every epoch and the new validation pass.

Ten-epoch 640 best: `best.pth` is epoch 4 / step 14,000, mAP 0.17773109411680846, AP50 0.3619035810493331 and AP75 0.15257382817657714. Latest checkpoint and JSON files are epoch 10 / step 35,000, mAP 0.17702375663177553; the prediction file contains 64,422 detections over all 1,000 validation IDs. Its epoch-4 detailed metrics/predictions were not retained separately. The best-score difference from the old five-epoch run is -7.7713426721555985 percentage points. Training loss kept decreasing and the last two validation scores increased; sufficient convergence and a causal explanation are unverified. Saved artifacts were inspected without running training, inference or scoring again.

Restored-input ten-epoch best: `best.pth` is epoch 7 / step 24,500, mAP 0.2519508348597597, AP50 0.5155850158288147 and AP75 0.2030129302252958. Latest checkpoint and JSON files are epoch 10 / step 35,000, mAP 0.24015201202561187; predictions contain 61,137 detections over all 1,000 original validation IDs. Epoch-7 detailed metrics/predictions were not retained separately. The best is 0.34936859786047214 percentage points below the old five-epoch best. Later validation fluctuated while training loss decreased; simply extending this unchanged constant learning rate has not shown sustained validation improvement. The gap's cause and statistical significance are not established. No new training setting or final baseline was selected during this artifact review.

Completed old-five-epoch continuation: epoch-6-to-10 mAP values are 0.24640704578621095, 0.24794138977720387, 0.24324549105981796, 0.22546045840518608 and 0.24465600637621113. Its inherited `best.pth` is still epoch 4 / step 14,000, AP50 0.5170826995660548 and AP75 0.21488694482832407, with the parent source/hash preserved. The branch's latest checkpoint/report are epoch 10 / step 35,000, AP50 0.4986412390330815 and AP75 0.20920142467848557; 60,067 predictions cover all 1,000 original validation IDs. Training loss fell from the parent's epoch-5 0.8152584325985185 to epoch-10 0.7575437616668641. No new epoch exceeded the inherited best. The completed continuation details and bounded interpretation are in [Experiment Log](docs/EXPERIMENT_LOG.md).

## Read the Code

Training and model inference use the following modules, with scoring delegated to the supplied team script:

| File | Responsibility |
|---|---|
| [src/dataset.py](src/dataset.py) | Read the fixed train/val COCO data; detection collation and DataLoader |
| [src/augmentation.py](src/augmentation.py) | Training-only synchronized horizontal flips and mild brightness/contrast policy |
| [src/config.py](src/config.py) | Paths and the training recipe: epochs, batch sizes, SGD values, seed and device |
| [src/model.py](src/model.py) | Official COCO_V1 weights, new 11-class head and the recorded model settings; Torchvision's default preprocessing |
| [src/train.py](src/train.py) | Command-line options, `train_one_epoch()`, the epoch loop, resume and small save helpers |
| [src/evaluate.py](src/evaluate.py) | Validation inference and original-ID prediction export; delegates scoring to the team script |
| [evaluate_team.py](evaluate_team.py) | Shared COCO bbox scoring and fixed validation-condition evaluation |

In `train_one_epoch()`, read the batch loop: move images/targets to the GPU, clear gradients, call `model(images, targets)`, sum the four losses, call `backward()`, and call `optimizer.step()`. `model.train()` selects training behavior; it does not update weights. The detector computes classification, box-regression, RPN objectness, and RPN box-regression losses internally.

In `main()`, read the three numbered sections: create loaders, create the model/SGD, then repeat training -> validation -> checkpoint saving. Small RNG/checkpoint/CSV helpers are below this flow. There is no external training config, per-batch log file, environment snapshot, source/data hashing, or report status machine. Non-finite total loss stops with the epoch/batch position; ordinary Python/PyTorch errors keep their traceback. Terminal progress prints periodically and each epoch prints mean loss and validation metrics.

## Results and Resume

A new run uses `outputs/training/<timestamp>/`:

- `latest.pth`: last completed training-and-validation epoch.
- `best.pth`: highest complete-validation bbox mAP; earlier epochs win ties. Runs created after the cleanup store model weights and run metadata here, without optimizer/RNG state.
- `run_config.json`: effective settings, target epochs and any resume source.
- `history.csv`: one row per epoch with individual/total mean losses, LR, global step, mAP/AP50/AP75 and, for runs created after the cleanup, the other nine COCO summary metrics (size AP and recall). Loss means are image-weighted batch means.
- `best_validation.json` and `best_predictions.json` (runs created after the cleanup): the report and predictions of the best epoch, written whenever `best.pth` improves.
- `validation.json` and `predictions.json`: latest validation report and COCO predictions, overwritten after each completed validation. The report contains the epoch, all 12 COCO summary metrics, per-category AP/AP50/AP75 and counts, evaluator settings and model transforms/inference settings.

To continue a run created after the cleanup, keep `src/config.py` and `--augmentation` unchanged and pass a larger total `--epochs`:

```powershell
& .\.venv\Scripts\python.exe -m src.train --resume outputs/training/<run>/latest.pth --epochs 12
```

Continuation stays in the checkpoint's directory. The explicitly prepared old-five-epoch branch uses its new directory and never writes into the parent. Checkpoints store model/SGD state, completed epoch/global step, best mAP/epoch, training settings, categories, compact epoch history, and Python/NumPy/Torch CPU/CUDA RNG. RNG is restored before constructing the next shuffled iterator. Latest is saved atomically before best; if that boundary was itself best, resume can rebuild best from latest. Otherwise the run's existing `best.pth` must still be present.

Resume requires the checkpoint's recorded settings (recipe, workers, augmentation policy and model preprocessing/inference settings) to equal the current ones. Checkpoints written before the cleanup use the older settings format and cannot be resumed by the cleaned trainer; all of those runs are complete. The one-time `src.prepare_continuation` tool (removed in the 2026-11-30 cleanup; available at Git tag `pre-cleanup`) was an explicit, separate CPU-only conversion restricted to the audited five-epoch source and its five artifact SHA-256 fingerprints. Saved epoch-5 transform fields and historical source/installed Torchvision established only the missing `settings.transform` and `settings.num_workers`; the original model, optimizer, history, counters and RNG values were preserved. No automatic migration or global validation bypass was added.

At preparation time the branch contained inherited epoch-5 `latest.pth`, epoch-4 `best.pth`, five-row `history.csv`, `continuation.json` and `checkpoint_verification.json`. The last two remain historical preparation records; their Prepared status does not describe the now-completed training. Current latest/history/report show epoch 10 / step 35,000 / ten history rows, with new validation/prediction JSON from epoch 10. The unchanged inherited best still identifies the parent's `best.pth` and hash because no new complete-validation mAP exceeded 0.25544452083836444. Both checkpoints retain `continuation` and `best_source`; validation `epoch` identifies the actual evaluated model independently of `best_model`. Parent JSON files remain epoch 5. The separately stored epoch-4 validation pass supplies best-model details without changing either training directory.

Resume requires unchanged data/settings and workers 0. An incomplete epoch is replayed; the first epoch has no recovery point until validation completes. Batch-level/distributed/multi-worker resume and bitwise agreement across hardware/versions are unsupported. The original run did not record executed source/runtime/data hashes; evidenced metadata reconstruction cannot prove exact execution identity or bitwise CUDA trajectory. The trainer does not compare environment or data hashes, and deterministic algorithms are not forced.

## Evaluate a Saved Checkpoint

```powershell
& .\.venv\Scripts\python.exe -m src.evaluate --checkpoint outputs/training/<run>/best.pth --subsets
```

This runs the full validation split once and writes a new `outputs/evaluation/<time>_<run>_<file>/` directory: `validation.json` (all metrics, per-class AP, settings, and the checkpoint path, SHA-256 and epoch) and `predictions.json`. `--subsets` adds `conditions.json` / `conditions.csv` for full validation and the five condition subsets, including `mAP_major4` (mean AP of person, car, traffic light, traffic sign) and its signed change from clear daytime. It reads the weights of any completed default-input run, but refuses the historical 640 run, whose input rule needs the code at Git tag `pre-cleanup`. The test split is not available here; it stays reserved until the final model is fixed.

## Dataset and Evaluation Rules

Use the supplied `data/bdd100k_subset_10k/README.md`, `class_mapping.json`, cleaned `annotations/train.json` / `val.json`, and matching original images. Splits are fixed: 7,000 train, 1,000 validation, 2,000 reserved test. Dataset files are never rewritten or repartitioned. `bike` and `motor` keep their supplied names; foreground category IDs are 1-10 and background is 0.

Dataset images remain original-size RGB float32 tensors in `[0, 1]`, with original pixel xyxy target boxes. Both training and validation use the same model-internal preprocessing:

1. Normalize once with mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
2. Use native aspect-preserving bilinear resize: short edge target 800, long edge limit 1333, `align_corners=False`, `recompute_scale_factor=True`. Actual integer content dimensions determine box scaling. There is no direct stretching or Dataset resize.
3. Use native batch padding to multiples of 32, with content top-left aligned and right/bottom fill value 0 in normalized space. There is no fixed square canvas. A synthetic 720 x 1280 input produces 749 x 1333 content padded to 768 x 1344 in the pinned runtime.
4. Retain native `MultiScaleRoIAlign`, clipping and prediction postprocess. Predictions return to original pixel xyxy before COCO xywh export with original image/category IDs. Left/top box offsets remain zero.

All changes are in memory; source images/annotations remain untouched. Reports and checkpoints record the actual transform identity. Training keeps the factory transform and pooler. The square-canvas helpers used only by the historical 640 experiment were removed in the 2026-11-30 cleanup and remain available at Git tag `pre-cleanup`. Backbone freezing, normalization and inference thresholds are unchanged.

Teammates' nominal 640 settings do not require Faster R-CNN to use the same target. YOLO letterboxing and RT-DETRv2 direct Resize already differ. Record each model's effective input rule, training recipe and budget alongside results; a common target size alone would not ensure identical information or compute budgets.

Validation uses `eval()` and `torch.inference_mode()`, preserves original image/category IDs, and converts predicted boxes from original-pixel xyxy to COCO xywh only in memory. All scores are computed by the supplied `evaluate_team.py`, using standard category-aware COCOeval: bbox IoUs 0.50:0.05:0.95, 101 recall points, maxDets `[1, 10, 100]`, default all/small/medium/large areas, metric scale 0-1. Model defaults remain score threshold 0.05, NMS 0.5 and 100 detections/image, with no additional score filter. Empty predictions are supported. Missing-GT categories, including validation's railway `train`, use `Not evaluable` and are excluded from the COCO mean. Full validation coverage is required by default; explicit sampled evaluation is marked as a functionality check.

The team script preserves its original mAP/AP50/per-class AP calculation and adds AP75, size/recall and per-class AP50/AP75. Undefined values are JSON `null` in its output, meaning `Not evaluable`; the training report renders them as that string. Its fixed condition subsets are clear_daytime, night, dawn_dusk, rainy and overcast. Differences are `clear_daytime mAP - subset mAP`, descriptive comparisons rather than causal effects.

For a completed run's exported predictions, the team's CLI can score full validation and the five fixed subsets without loading images or running the detector again:

```powershell
& .\.venv\Scripts\python.exe evaluate_team.py --root data/bdd100k_subset_10k --predictions outputs/training/<run>/predictions.json --split val --output outputs/training/<run>/team_validation.json
```

The shared full-validation/condition scoring has now run once on the separately exported epoch-4 best predictions, scoring all validation and five fixed subsets on CPU. Earlier per-epoch validation and latest JSON identities remain unchanged. The trainer's `predictions.json` belongs to the latest evaluated epoch, as identified in `validation.json`, and is not necessarily from `best.pth`. The shared evaluator applies no extra confidence filter or box clipping; model-side export rules still need group agreement. Current Faster R-CNN thresholds remain unchanged.

The supplemental `mAP_major4` is the mean AP of exactly `person`, `car`, `traffic light` and `traffic sign`, all present in every scored group. Standard COCO mAP remains the primary recorded metric. Signed relative change is `100 * (condition - clear_daytime) / clear_daytime`; positive means improvement. Separately named relative drop reverses that numerator, while drop in percentage points is `100 * (clear_daytime - condition)`. Shared `mAP_drop_vs_clear_daytime` remains its original 0-1 absolute difference. `val_all` has no derived relative comparison. COCO AR must not be relabeled as the teammate report's YOLO precision/recall.

The shared script includes a test option for future final evaluation, but training never invokes it. Test data must remain unused for selection/tuning until model and parameters are fixed. Validation condition scoring is complete; test remains `Not evaluated`. The condition chart plots saved scores, with no image-level prediction visualization generated.

## Development Checks and Records

The early development checks (`src/check_data.py`, `src/check_model.py`, `src/check_training.py`, `configs/training_check.json`) and the one-time `src/prepare_continuation.py` with its tests were removed in the 2026-11-30 cleanup; they remain available at Git tag `pre-cleanup`. Normal training never depended on them, and their earlier local artifacts under `outputs/` are unchanged. After cleanup step 3, 32 synthetic tests in five modules (`test_data`, `test_model`, `test_train`, `test_evaluate`, `test_evaluate_team`) pass with the existing environment:

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The historical 640 preparation passed 32 synthetic tests; default-input restoration passed 34. Both subsequent user-run experiments are recorded above, and their documentation-only artifact review did not rerun that historical suite. The historical continuation preparation passed **41 synthetic CPU tests** with CUDA hidden, compilation of `src` / `tests` and both CLI help commands. Independent CPU `weights_only=True` disk roundtrips preserved every original checkpoint key/state value except the two evidenced settings additions and new lineage fields: each checkpoint retained 295 finite model tensors, 72 finite nonzero momentum buffers and all four RNG families including one saved CUDA state. All twenty original artifacts across the four completed experiments retained identical SHA-256, sizes and modification times. Train/val annotations and mapping confirm 7,000 / 1,000 images and unchanged categories; no source image was decoded and no new dataset hash audit is claimed. Cached official weights exist (167,502,836 bytes) but were not loaded or downloaded. No real Faster R-CNN was constructed/trained/inferred, no real-data scoring/benchmark/test access occurred, and CUDA restoration/bitwise trajectory was not executed.

See [Current Status](docs/CURRENT_STATUS.md), [Experiment Log](docs/EXPERIMENT_LOG.md), [Project Context](docs/PROJECT_CONTEXT.md), [Environment](docs/ENVIRONMENT.md), and [AGENTS.md](AGENTS.md). Reuse the environment; no dependency installation is needed.

The completed-continuation review reads saved CSV/JSON and CPU checkpoint state only. Latest/best history, counters, settings, momentum, lineage and best consistency passed inspection; all five parent artifact hashes still match the preparation manifest and the branch's inherited best hash still matches its prepared copy. No detector, inference, scoring, benchmark or test access was run, and the historical 41-test suite was not rerun for documentation changes.

The subsequent epoch-4 validation used the existing model/evaluator on `cuda:0`, batch size 2, workers 0 and seed 42, with unchanged native 800/1333 preprocessing and thresholds. It executed exactly one val pass, no training/condition/test evaluation. All 295 model-state tensors stayed unchanged and no parameter gradients were created. Preservation checks passed for 1,037 protected source/artifact/cache/validation files. The existing project source/tests were unchanged and the historical test suite was not rerun. The measured 48.30145260000427 seconds belongs only to this new evaluation, not historical training duration.

`data/`, `outputs/`, `.venv/`, weights, checkpoints and caches are ignored and must stay untracked. Every commit and push requires explicit user confirmation.
