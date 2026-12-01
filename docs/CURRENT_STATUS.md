# Current Status

Last updated: 2026-11-30.

## Code

- The 2026-11-30 cleanup is complete and published: at the user's request, `main` was fast-forwarded from `ef67fc63` to `aadd4f2e` and pushed to `origin/main`. Commits: `bfd6ce96` removed obsolete checks and the one-time continuation tool; `940269b9` simplified model, training and evaluation code; `6594bf54` kept best-epoch results and added the checkpoint evaluation command; `22c1e281` condensed the documentation; `aadd4f2e` recorded the `outputs/` cleanup and moved the shared-evaluator tests' temporary files to the system temp directory.
- The pre-cleanup code remains in the history at `ef67fc63` (local tag `pre-cleanup`); any cleanup commit can be undone with `git revert`. Further commits and pushes still need explicit confirmation.
- Verification of the cleaned code: 32 synthetic CPU tests pass. With identical synthetic stubs, the pre-cleanup and cleaned trainers produced bitwise-identical weights, SGD state, RNG state, history and best selection, with and without augmentation. Rescoring the saved run 2 epoch-4 predictions reproduced the earlier metrics and condition analysis exactly. A GPU re-evaluation of run 2's epoch-4 `best.pth` with the new command reproduced every metric, and its `predictions.json` was byte-identical to the October file; see [Experiment Log](EXPERIMENT_LOG.md#checkpoint-evaluations).

## Results So Far

- Six training runs are complete; see the [Experiment Log](EXPERIMENT_LOG.md#summary). The two strongest validation results are run 6 (augmentation) epoch 8, mAP 0.2565383097396621 (AP50 0.5092643787078364, AP75 0.22867297271462705), and the run 2 reference epoch 4, mAP 0.25544452083836444 (AP50 0.5170826995660548, AP75 0.21488694482832407). The gap is small, the AP50/AP75 changes point in different directions, and each setting ran once, so augmentation has not shown a stable benefit.
- Under the constant learning rate, validation mAP plateaus after roughly four to eight epochs while training loss keeps falling.
- Condition analysis exists for the run 2 reference only. Relative to clear daytime, `mAP_major4` changes by -16.22% at night, -16.96% in rain, -5.14% at dawn/dusk and +3.21% when overcast. Small objects remain weak (AP small 0.10212307453157807 versus AP large 0.4520452156300116).
- The final test evaluation is `Not evaluated`.

## Open Decisions and Next Steps

1. Choose the final Faster R-CNN model on validation: run 2 epoch 4 or run 6 epoch 8. Not decided.
2. If run 6 stays a candidate, measure its epoch-8 details and conditions, currently `Not measured`: `python -m src.evaluate --checkpoint outputs/training/20261108_aug_flip_bc_10ep/best.pth --subsets`.
3. After the model is fixed, evaluate the test split once. This needs deliberately adding test support, which the code refuses for now.
4. Agree with the group on prediction export rules (this model: at most 100 detections, score at least 0.05; RT-DETR: top 300, no score filter).
5. Recipe changes such as a learning-rate schedule were considered but neither selected nor implemented.

## Known Limitations

- One seed per setting; no confidence intervals for the Faster R-CNN results.
- Training durations and peak memory were not logged: `Not measured`.
- Training overwrote the best-epoch details of runs 3 (epoch 4), 4 (epoch 7) and 6 (epoch 8). Runs 4 and 6 can be re-evaluated from `best.pth` with the new command; run 3 needs the code at tag `pre-cleanup`. Run 2 epoch 4 has already been re-evaluated.
- Checkpoints from before the cleanup cannot be resumed by the cleaned trainer; all of those runs are complete.
- Deterministic algorithms are not enforced. Exact resume was verified only on CPU with synthetic data and zero workers.
- The trainer does not record executed source, runtime or data hashes.

## Local Artifacts Outside Git

- `outputs/training/`: the six run directories (checkpoints, history, latest reports and predictions).
- `outputs/evaluation/` and `outputs/condition_evaluation/`: the checkpoint evaluations and condition analysis listed in the Experiment Log.
- `outputs/handoff/20261107_epoch4_validation/`: run 2 epoch-4 validation predictions packaged for the team; the assistant did not send them.
- `outputs/latex_report_20261021_faster_rcnn/main.tex`: Faster R-CNN text inserted into a supplied LaTeX report source. Compilation is not verified because the supplied project lacks `style.sty`.
- `outputs/torch/hub/`: the cached official weights.
- The ten development-check directories (`data_check`, `model_check`, `training_check`, `training_check_integrity`, `training_functional_check`, `epoch_implementation_check`, `simplification_check`, `team_evaluator_check`, `preparation`, `pdf_review`; about 2.26 GB) were moved to the Windows Recycle Bin on 2026-11-30 at the user's request. Their measured values are in the [Experiment Log appendix](EXPERIMENT_LOG.md#appendix-development-checks); they can be restored until the Recycle Bin is emptied.
