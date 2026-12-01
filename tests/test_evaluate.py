"""Check prediction export, scoring and the checkpoint command with synthetic stand-ins."""

import copy
import csv
import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from pycocotools.coco import COCO

import src.evaluate as evaluation
from evaluate_team import evaluate as team_evaluate
from src.evaluate import NOT_EVALUABLE, check_input_rule, evaluate, score, score_conditions

GROUND_TRUTH = {
    "images": [{"id": 9001, "width": 100, "height": 80}, {"id": 9002, "width": 100, "height": 80}],
    "categories": [{"id": 1, "name": "person"}, {"id": 6, "name": "train"}],
    "annotations": [{"id": 1, "image_id": 9001, "category_id": 1,
                     "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0}],
}
PERFECT = {"image_id": 9001, "category_id": 1, "bbox": [10.0, 10.0, 20.0, 20.0], "score": 0.9}
NAMES = ("person", "rider", "car", "truck", "bus", "train", "motor", "bike",
         "traffic light", "traffic sign")


class SyntheticDetector(torch.nn.Module):
    """Return one xyxy person box per image, and only in eval() plus inference mode."""

    transform = SimpleNamespace(min_size=(800,), max_size=1333, image_mean=[0.485, 0.456, 0.406],
                                image_std=[0.229, 0.224, 0.225])
    roi_heads = SimpleNamespace(score_thresh=0.05, nms_thresh=0.5, detections_per_img=100,
                                box_predictor=SimpleNamespace(cls_score=SimpleNamespace(out_features=11)))

    def forward(self, images):
        if self.training or not torch.is_inference_mode_enabled():
            raise AssertionError("Inference must use eval() and inference_mode().")
        return [{"boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0]]), "labels": torch.tensor([1]),
                 "scores": torch.tensor([0.9])} for _ in images]


class SyntheticValidation(torch.utils.data.Dataset):
    """Stand-in for the validation BDD100KDataset: two blank images with original IDs."""

    split = "val"

    def __init__(self, data_root=None, split="val"):
        self.coco = COCO()
        self.coco.dataset = copy.deepcopy(GROUND_TRUTH)
        with redirect_stdout(io.StringIO()):
            self.coco.createIndex()
        self.image_ids = [9001, 9002]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        return torch.zeros((3, 80, 100)), {"image_id": torch.tensor([self.image_ids[index]])}


def condition_annotations():
    """One box per frequent class in each image: person, car, traffic light, traffic sign."""
    rows = []
    for image_id in (9001, 9002):
        for slot, category_id in enumerate((1, 3, 9, 10)):
            rows.append({"id": len(rows) + 1, "image_id": image_id, "category_id": category_id,
                         "bbox": [5 + 20 * slot, 10, 15, 15], "area": 225, "iscrowd": 0})
    return rows


def write_condition_root(root):
    """Write val.json and the five subsets: 9001 is clear daytime, 9002 is night."""
    annotations = condition_annotations()
    images = {9001: {"id": 9001, "width": 100, "height": 80}, 9002: {"id": 9002, "width": 100, "height": 80}}
    categories = [{"id": index + 1, "name": name} for index, name in enumerate(NAMES)]
    groups = {"val": (9001, 9002), "subsets/val_clear_daytime": (9001,), "subsets/val_night": (9002,),
              "subsets/val_dawn_dusk": (9001,), "subsets/val_rainy": (9002,),
              "subsets/val_overcast": (9001, 9002)}
    (root / "annotations" / "subsets").mkdir(parents=True)
    for name, ids in groups.items():
        coco = {"images": [images[image_id] for image_id in ids], "categories": categories,
                "annotations": [row for row in annotations if row["image_id"] in ids]}
        (root / "annotations" / f"{name}.json").write_text(json.dumps(coco), encoding="utf-8")


class ScoreTests(unittest.TestCase):
    def test_perfect_prediction_scores_one_and_absent_class_is_not_evaluable(self):
        predictions = [dict(PERFECT)]
        report = score(GROUND_TRUTH, predictions)
        self.assertAlmostEqual(report["metrics"]["bbox_mAP"], 1.0)
        self.assertEqual(len(report["metrics"]), 12)
        absent = report["per_category"][1]
        self.assertEqual((absent["name"], absent["ground_truth_objects"]), ("train", 0))
        self.assertEqual([absent[key] for key in ("AP", "AP50", "AP75")], [NOT_EVALUABLE] * 3)
        self.assertEqual(predictions, [PERFECT])
        json.dumps(report, allow_nan=False)

    def test_metrics_come_unchanged_from_the_shared_evaluator(self):
        predictions = [{**PERFECT, "bbox": [10.0, 10.0, 200.0, 20.0]}]
        direct = team_evaluate(GROUND_TRUTH, predictions)
        report = score(GROUND_TRUTH, predictions)
        for name, key in (("bbox_mAP", "mAP"), ("bbox_AP50", "AP50"), ("bbox_AR_max100", "AR100")):
            self.assertEqual(report["metrics"][name], direct[key])
        self.assertIsNone(direct["AP_medium"])  # No medium-sized ground truth.
        self.assertEqual(report["metrics"]["bbox_AP_medium"], NOT_EVALUABLE)

    def test_empty_predictions_score_zero_and_images_without_objects_are_not_evaluable(self):
        self.assertEqual(score(GROUND_TRUTH, [])["metrics"]["bbox_mAP"], 0.0)
        no_objects = {**GROUND_TRUTH, "images": GROUND_TRUTH["images"][1:], "annotations": []}
        self.assertEqual(set(score(no_objects, [])["metrics"].values()), {NOT_EVALUABLE})

    def test_conditions_report_major4_and_change_against_clear_daytime(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        write_condition_root(root)
        # Perfect boxes everywhere except the night image's traffic light and traffic sign.
        predictions = [{"image_id": row["image_id"], "category_id": row["category_id"],
                        "bbox": row["bbox"], "score": 0.9}
                       for row in condition_annotations() if row["image_id"] == 9001 or row["category_id"] in (1, 3)]
        raw, rows = score_conditions(predictions, root)
        summary = {row["subset"]: row for row in rows}
        self.assertEqual(list(summary), ["val_all", "val_clear_daytime", "val_night",
                                         "val_dawn_dusk", "val_rainy", "val_overcast"])
        # COCOeval adds np.spacing(1) to precision denominators, so perfect AP is 1 - 2e-16.
        self.assertAlmostEqual(summary["val_clear_daytime"]["mAP_major4"], 1.0, places=12)
        self.assertAlmostEqual(summary["val_night"]["mAP_major4"], 0.5, places=12)
        self.assertAlmostEqual(summary["val_night"]["major4_change_vs_clear_pct"], -50.0, places=9)
        self.assertEqual(summary["val_clear_daytime"]["major4_change_vs_clear_pct"], 0.0)
        self.assertIsNone(summary["val_all"]["major4_change_vs_clear_pct"])
        self.assertEqual(raw["results"]["val_night"]["images"], 1)
        json.dumps({**raw, "summary": rows}, allow_nan=False)


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.dataset = SyntheticValidation()
        self.image = torch.zeros((3, 80, 100))
        self.targets = [{"image_id": torch.tensor([9001])}, {"image_id": torch.tensor([9002])}]

    def test_exports_original_ids_and_coco_xywh_then_restores_training_mode(self):
        model = SyntheticDetector()  # A new module starts in training mode.
        report, predictions = evaluate(model, [([self.image, self.image], self.targets)], self.dataset, "cpu")
        self.assertTrue(model.training)
        self.assertEqual([(row["image_id"], row["category_id"], row["bbox"]) for row in predictions],
                         [(9001, 1, [10.0, 10.0, 20.0, 20.0]), (9002, 1, [10.0, 10.0, 20.0, 20.0])])
        self.assertEqual((report["split"], report["image_count"], report["prediction_count"]), ("val", 2, 2))
        self.assertEqual(report["settings"]["model"]["score_threshold"], 0.05)
        json.dumps(report, allow_nan=False)

    def test_requires_every_image_exactly_once(self):
        model = SyntheticDetector()
        first = self.targets[0]
        for loader in ([([self.image], [first])], [([self.image, self.image], [first, first])]):
            with self.subTest(images=len(loader[0][0])), self.assertRaisesRegex(ValueError, "exactly once"):
                evaluate(model, loader, self.dataset, "cpu")
            self.assertTrue(model.training)

    def test_input_rule_accepts_default_checkpoints_and_refuses_the_640_canvas(self):
        model = SyntheticDetector()
        for settings in ({"seed": 42},  # The two oldest runs recorded no transform; they used 800/1333.
                         {"transform": {"min_size": [800], "max_size": 1333, "resize_policy": "torchvision_default"}},
                         {"model": {"min_size": [800], "max_size": 1333}}):
            check_input_rule({"settings": settings}, model)
        square = {"transform": {"min_size": [640], "max_size": 640, "resize_policy": "aspect_ratio_square_pad"}}
        with self.assertRaisesRegex(ValueError, "pre-cleanup"):
            check_input_rule({"settings": square}, model)


class CommandLineTests(unittest.TestCase):
    """Run src.evaluate.main() with a synthetic detector, dataset and condition files."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.outputs = self.root / "outputs"
        (self.outputs / "training" / "run").mkdir(parents=True)
        weights = self.root / "weights.pth"
        weights.write_bytes(b"Presence check only; never loaded.")
        write_condition_root(self.root / "data")
        self.checkpoint = self.outputs / "training" / "run" / "best.pth"
        torch.save({"epoch": 3, "global_step": 9, "model_state_dict": {},
                    "settings": {"model": {"min_size": [800], "max_size": 1333}}}, self.checkpoint)
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name, value in (("OUTPUT_ROOT", self.outputs), ("WEIGHTS_FILE", weights), ("DEVICE", "cpu"),
                            ("DATA_ROOT", self.root / "data"), ("BDD100KDataset", SyntheticValidation)):
            stack.enter_context(patch.object(evaluation, name, value))
        stack.enter_context(patch.object(evaluation, "build_model", side_effect=lambda **kwargs: SyntheticDetector()))

    def test_writes_report_predictions_and_condition_summary(self):
        output = self.outputs / "evaluation" / "check"
        with redirect_stdout(io.StringIO()):
            evaluation.main(["--checkpoint", str(self.checkpoint), "--output-dir", str(output), "--subsets"])
        report = json.loads((output / "validation.json").read_text(encoding="utf-8"))
        self.assertEqual((report["checkpoint"]["epoch"], report["image_count"]), (3, 2))
        self.assertEqual(len(report["checkpoint"]["sha256"]), 64)
        self.assertEqual(len(json.loads((output / "predictions.json").read_text(encoding="utf-8"))), 2)
        with (output / "conditions.csv").open(encoding="utf-8") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 6)

    def test_rejects_missing_checkpoints_and_bad_output_directories(self):
        existing = self.outputs / "evaluation" / "existing"
        existing.mkdir(parents=True)
        cases = (["--checkpoint", str(self.root / "missing.pth")],
                 ["--checkpoint", str(self.checkpoint), "--output-dir", str(existing)],
                 ["--checkpoint", str(self.checkpoint), "--output-dir", str(self.root / "elsewhere")])
        for argv in cases:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                evaluation.main(argv)


if __name__ == "__main__":
    unittest.main()
