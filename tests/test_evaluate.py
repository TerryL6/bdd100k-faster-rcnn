"""Check prediction export and scoring with a synthetic detector and in-memory COCO data."""

import copy
import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

import torch
from pycocotools.coco import COCO

from evaluate_team import evaluate as team_evaluate
from src.evaluate import NOT_EVALUABLE, evaluate, score

GROUND_TRUTH = {
    "images": [{"id": 9001, "width": 100, "height": 80}, {"id": 9002, "width": 100, "height": 80}],
    "categories": [{"id": 1, "name": "person"}, {"id": 6, "name": "train"}],
    "annotations": [{"id": 1, "image_id": 9001, "category_id": 1,
                     "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0}],
}
PERFECT = {"image_id": 9001, "category_id": 1, "bbox": [10.0, 10.0, 20.0, 20.0], "score": 0.9}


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


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        coco = COCO()
        coco.dataset = copy.deepcopy(GROUND_TRUTH)
        with redirect_stdout(io.StringIO()):
            coco.createIndex()
        self.dataset = SimpleNamespace(split="val", coco=coco, image_ids=[9001, 9002])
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


if __name__ == "__main__":
    unittest.main()
