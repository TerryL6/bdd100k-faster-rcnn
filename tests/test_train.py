"""Check the training loop, checkpoints and resume with tiny synthetic stand-ins."""

import csv
import io
import json
import random
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import Dataset

from src import train
from src.augmentation import TrainingAugmentation
from src.dataset import make_dataloader
from src.evaluate import METRICS


class SyntheticDataset(Dataset):
    """Stand-in for BDD100KDataset: five training and three validation samples."""

    def __init__(self, data_root=None, split="train", *, train_augmentation=None):
        self.split = split
        self.train_augmentation = train_augmentation
        self.coco = SimpleNamespace(dataset={"categories": [{"id": 1, "name": "person"}]})

    def __len__(self):
        return 5 if self.split == "train" else 3

    def __getitem__(self, index):
        image = torch.full((3, 2, 2), (index + 1) / 10)
        target = {"boxes": torch.tensor([[0.0, 0.0, 1.0, 1.0]]), "labels": torch.tensor([1]),
                  "image_id": torch.tensor([101 + index])}
        if self.train_augmentation is not None:
            image, target = self.train_augmentation(image, target)
        return image, target


class TinyDetector(torch.nn.Module):
    """Mimic the detector's training interface and draw from all three host RNGs."""

    transform = SimpleNamespace(min_size=(800,), max_size=1333, image_mean=[0.485, 0.456, 0.406],
                                image_std=[0.229, 0.224, 0.225])
    roi_heads = SimpleNamespace(score_thresh=0.05, nms_thresh=0.5, detections_per_img=100,
                                box_predictor=SimpleNamespace(cls_score=SimpleNamespace(out_features=11)))

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(2))
        self.seen = []

    def forward(self, images, targets):
        self.seen.extend(int(target["image_id"]) for target in targets)
        jitter = random.random() + float(np.random.random()) + torch.rand(()).item()
        signal = torch.stack([image.mean() for image in images]).mean() + jitter / 10
        loss = ((self.weight - signal) ** 2).sum()
        return {"loss_classifier": loss, "loss_box_reg": loss * 0.5}


def assert_tree_equal(test, actual, expected):
    """Compare nested checkpoint values exactly, including tensors."""
    if isinstance(expected, torch.Tensor):
        test.assertTrue(torch.equal(actual, expected))
    elif isinstance(expected, dict):
        test.assertEqual(actual.keys(), expected.keys())
        for key in expected:
            assert_tree_equal(test, actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        test.assertEqual(len(actual), len(expected))
        for left, right in zip(actual, expected):
            assert_tree_equal(test, left, right)
    else:
        test.assertEqual(actual, expected)


class TrainingLoopTests(unittest.TestCase):
    def components(self):
        model = TinyDetector()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        return model, optimizer, make_dataloader(SyntheticDataset(), batch_size=2, shuffle=True)

    def test_epoch_visits_every_sample_including_the_partial_batch(self):
        model, optimizer, loader = self.components()
        with redirect_stdout(io.StringIO()):
            summary = train.train_one_epoch(model, loader, optimizer, "cpu")
        self.assertEqual((summary["steps"], summary["images"]), (3, 5))
        self.assertEqual(sorted(model.seen), [101, 102, 103, 104, 105])
        self.assertEqual(set(summary["losses"]), {"loss_classifier", "loss_box_reg"})
        self.assertTrue(model.training)

    def test_nonfinite_loss_stops_before_the_update(self):
        model, optimizer, loader = self.components()
        before = model.weight.detach().clone()
        nan_loss = {"loss_classifier": model.weight.sum() * float("nan")}
        with patch.object(model, "forward", return_value=nan_loss), \
                patch.object(optimizer, "step") as step, self.assertRaisesRegex(RuntimeError, "Non-finite"):
            train.train_one_epoch(model, loader, optimizer, "cpu")
        step.assert_not_called()
        self.assertTrue(torch.equal(model.weight, before))

    def test_failed_save_keeps_the_previous_checkpoint(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "latest.pth"
        train.save_checkpoint(path, {"epoch": 1})

        def fail(payload, destination):
            Path(destination).write_bytes(b"partial")
            raise OSError("disk full")

        with patch.object(train.torch, "save", side_effect=fail), self.assertRaisesRegex(OSError, "disk full"):
            train.save_checkpoint(path, {"epoch": 2})
        self.assertEqual(torch.load(path, weights_only=True), {"epoch": 1})
        self.assertFalse(path.with_suffix(".pth.tmp").exists())


class MainTests(unittest.TestCase):
    """Run train.main() end to end with synthetic data, a tiny model and stub validation."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "outputs"
        self.root.mkdir()
        weights = self.root / "weights.pth"
        weights.write_bytes(b"Presence check only; never loaded.")
        self.models, self.datasets, self.scores = [], [], []
        stack = ExitStack()
        self.addCleanup(stack.close)
        for name, value in (("OUTPUT_ROOT", self.root), ("WEIGHTS_FILE", weights), ("DEVICE", "cpu")):
            stack.enter_context(patch.object(train, name, value))
        stack.enter_context(patch.object(train, "BDD100KDataset", side_effect=self.make_dataset))
        stack.enter_context(patch.object(train, "build_model", side_effect=self.make_model))
        stack.enter_context(patch.object(train, "evaluate", side_effect=self.validate))
        stack.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
        stack.enter_context(patch.object(torch.cuda, "device_count", return_value=0))
        self.addCleanup(train.restore_rng_state, train.capture_rng_state())

    def make_dataset(self, data_root, split, **kwargs):
        self.datasets.append(SyntheticDataset(data_root, split, **kwargs))
        return self.datasets[-1]

    def make_model(self, **kwargs):
        self.models.append(TinyDetector())
        return self.models[-1]

    def validate(self, model, loader, dataset, device):
        self.assertIsNone(dataset.train_augmentation)
        self.assertEqual([int(t["image_id"]) for _, targets in loader for t in targets], [101, 102, 103])
        value = self.scores.pop(0)
        return {"metrics": dict.fromkeys(METRICS, value)}, []

    def run_main(self, *argv):
        with redirect_stdout(io.StringIO()):
            train.main(list(argv))

    @staticmethod
    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    def test_fresh_run_saves_outputs_and_keeps_the_earlier_best_on_ties(self):
        self.scores = [0.1, 0.3, 0.3, 0.2]
        run = self.root / "training" / "fresh"
        self.run_main("--epochs", "4", "--augmentation", "mild", "--output-dir", str(run))
        train_set, val_set = self.datasets
        self.assertIsInstance(train_set.train_augmentation, TrainingAugmentation)
        self.assertIsNone(val_set.train_augmentation)
        latest, best = self.load(run / "latest.pth"), self.load(run / "best.pth")
        self.assertEqual((latest["epoch"], latest["global_step"], latest["best_epoch"]), (4, 12, 2))
        self.assertEqual((best["epoch"], best["best_mAP"]), (2, 0.3))
        self.assertNotIn("optimizer_state_dict", best)
        self.assertEqual(latest["settings"]["augmentation"], TrainingAugmentation().settings())
        config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
        self.assertEqual((config["settings"], config["target_epochs"]), (latest["settings"], 4))
        with (run / "history.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["epoch"] for row in rows], ["1", "2", "3", "4"])
        self.assertTrue(set(METRICS.values()) <= set(rows[0]))  # All 12 COCO summary metrics.
        self.assertEqual(json.loads((run / "validation.json").read_text(encoding="utf-8"))["epoch"], 4)
        self.assertEqual(json.loads((run / "best_validation.json").read_text(encoding="utf-8"))["epoch"], 2)
        self.assertEqual(json.loads((run / "best_predictions.json").read_text(encoding="utf-8")), [])
        self.assertEqual(sorted(self.models[0].seen), sorted(list(range(101, 106)) * 4))

    def test_resume_continues_exactly_like_an_uninterrupted_run(self):
        self.scores = [0.1, 0.2, 0.3, 0.4] + [0.1, 0.2] + [0.3, 0.4]
        full, split = self.root / "training" / "full", self.root / "training" / "split"
        self.run_main("--epochs", "4", "--output-dir", str(full))
        self.run_main("--epochs", "2", "--output-dir", str(split))
        self.run_main("--resume", str(split / "latest.pth"), "--epochs", "4")
        expected, actual = self.load(full / "latest.pth"), self.load(split / "latest.pth")
        for key in ("epoch", "global_step", "best_epoch", "history", "settings"):
            self.assertEqual(actual[key], expected[key])
        for key in ("model_state_dict", "optimizer_state_dict", "rng_state"):
            assert_tree_equal(self, actual[key], expected[key])
        self.assertEqual(self.models[0].seen, self.models[1].seen + self.models[2].seen)

    def test_resume_rejects_changes_and_rebuilds_only_a_recoverable_best(self):
        self.scores = [0.1, 0.2]
        run = self.root / "training" / "run"
        self.run_main("--epochs", "2", "--output-dir", str(run))
        with self.assertRaisesRegex(ValueError, "settings differ"):
            self.run_main("--resume", str(run / "latest.pth"), "--epochs", "3", "--augmentation", "mild")
        with self.assertRaisesRegex(ValueError, "larger --epochs"):
            self.run_main("--resume", str(run / "latest.pth"), "--epochs", "2")
        (run / "best.pth").unlink()  # Epoch 2 was best, so latest.pth can rebuild it.
        self.scores = [0.05]
        self.run_main("--resume", str(run / "latest.pth"), "--epochs", "3")
        self.assertEqual((self.load(run / "best.pth")["epoch"], self.load(run / "latest.pth")["epoch"]), (2, 3))

        self.scores = [0.3, 0.2]
        other = self.root / "training" / "other"
        self.run_main("--epochs", "2", "--output-dir", str(other))
        (other / "best.pth").unlink()  # Epoch 1 was best; latest.pth cannot rebuild it.
        with self.assertRaisesRegex(FileNotFoundError, "best.pth"):
            self.run_main("--resume", str(other / "latest.pth"), "--epochs", "3")

    def test_cli_rejects_bad_destinations_before_building_anything(self):
        existing = self.root / "training" / "existing"
        existing.mkdir(parents=True)
        (existing / "latest.pth").write_bytes(b"Not a checkpoint.")
        cases = (["--output-dir", str(existing)],
                 ["--output-dir", str(self.root.parent / "elsewhere")],
                 ["--resume", str(existing / "latest.pth"), "--output-dir", str(self.root / "new")],
                 ["--resume", str(existing / "best.pth")],
                 ["--resume", str(existing / "missing" / "latest.pth")],
                 ["--epochs", "0"])
        for argv in cases:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train.main(argv)
        self.assertEqual((self.models, self.datasets), ([], []))


if __name__ == "__main__":
    unittest.main()
