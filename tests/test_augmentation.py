"""Check augmentation and ten-epoch wiring with synthetic CPU inputs only."""

import copy
import io
import json
import random
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src import train
from src.augmentation import TrainingAugmentation
from src.dataset import BDD100KDataset, make_dataloader


CATEGORIES = [{"id": 7, "name": "motor"}, {"id": 8, "name": "bike"}]
TRANSFORM = {"type": "synthetic_cpu_transform"}
OPTIMIZER = {"lr": 0.005, "momentum": 0.9, "weight_decay": 0.0005}


def sample(index=0):
    image = torch.arange(3 * 4 * 8, dtype=torch.float32).reshape(3, 4, 8) / 128
    image = (image + index / 20).clamp(0, 1)
    return image, {
        "boxes": torch.tensor([[0., 0., 8., 4.], [0.25, 0.5, 2.5, 3.75]]),
        "labels": torch.tensor([7, 8], dtype=torch.int64),
        "image_id": torch.tensor([101 + index], dtype=torch.int64),
        "area": torch.tensor([32., 7.3125]),
        "iscrowd": torch.tensor([0, 0], dtype=torch.int64),
    }


class SyntheticDataset(Dataset):
    """Expose fixed in-memory splits and the actual training augmentation hook."""

    def __init__(self, data_root=None, split="train", *, train_augmentation=None):
        if split not in ("train", "val"):
            raise AssertionError("Only synthetic train/val inputs are allowed.")
        if split == "val" and train_augmentation is not None:
            raise AssertionError("Validation must remain unaugmented.")
        self.split = split
        self.train_augmentation = train_augmentation
        self.coco = SimpleNamespace(dataset={"categories": copy.deepcopy(CATEGORIES)})

    def __len__(self):
        return 5 if self.split == "train" else 3

    def __getitem__(self, index):
        image, target = sample(index)
        if self.train_augmentation is not None:
            image, target = self.train_augmentation(image, target)
        return image, target


class TinyDetector(torch.nn.Module):
    """Compute tiny synthetic losses without constructing a detection model."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(2))
        self.transform = torch.nn.Identity()
        self.image_order = []

    def forward(self, images, targets):
        self.image_order.extend(target["image_id"].item() for target in targets)
        signal = torch.stack([
            (image * torch.arange(image.shape[-1])).mean() + target["boxes"][1, 0] / 10
            for image, target in zip(images, targets)
        ]).mean()
        jitter = random.random() + float(np.random.random()) + torch.rand(()).item()
        loss = ((self.weight - signal - jitter / 10) ** 2).sum()
        return {"loss_classifier": loss, "loss_box_reg": loss * 0.5}


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.stack.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
        self.stack.enter_context(patch.object(torch.cuda, "device_count", return_value=0))
        self.original_rng = train.capture_rng_state()
        output_root = Path(__file__).resolve().parents[1] / "outputs"
        output_root.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="synthetic_augmentation_", dir=output_root)
        self.root = Path(self.temporary.name)

    def tearDown(self):
        train.restore_rng_state(self.original_rng)
        self.stack.close()
        self.temporary.cleanup()

    def assert_state_equal(self, first, second):
        if isinstance(first, torch.Tensor):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        elif isinstance(first, dict):
            self.assertEqual(first.keys(), second.keys())
            for key in first:
                self.assert_state_equal(first[key], second[key])
        elif isinstance(first, (list, tuple)):
            self.assertEqual(len(first), len(second))
            for left, right in zip(first, second):
                self.assert_state_equal(left, right)
        else:
            self.assertEqual(first, second)

    def test_flip_preserves_pixel_box_alignment_edges_empty_boxes_and_sources(self):
        augmentation = TrainingAugmentation(flip_probability=1, color_probability=0)
        image, target = sample()
        before = copy.deepcopy((image, target))
        flipped, transformed = augmentation(image, target)
        self.assert_state_equal(flipped, image.flip(-1))
        self.assert_state_equal(transformed["boxes"], torch.tensor(
            [[0., 0., 8., 4.], [5.5, 0.5, 7.75, 3.75]]))
        for key in target.keys() - {"boxes"}:
            self.assert_state_equal(transformed[key], target[key])
        self.assert_state_equal((image, target), before)
        restored_image, restored_target = augmentation(flipped, transformed)
        self.assert_state_equal((restored_image, restored_target), before)

        empty_target = {key: value[:0] if key != "image_id" else value
                        for key, value in target.items()}
        _, empty = augmentation(image, empty_target)
        self.assertEqual(empty["boxes"].shape, (0, 4))
        self.assertEqual(empty["labels"].dtype, torch.int64)

    def test_color_jitter_changes_only_pixels_with_finite_bounded_output(self):
        augmentation = TrainingAugmentation(flip_probability=0, color_probability=1)
        image, target = sample()
        before = copy.deepcopy((image, target))
        train.seed_everything(42)
        changed, unchanged_target = augmentation(image, target)
        self.assertFalse(torch.equal(changed, image))
        self.assertEqual(changed.shape, image.shape)
        self.assertEqual(changed.dtype, torch.float32)
        self.assertTrue(torch.isfinite(changed).all().item())
        self.assertGreaterEqual(changed.min().item(), 0)
        self.assertLessEqual(changed.max().item(), 1)
        self.assert_state_equal(unchanged_target, target)
        self.assert_state_equal((image, target), before)
        self.assertEqual(augmentation.color_jitter.brightness, (0.9, 1.1))
        self.assertEqual(augmentation.color_jitter.contrast, (0.9, 1.1))
        self.assertIsNone(augmentation.color_jitter.saturation)
        self.assertIsNone(augmentation.color_jitter.hue)

    def test_seed_reproduces_the_complete_augmentation_sequence(self):
        augmentation = TrainingAugmentation()
        train.seed_everything(42)
        first = [augmentation(*sample(index)) for index in range(8)]
        rng = train.capture_rng_state()
        train.seed_everything(42)
        second = [augmentation(*sample(index)) for index in range(8)]
        self.assert_state_equal(first, second)
        self.assert_state_equal(rng, train.capture_rng_state())

    def synthetic_files(self):
        mapping = [{"coco_id": row["id"], "name": row["name"]} for row in CATEGORIES]
        (self.root / "class_mapping.json").write_text(json.dumps(mapping), encoding="utf-8")
        (self.root / "annotations").mkdir()
        pixels = np.arange(3 * 4 * 8, dtype=np.uint8).reshape(4, 8, 3)
        for index, split in enumerate(("train", "val"), start=101):
            image_dir = self.root / "images" / split
            image_dir.mkdir(parents=True)
            Image.fromarray(pixels).save(image_dir / "synthetic.png")
            payload = {
                "images": [{"id": index, "file_name": "synthetic.png", "width": 8, "height": 4}],
                "annotations": [{"id": 1, "image_id": index, "category_id": 8,
                                 "bbox": [0.25, 0.5, 2.25, 3.25], "area": 7.3125, "iscrowd": 0}],
                "categories": CATEGORIES,
            }
            (self.root / "annotations" / f"{split}.json").write_text(
                json.dumps(payload), encoding="utf-8")

    def file_snapshot(self):
        return {path.relative_to(self.root): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in self.root.rglob("*") if path.is_file()}

    def test_dataset_augments_only_train_without_changing_files_or_coco(self):
        self.synthetic_files()
        files_before = self.file_snapshot()
        with redirect_stdout(io.StringIO()):
            plain = BDD100KDataset(self.root, "train")
            augmented = BDD100KDataset(self.root, "train", train_augmentation=TrainingAugmentation(
                flip_probability=1, color_probability=0))
            validation = BDD100KDataset(self.root, "val")
        coco_before = copy.deepcopy(augmented.coco.dataset)
        rng = train.capture_rng_state()
        image, target = plain[0]
        val_first = validation[0]
        val_second = validation[0]
        self.assert_state_equal(rng, train.capture_rng_state())
        self.assert_state_equal(val_first, val_second)
        flipped, flipped_target = augmented[0]
        self.assert_state_equal(flipped, image.flip(-1))
        self.assert_state_equal(flipped_target["boxes"], torch.tensor([[5.5, 0.5, 7.75, 3.75]]))
        for key in target.keys() - {"boxes"}:
            self.assert_state_equal(target[key], flipped_target[key])
        self.assertEqual(augmented.coco.dataset, coco_before)
        self.assertEqual(self.file_snapshot(), files_before)

    def test_validation_rejects_augmentation_before_file_access(self):
        with patch("src.dataset.COCO") as coco, patch.object(Path, "read_text") as read_text:
            with self.assertRaisesRegex(ValueError, "only for the training split"):
                BDD100KDataset(self.root / "absent", "val", train_augmentation=TrainingAugmentation())
            coco.assert_not_called()
            read_text.assert_not_called()

    def test_resume_requires_exact_augmentation_identity_in_both_directions(self):
        baseline = {"seed": 42, "transform": TRANSFORM, "num_workers": 0}
        mild = {**baseline, "augmentation": TrainingAugmentation().settings()}
        categories = copy.deepcopy(CATEGORIES)
        saved = {"settings": copy.deepcopy(mild), "categories": categories}
        before = copy.deepcopy(saved)
        train.validate_resume_settings(saved, mild, categories)
        incompatible = [baseline]
        for key, value in (("horizontal_flip_probability", 0.25),
                           ("brightness_factor_range", [0.8, 1.2]),
                           ("contrast_factor_range", [0.8, 1.2])):
            candidate = copy.deepcopy(mild)
            candidate["augmentation"][key] = value
            incompatible.append(candidate)
        missing_field = copy.deepcopy(mild)
        del missing_field["augmentation"]["brightness_contrast_probability"]
        incompatible.append(missing_field)
        for settings in incompatible:
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, "augmentation"):
                train.validate_resume_settings({"settings": settings, "categories": categories}, mild, categories)
        with self.assertRaisesRegex(ValueError, "augmentation"):
            train.validate_resume_settings(saved, baseline, categories)
        self.assertEqual(saved, before)

    def training_components(self):
        model = TinyDetector()
        optimizer = train.make_optimizer(model, OPTIMIZER)
        loader = make_dataloader(SyntheticDataset(train_augmentation=TrainingAugmentation()),
                                 batch_size=2, shuffle=True, num_workers=0)
        return model, optimizer, loader

    def run_epoch(self, model, optimizer, loader, epoch):
        with redirect_stdout(io.StringIO()):
            return train.train_one_epoch(model, loader, optimizer, "cpu", epoch=epoch, print_every=0)

    def test_augmented_epoch_resume_matches_uninterrupted_rng_model_and_optimizer(self):
        train.seed_everything(42)
        full_model, full_optimizer, full_loader = self.training_components()
        self.run_epoch(full_model, full_optimizer, full_loader, 1)
        self.run_epoch(full_model, full_optimizer, full_loader, 2)
        full_rng = train.capture_rng_state()

        train.seed_everything(42)
        first_model, first_optimizer, first_loader = self.training_components()
        summary = self.run_epoch(first_model, first_optimizer, first_loader, 1)
        path = self.root / "synthetic_checkpoint.pth"
        train.save_checkpoint(path, {"model": first_model.state_dict(),
                                   "optimizer": first_optimizer.state_dict(),
                                   "rng": train.capture_rng_state()})
        train.seed_everything(123)
        resumed_model, resumed_optimizer, resumed_loader = self.training_components()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        resumed_model.load_state_dict(checkpoint["model"])
        resumed_optimizer.load_state_dict(checkpoint["optimizer"])
        train.restore_rng_state(checkpoint["rng"])
        resumed_summary = self.run_epoch(resumed_model, resumed_optimizer, resumed_loader, 2)
        self.assertEqual(summary["images"], 5)
        self.assertEqual(resumed_summary["images"], 5)
        self.assertEqual(summary["steps"], 3)
        self.assertEqual(full_model.image_order, first_model.image_order + resumed_model.image_order)
        self.assert_state_equal(full_model.state_dict(), resumed_model.state_dict())
        self.assert_state_equal(full_optimizer.state_dict(), resumed_optimizer.state_dict())
        self.assert_state_equal(full_rng, train.capture_rng_state())

    def test_main_runs_ten_complete_synthetic_epochs_and_saves_independent_configuration(self):
        output = self.root / "outputs" / "training" / "fresh_augmentation"
        cache = self.root / "cache" / "checkpoints" / "synthetic.pth"
        cache.parent.mkdir(parents=True)
        cache.write_bytes(b"Synthetic presence check only; never loaded.")
        datasets, models, validation_visits = [], [], []
        scores = iter([0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.3, 0.2, 0.1])

        def dataset_factory(*args, **kwargs):
            dataset = SyntheticDataset(*args, **kwargs)
            datasets.append(dataset)
            return dataset

        def model_factory(**kwargs):
            model = TinyDetector()
            models.append(model)
            return model

        def stub_evaluation(model, loader, dataset, device):
            self.assertEqual(dataset.split, "val")
            self.assertIsNone(dataset.train_augmentation)
            visited = [target["image_id"].item() for _, targets in loader for target in targets]
            validation_visits.append(visited)
            score = next(scores)
            return {"metrics": {"bbox_mAP": score, "bbox_AP50": score,
                                "bbox_AP75": score}, "synthetic": True}, []

        with ExitStack() as local:
            for name, value in (("REPO_ROOT", self.root), ("DEVICE", "cpu"),
                                ("DATA_ROOT", self.root / "synthetic_in_memory"),
                                ("TORCH_HUB_DIR", cache.parent.parent),
                                ("WEIGHTS", SimpleNamespace(url="https://invalid/synthetic.pth", name="COCO_V1"))):
                local.enter_context(patch.object(train, name, value))
            dataset_mock = local.enter_context(patch.object(train, "BDD100KDataset", side_effect=dataset_factory))
            factory = local.enter_context(patch.object(train, "build_model", side_effect=model_factory))
            local.enter_context(patch.object(train, "get_transform_settings", return_value=TRANSFORM))
            evaluator = local.enter_context(patch.object(train, "evaluate", side_effect=stub_evaluation))
            loader = local.enter_context(patch.object(train, "make_dataloader", wraps=make_dataloader))
            no_load = local.enter_context(patch.object(train.torch, "load", side_effect=AssertionError(
                "A fresh run must not restore any checkpoint.")))
            local.enter_context(patch.object(sys, "argv", ["synthetic", "--augmentation", "mild",
                "--epochs", "10", "--output-dir", str(output)]))
            with redirect_stdout(io.StringIO()):
                train.main()
        factory.assert_called_once_with(progress=False, image_size=None)
        no_load.assert_not_called()
        self.assertEqual([call.args[1] for call in dataset_mock.call_args_list], ["train", "val"])
        self.assertIsInstance(datasets[0].train_augmentation, TrainingAugmentation)
        self.assertIsNone(datasets[1].train_augmentation)
        self.assertEqual(evaluator.call_count, 10)
        self.assertEqual(validation_visits, [[101, 102, 103]] * 10)
        self.assertEqual([call.kwargs for call in loader.call_args_list], [
            {"batch_size": 2, "shuffle": True, "num_workers": 0},
            {"batch_size": 2, "shuffle": False, "num_workers": 0}])
        self.assertEqual(len(models), 1)
        self.assertEqual(len(models[0].image_order), 50)
        for epoch in range(10):
            self.assertEqual(sorted(models[0].image_order[epoch * 5:(epoch + 1) * 5]), list(range(101, 106)))
        latest = torch.load(output / "latest.pth", map_location="cpu", weights_only=True)
        best = torch.load(output / "best.pth", map_location="cpu", weights_only=True)
        config = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
        report = json.loads((output / "validation.json").read_text(encoding="utf-8"))
        self.assertEqual(latest["epoch"], 10)
        self.assertEqual(latest["global_step"], 30)
        self.assertEqual(best["epoch"], 4)
        self.assertEqual(latest["best_epoch"], 4)
        self.assertIsNone(latest["continuation"])
        self.assertEqual(len(latest["history"]), 10)
        self.assertEqual(config["target_epochs"], 10)
        self.assertEqual(config["train_images_per_epoch"], 5)
        self.assertEqual(config["val_images_per_epoch"], 3)
        self.assertEqual(config["optimizer_steps_per_epoch"], 3)
        self.assertIsNone(config["resume_checkpoint"])
        self.assertEqual(config["validation_augmentation"], {"name": "none"})
        self.assertEqual(config["augmentation"], TrainingAugmentation().settings())
        self.assertEqual(config["settings"], latest["settings"])
        self.assertEqual(config["settings"]["optimizer"], OPTIMIZER)
        self.assertEqual(report["training_settings"], latest["settings"])
        self.assertEqual(config["initialization"]["new_head_classes"], 11)
        train.validate_best_checkpoint(latest, best, 3)

    def test_cli_rejects_existing_or_external_destinations_and_conflicting_resume(self):
        existing = self.root / "outputs" / "training" / "existing"
        existing.mkdir(parents=True)
        marker = existing / "preserved.txt"
        marker.write_bytes(b"Unrelated existing artifact")
        cases = [(["--output-dir", str(existing)], FileExistsError),
                 (["--output-dir", str(self.root / "data")], ValueError),
                 (["--resume", str(existing / "latest.pth"), "--output-dir", str(existing)], SystemExit),
                 (["--epochs", "0"], SystemExit)]
        for arguments, error in cases:
            with self.subTest(arguments=arguments), patch.object(train, "REPO_ROOT", self.root), \
                    patch.object(train, "build_model") as factory, \
                    patch.object(sys, "argv", ["synthetic", *arguments]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(error):
                train.main()
            factory.assert_not_called()
            self.assertEqual(marker.read_bytes(), b"Unrelated existing artifact")


if __name__ == "__main__":
    unittest.main()
