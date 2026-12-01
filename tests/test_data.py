"""Check the Dataset and the training augmentation with tiny synthetic files and tensors."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from PIL import Image

from src.augmentation import TrainingAugmentation
from src.dataset import BDD100KDataset, make_dataloader

NAMES = ("person", "rider", "car", "truck", "bus", "train", "motor", "bike",
         "traffic light", "traffic sign")
COLOR = (17, 129, 241)
BOXES_XYWH = [[11.25, 7.5, 43.5, 21.25], [2.0, 3.0, 10.0, 12.0]]


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        mapping = [{"name": name, "coco_id": index + 1, "yolo_id": index}
                   for index, name in enumerate(NAMES)]
        (self.root / "class_mapping.json").write_text(json.dumps(mapping), encoding="utf-8")
        (self.root / "annotations").mkdir()
        for image_id, split in ((2001, "train"), (9001, "val")):
            (self.root / "images" / split).mkdir(parents=True)
            Image.new("RGB", (128, 72), COLOR).save(self.root / "images" / split / "frame.png")
            annotations = [{"id": index + 1, "image_id": image_id, "category_id": category,
                            "bbox": box, "area": box[2] * box[3], "iscrowd": 0}
                           for index, (box, category) in enumerate(zip(BOXES_XYWH, (7, 8)))]
            coco = {"images": [{"id": image_id, "file_name": "frame.png", "width": 128, "height": 72}],
                    "annotations": annotations,
                    "categories": [{"id": row["coco_id"], "name": row["name"]} for row in mapping]}
            (self.root / "annotations" / f"{split}.json").write_text(json.dumps(coco), encoding="utf-8")

    def dataset(self, split, **kwargs):
        with redirect_stdout(io.StringIO()):  # pycocotools prints loading messages.
            return BDD100KDataset(self.root, split, **kwargs)

    def test_returns_original_pixels_xyxy_boxes_and_original_ids(self):
        image, target = self.dataset("val")[0]
        self.assertEqual((image.dtype, tuple(image.shape)), (torch.float32, (3, 72, 128)))
        color = torch.tensor(COLOR, dtype=torch.float32)[:, None, None] / 255
        torch.testing.assert_close(image, color.expand_as(image), rtol=0, atol=0)
        torch.testing.assert_close(target["boxes"], torch.tensor(
            [[11.25, 7.5, 54.75, 28.75], [2.0, 3.0, 12.0, 15.0]]), rtol=0, atol=0)
        self.assertEqual(target["labels"].tolist(), [7, 8])
        self.assertEqual(target["image_id"].tolist(), [9001])
        self.assertEqual(target["area"].tolist(), [43.5 * 21.25, 120.0])
        self.assertEqual(target["iscrowd"].tolist(), [0, 0])

    def test_loader_returns_lists_and_keeps_the_partial_batch(self):
        batches = list(make_dataloader(self.dataset("val"), batch_size=2))
        self.assertEqual(len(batches), 1)
        images, targets = batches[0]
        self.assertIsInstance(images, list)
        self.assertEqual([target["image_id"].item() for target in targets], [9001])

    def test_rejects_other_splits_validation_augmentation_and_category_changes(self):
        with self.assertRaisesRegex(ValueError, "Only the fixed"):
            BDD100KDataset(self.root, "test")
        with self.assertRaisesRegex(ValueError, "only for the training split"):
            BDD100KDataset(self.root, "val", train_augmentation=TrainingAugmentation())
        path = self.root / "annotations" / "train.json"
        coco = json.loads(path.read_text(encoding="utf-8"))
        coco["categories"].reverse()
        path.write_text(json.dumps(coco), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "class_mapping"):
            self.dataset("train")

    def test_training_augmentation_flips_pixels_and_boxes_together(self):
        image, target = self.dataset("train")[0]
        flip = TrainingAugmentation(flip_probability=1, color_probability=0)
        flipped, flipped_target = self.dataset("train", train_augmentation=flip)[0]
        torch.testing.assert_close(flipped, image.flip(-1), rtol=0, atol=0)
        torch.testing.assert_close(flipped_target["boxes"], torch.tensor(
            [[73.25, 7.5, 116.75, 28.75], [116.0, 3.0, 126.0, 15.0]]), rtol=0, atol=0)
        self.assertEqual(flipped_target["labels"].tolist(), target["labels"].tolist())


class AugmentationTests(unittest.TestCase):
    @staticmethod
    def sample():
        image = torch.arange(3 * 4 * 8, dtype=torch.float32).reshape(3, 4, 8) / 128
        target = {"boxes": torch.tensor([[0.0, 0.0, 8.0, 4.0], [0.25, 0.5, 2.5, 3.75]]),
                  "labels": torch.tensor([7, 8]), "image_id": torch.tensor([101]),
                  "area": torch.tensor([32.0, 7.3125]), "iscrowd": torch.tensor([0, 0])}
        return image, target

    def test_flip_mirrors_edge_fractional_and_empty_boxes_without_changing_inputs(self):
        flip = TrainingAugmentation(flip_probability=1, color_probability=0)
        image, target = self.sample()
        before = copy.deepcopy((image, target))
        flipped, result = flip(image, target)
        torch.testing.assert_close(flipped, image.flip(-1), rtol=0, atol=0)
        # Continuous pixel edges: x1' = W - x2 and x2' = W - x1, with W = 8.
        torch.testing.assert_close(result["boxes"], torch.tensor(
            [[0.0, 0.0, 8.0, 4.0], [5.5, 0.5, 7.75, 3.75]]), rtol=0, atol=0)
        for key in ("labels", "image_id", "area", "iscrowd"):
            self.assertIs(result[key], target[key])
        torch.testing.assert_close(image, before[0], rtol=0, atol=0)
        torch.testing.assert_close(target["boxes"], before[1]["boxes"], rtol=0, atol=0)
        twice_image, twice = flip(flipped, result)
        torch.testing.assert_close(twice_image, image, rtol=0, atol=0)
        torch.testing.assert_close(twice["boxes"], target["boxes"], rtol=0, atol=0)
        _, empty = flip(image, {**target, "boxes": torch.zeros((0, 4))})
        self.assertEqual(tuple(empty["boxes"].shape), (0, 4))

    def test_color_jitter_changes_only_pixels_within_mild_bounds(self):
        jitter = TrainingAugmentation(flip_probability=0, color_probability=1)
        image, target = self.sample()
        torch.manual_seed(42)
        changed, result = jitter(image, target)
        self.assertFalse(torch.equal(changed, image))
        self.assertTrue(0 <= changed.min().item() and changed.max().item() <= 1)
        self.assertIs(result, target)
        color = jitter.color_jitter
        self.assertEqual((color.brightness, color.contrast), ((0.9, 1.1), (0.9, 1.1)))
        self.assertIsNone(color.saturation)
        self.assertIsNone(color.hue)


if __name__ == "__main__":
    unittest.main()
