"""Check the detector factory and the default geometry without building a real detector."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torchvision.models.detection.transform import GeneralizedRCNNTransform

from src.model import NUM_CLASSES, WEIGHTS, build_model, model_settings

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class ModelTests(unittest.TestCase):
    def test_factory_loads_official_weights_and_replaces_only_the_head(self):
        transform = GeneralizedRCNNTransform(800, 1333, MEAN, STD)
        detector = SimpleNamespace(
            transform=transform,
            roi_heads=SimpleNamespace(box_predictor=SimpleNamespace(cls_score=SimpleNamespace(in_features=8)),
                                      score_thresh=0.05, nms_thresh=0.5, detections_per_img=100))
        # Mock the Torchvision factory: no detector is built and no weights are read.
        with patch("src.model.fasterrcnn_resnet50_fpn", return_value=detector) as factory, \
                patch("src.model.torch.hub.set_dir"):
            model = build_model(progress=False)
        factory.assert_called_once_with(weights=WEIGHTS, weights_backbone=None, progress=False)
        self.assertIs(model.transform, transform)
        self.assertEqual(model.roi_heads.box_predictor.cls_score.out_features, NUM_CLASSES)
        self.assertEqual(model.roi_heads.box_predictor.bbox_pred.out_features, NUM_CLASSES * 4)
        settings = model_settings(model)
        self.assertEqual((settings["min_size"], settings["max_size"], settings["num_classes"]),
                         ([800], 1333, 11))
        self.assertEqual((settings["score_threshold"], settings["nms_threshold"],
                          settings["detections_per_image"]), (0.05, 0.5, 100))

    def test_default_transform_resizes_pads_and_restores_original_boxes(self):
        transform = GeneralizedRCNNTransform(800, 1333, MEAN, STD)
        image = torch.ones((3, 720, 1280))
        boxes = torch.tensor([[17.25, 31.5, 1200.75, 700.0]])
        image_list, resized = transform([image], [{"boxes": boxes.clone()}])
        self.assertEqual(image_list.image_sizes, [(749, 1333)])
        self.assertEqual(tuple(image_list.tensors.shape), (1, 3, 768, 1344))
        transform.eval()
        restored = transform.postprocess([{"boxes": resized[0]["boxes"]}], image_list.image_sizes,
                                         [(720, 1280)])
        torch.testing.assert_close(restored[0]["boxes"], boxes, rtol=1e-6, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
