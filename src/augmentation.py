"""Apply the independent experiment's mild augmentation to training inputs only."""

import torch
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import hflip


class TrainingAugmentation:
    """Flip image/boxes together, then optionally jitter brightness and contrast."""

    def __init__(self, *, flip_probability=0.5, color_probability=0.5,
                 brightness=0.1, contrast=0.1):
        if not (0 <= flip_probability <= 1 and 0 <= color_probability <= 1):
            raise ValueError("Augmentation probabilities must be between zero and one.")
        if not (0 <= brightness <= 1 and 0 <= contrast <= 1):
            raise ValueError("Brightness and contrast magnitudes must be between zero and one.")
        self.flip_probability = flip_probability
        self.color_probability = color_probability
        self.brightness = brightness
        self.contrast = contrast
        self.color_jitter = ColorJitter(brightness=brightness, contrast=contrast)

    def settings(self):
        """Return the complete policy identity for saved configuration/resume checks."""
        return {
            "name": "horizontal_flip_brightness_contrast_v1",
            "split": "train",
            "order": ["horizontal_flip", "brightness_contrast"],
            "horizontal_flip_probability": self.flip_probability,
            "brightness_contrast_probability": self.color_probability,
            "brightness_factor_range": [1 - self.brightness, 1 + self.brightness],
            "contrast_factor_range": [1 - self.contrast, 1 + self.contrast],
            "brightness_contrast_order": "random",
            "saturation": 0.0,
            "hue": 0.0,
            "rng": "torch_cpu",
        }

    def __call__(self, image, target):
        if torch.rand(()).item() < self.flip_probability:
            width = image.shape[-1]
            image = hflip(image)
            boxes = target["boxes"].clone()
            # Continuous pixel-edge xyxy coordinates; no minus-one adjustment.
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
            target = {**target, "boxes": boxes}
        if torch.rand(()).item() < self.color_probability:
            image = self.color_jitter(image)
        return image, target
