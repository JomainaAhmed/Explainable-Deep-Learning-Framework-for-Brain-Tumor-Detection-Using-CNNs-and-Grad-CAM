import unittest
import numpy as np

try:
    import albumentations as A
    import torch
    from src.transforms import get_train_transforms, get_val_test_transforms
    HAS_ALBUMENTATIONS = hasattr(torch, "Tensor")
except Exception:
    HAS_ALBUMENTATIONS = False


@unittest.skipUnless(HAS_ALBUMENTATIONS, "albumentations / PyTorch not installed")
class TestTransforms(unittest.TestCase):
    def test_train_transforms_exclude_vertical_flip_and_output_shape(self):
        tfms = get_train_transforms(img_size=224, use_aug=True)
        self.assertFalse(any(isinstance(t, A.VerticalFlip) for t in tfms.transforms))

        img = np.zeros((180, 180, 3), dtype=np.uint8)
        out = tfms(image=img)["image"]
        self.assertEqual(tuple(out.shape), (3, 224, 224))
        self.assertEqual(out.dtype, torch.float32)

    def test_val_test_transforms_output_shape(self):
        tfms = get_val_test_transforms(img_size=224)
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        out = tfms(image=img)["image"]
        self.assertEqual(tuple(out.shape), (3, 224, 224))
        self.assertEqual(out.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
