import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        torch_mock = MagicMock()
        sys.modules["torch"] = torch_mock
        sys.modules["torch.utils"] = MagicMock()
        sys.modules["torch.utils.data"] = MagicMock()

try:
    import cv2
    import numpy as np
    from src.dataset import CLASSES, generate_synthetic_mri_dataset, split_dataset
    HAS_CV2 = True
except ModuleNotFoundError:
    HAS_CV2 = False


@unittest.skipUnless(HAS_CV2, "opencv-python / numpy not installed")
class TestDataset(unittest.TestCase):
    def test_split_dataset_disjoint_and_notumor_alias(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_dir = os.path.join(tmpdir, "raw")
            proc_dir = os.path.join(tmpdir, "processed")

            for cls in ["glioma", "meningioma", "pituitary", "notumor"]:
                cls_dir = os.path.join(raw_dir, cls)
                os.makedirs(cls_dir, exist_ok=True)
                for i in range(10):
                    img = np.zeros((32, 32, 3), dtype=np.uint8)
                    cv2.imwrite(os.path.join(cls_dir, f"{cls}_{i:02d}.png"), img)

            split_dataset(raw_dir, proc_dir, (0.7, 0.15, 0.15))

            self.assertTrue(os.path.isdir(os.path.join(raw_dir, "no_tumor")))
            for cls in CLASSES:
                train_files = set(os.listdir(os.path.join(proc_dir, "train", cls)))
                val_files = set(os.listdir(os.path.join(proc_dir, "val", cls)))
                test_files = set(os.listdir(os.path.join(proc_dir, "test", cls)))

                self.assertEqual(len(train_files & val_files), 0)
                self.assertEqual(len(train_files & test_files), 0)
                self.assertEqual(len(val_files & test_files), 0)
                self.assertEqual(len(train_files) + len(val_files) + len(test_files), 10)

    def test_generate_synthetic_refuses_nonempty_dest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cls_dir = os.path.join(tmpdir, "glioma")
            os.makedirs(cls_dir, exist_ok=True)
            img = np.zeros((16, 16, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(cls_dir, "existing.png"), img)

            with self.assertRaises(RuntimeError):
                generate_synthetic_mri_dataset(tmpdir, num_samples_per_class=2, img_size=32)


if __name__ == "__main__":
    unittest.main()
