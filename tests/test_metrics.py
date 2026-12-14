import unittest
from src.metrics import calculate_metrics


class TestMetrics(unittest.TestCase):
    def test_missing_class_uses_full_label_set(self):
        class_names = ["glioma", "meningioma", "pituitary", "no_tumor"]
        # Only classes 0 and 2 appear in y_true / y_pred
        y_true = [0, 0, 2, 2]
        y_pred = [0, 2, 2, 2]
        y_probs = [
            [0.8, 0.05, 0.1, 0.05],
            [0.3, 0.1, 0.5, 0.1],
            [0.1, 0.05, 0.8, 0.05],
            [0.1, 0.1, 0.7, 0.1],
        ]

        metrics = calculate_metrics(y_true, y_pred, y_probs, class_names)
        self.assertEqual(set(metrics["per_class"].keys()), set(class_names))
        self.assertEqual(len(metrics["confusion_matrix"]), 4)
        self.assertEqual(len(metrics["confusion_matrix"][0]), 4)
        self.assertEqual(metrics["per_class"]["meningioma"]["support"], 0)

    def test_single_class_roc_auc_returns_none(self):
        class_names = ["glioma", "meningioma", "pituitary", "no_tumor"]
        y_true = [0, 0, 0]
        y_pred = [0, 0, 0]
        y_probs = [
            [0.9, 0.03, 0.04, 0.03],
            [0.85, 0.05, 0.05, 0.05],
            [0.8, 0.1, 0.05, 0.05],
        ]

        metrics = calculate_metrics(y_true, y_pred, y_probs, class_names)
        self.assertIsNone(metrics["roc_auc"])


if __name__ == "__main__":
    unittest.main()
