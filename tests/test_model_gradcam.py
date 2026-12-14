import unittest

try:
    import torch
    from src.model import CerebroNetCNN
    from src.gradcam import GradCAM, get_last_conv_layer
    HAS_TORCH = hasattr(torch, "randn") and hasattr(torch, "nn")
except Exception:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestModelAndGradCAM(unittest.TestCase):
    def test_cerebronet_output_shape_and_fc2_init(self):
        model = CerebroNetCNN(num_classes=4)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        self.assertEqual(tuple(out.shape), (2, 4))
        self.assertLess(float(model.fc2.weight.std().item()), 0.05)

    def test_gradcam_shape_and_range(self):
        model = CerebroNetCNN(num_classes=4)
        model.eval()
        target_layer = get_last_conv_layer("custom", model)
        x = torch.randn(1, 3, 224, 224)

        with GradCAM(model, target_layer) as gcam:
            heatmap = gcam.generate_heatmap(x, target_class=None)

        self.assertEqual(heatmap.shape, (14, 14))
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)
        self.assertIsNotNone(gcam.last_logits)


if __name__ == "__main__":
    unittest.main()
