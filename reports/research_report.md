# CEREBRONET: Explainable Deep Learning Framework for Brain Tumor Detection
### Experiment & Smoke-Test Report (Synthetic Fallback Baseline)

> [!WARNING]
> **Pipeline Verification Only — Not Clinical Results**
> All metrics, logs, and Grad-CAM outputs documented in this report were generated from **synthetic geometric phantom images** (200 per class, 800 total; 120 test images) trained for **1–3 epochs on CPU** (`logs/onconet.log`, `logs/experiments.log`). Do not interpret these numbers as diagnostic performance on real brain MRI scans.

---

## 1. Dataset Overview
The dataset used in these logged runs was produced by the **synthetic MRI phantom fallback** (`generate_synthetic_mri_dataset`), generating 200 synthetic 2D grayscale-style images per class across 4 labels (**glioma**, **meningioma**, **pituitary**, **no_tumor**), for **800 images total** (see `reports/dataset_statistics.md`).

### Splitting Strategy:
- **Train Set**: 70% (560 images; 140 per class)
- **Validation Set**: 15% (120 images; 30 per class)
- **Test Set**: 15% (120 images; 30 per class; each image equals ~0.83 percentage points of overall accuracy)

---

## 2. Problem Statement
Deep learning classifiers for brain MRI analysis require transparent evaluation and interpretable visual attribution before any clinical exploration. CEREBRONET implements a modular 4-block CNN (`CerebroNetCNN`) paired with hook-based Grad-CAM visualization and automated experiment tracking. In the current snapshot, only synthetic-data smoke tests have been executed.

---

## 3. Model Architecture
The custom **CerebroNetCNN** architecture consists of 4 sequential convolutional blocks, global average pooling, and a 2-layer classifier (422,308 total and trainable parameters):

```
Input (224x224x3) 
  │
  ├── Block 1: Conv2D(3->32, k=3, p=1) -> BatchNorm -> ReLU -> MaxPool2D(2x2)
  ├── Block 2: Conv2D(32->64, k=3, p=1) -> BatchNorm -> ReLU -> MaxPool2D(2x2)
  ├── Block 3: Conv2D(64->128, k=3, p=1) -> BatchNorm -> ReLU -> MaxPool2D(2x2)
  └── Block 4: Conv2D(128->256, k=3, p=1) -> BatchNorm -> ReLU -> MaxPool2D(2x2)
  │
  ├── Global Average Pooling (GAP) -> Flatten to 256
  └── Classifier: Linear(256->128) -> ReLU -> Dropout(0.4) -> Linear(128->4)
```

---

## 4. Training Methodology (Logged Baseline Run)
- **Loss Function**: Cross-Entropy Loss
- **Optimization**: AdamW (`lr=0.001`, `weight_decay=0.01`)
- **Learning Rate Scheduler**: `ReduceLROnPlateau` (configured in `configs/base_config.yaml`)
- **Logged Execution**: 3 epochs on CPU (`logs/onconet.log`), ~47s per epoch

---

## 5. Main Model Evaluation Metrics (3-Epoch CPU Run on Synthetic Test Set, N=120)
The metrics below are derived from the logged evaluation outputs (`outputs/plots/custom_confusion_matrix.png`, `outputs/plots/error_analysis.png`, and `logs/onconet.log` Epoch 3):

- **Test Accuracy**: **75.00%** (90 / 120; 95% Wilson CI: **[66.56%, 81.89%]**)
- **Macro Precision**: **62.50%**
- **Macro Recall**: **75.00%**
- **Macro F1 Score**: **66.67%**
- **One-vs-Rest ROC-AUC (`outputs/plots/custom_roc_curve.png`)**: `1.000` per class on the synthetic template test set (reflecting probability ranking separation even where argmax thresholds collapsed for `meningioma`).

### Per-Class Metrics (from `outputs/plots/custom_confusion_matrix.png`):
| Class | Precision (95% Wilson CI) | Recall (95% Wilson CI) | F1 Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| glioma | 50.0% (37.74%–62.26%) | 100.0% (88.65%–100.00%) | 66.7% | 30 |
| meningioma | 0.0% (0/0 predictions) | 0.0% (0.00%–11.35%) | 0.0% | 30 |
| pituitary | 100.0% (88.65%–100.00%) | 100.0% (88.65%–100.00%) | 100.0% | 30 |
| no_tumor | 100.0% (88.65%–100.00%) | 100.0% (88.65%–100.00%) | 100.0% | 30 |

- **Error Analysis (`outputs/plots/error_analysis.png`)**: All 30 `meningioma` test images were misclassified as `glioma` (with ~53.7%–54.1% predicted probability across the displayed examples).

---

## 6. Hyperparameter Tuning Smoke Test (`--quick_run`, 1 Epoch on CPU)
Only 2 trials from the grid were run (`epochs=1`, `batch_size=32`, `lr=0.001`), so these results do not represent converged hyperparameter optimization:

| Rank | Optimizer | Learning Rate | Batch Size | Epochs | Val Accuracy | Val Loss |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | sgd | 0.001 | 32 | 1 | 50.00% | 1.3268 |
| 2 | adamw | 0.001 | 32 | 1 | 25.00% | 1.9516 |

---

## 7. Ablation Study Smoke Test (`--quick_run`, 1 Epoch on CPU)
Only 2 of the 4 configured ablation variants were executed (`logs/experiments.log`), each for **1 epoch on CPU**:

| Model Variant | Epochs | Validation Accuracy | Validation F1 Score | Validation Loss | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| No BatchNorm (`model_a`) | 1 | 25.0% | 10.0% | 1.3114 | Measured (1-epoch smoke test) |
| No Dropout (`model_b`) | — | — | — | — | **Not run** (skipped by `--quick_run`) |
| No Data Aug (`model_c`) | — | — | — | — | **Not run** (skipped by `--quick_run`) |
| Full Architecture (`model_d`) | 1 | 50.0% | 37.5% | 1.1008 | Measured (1-epoch smoke test) |

### Observed Notes:
- After 1 epoch on CPU, `Full Architecture` reached 50.0% validation accuracy (37.5% F1) vs. 25.0% (10.0% F1) for `No BatchNorm`.
- **Unmeasured variants**: `No Dropout` (`model_b`) and `No Data Aug` (`model_c`) were not executed in the logged run; their effects cannot be reported from this dataset/run.

---

## 8. Transfer Learning Comparison (`--quick_run`, CPU)
Comparison between the 3-epoch custom `CerebroNetCNN` baseline and a 1-epoch `efficientnet_b0` run (`resnet50` and `densenet121` were skipped by `--quick_run`):

| Model Architecture | Epochs | Test/Eval Accuracy | Test/Eval F1 Score | Total Parameters | Trainable Parameters |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CerebroNetCNN (Custom) | 3 | 75.0% | 66.7% | 422,308 | 422,308 |
| efficientnet_b0 | 1 | 80.0% | 77.5% | 4,172,032 | 164,484 |

> [!NOTE]
> In the logged run (`logs/experiments.log`), `efficientnet_b0` was validated directly on `test_loader` during `Trainer.fit()` (fixed in `run_experiments.py` for future runs to validate on `val_loader` and evaluate once on `test_loader`).

---

## 9. Explainability Observations (Grad-CAM on Synthetic Samples)
Direct inspection of the 4 generated Grad-CAM visualizations (`outputs/gradcam/custom_gradcam_*.png`) shows mixed and unstable attribution on the 3-epoch synthetic model:
- **Glioma (`custom_gradcam_glioma.png`)**: Predicted `glioma (64.0%)`. Heatmap peaks over the synthetic lesion region, accompanied by moderate activation along the outer image borders.
- **Meningioma (`custom_gradcam_meningioma.png`)**: **Misclassified as `glioma (53.8%)`**. Heatmap concentrates adjacent to the synthetic lesion and along the right border edge rather than isolating the lesion itself.
- **Pituitary (`custom_gradcam_pituitary.png`)**: Predicted `pituitary (47.9%)`, but the heatmap collapses to a **single corner pixel artifact** in the bottom-left background rather than highlighting the bottom synthetic lesion.
- **No Tumor (`custom_gradcam_no_tumor.png`)**: Predicted `no_tumor (91.3%)`. Heatmap is uniformly `0.000` across the entire frame.

---

## 10. Limitations
1. **Synthetic Data Only**: All current results come from 800 generated geometric phantom images rather than clinical MRI scans; model performance and Grad-CAM maps do not generalize to real radiology data.
2. **Tiny Test Set (`N = 120`)**: With 30 samples per class, each prediction changes overall accuracy by ~0.83% (95% Wilson CI for 75.00% spans 66.56%–81.89%).
3. **Unconverged Smoke Tests**: Experiments were run for 1 epoch (tuning/ablation/augmentation/transfer) or 3 epochs (custom baseline) on CPU using `--quick_run`, leaving several variants unmeasured.
4. **2D Slices & RGB Pretraining**: Evaluating isolated 2D slices with 3-channel ImageNet backbones omits 3D volumetric MRI context and introduces photographic-to-medical domain mismatch.

---

## 11. Next Steps
1. **Acquire & Evaluate on Real MRI Data**: Replace the synthetic fallback with a real, clinically curated Brain MRI dataset (and ensure patient-level splitting to prevent slice leakage).
2. **Run Full Multi-Epoch Experiments**: Execute `run_experiments.py` without `--quick_run` for converged epoch counts across all ablation, augmentation, and transfer variants, reporting confidence intervals on a larger held-out test set.
3. **Audit Grad-CAM Target Layers & Normalization**: Investigate border/corner artifacts observed in `custom_gradcam_pituitary.png` and `custom_gradcam_glioma.png`.
