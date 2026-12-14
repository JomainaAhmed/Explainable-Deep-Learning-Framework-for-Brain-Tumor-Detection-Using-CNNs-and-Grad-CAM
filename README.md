# CEREBRONET: Explainable Deep Learning Framework for Brain Tumor Detection

CerebroNet is an experimental, modular PyTorch framework for 4-class brain MRI slice classification and Grad-CAM visualization. It includes a custom 4-block Convolutional Neural Network (`CerebroNetCNN`), wrappers for transfer learning backbones (`ResNet50`, `EfficientNet-B0`, `DenseNet121`), a hook-based Grad-CAM implementation, and experiment-runner scripts.

> **Repository Status & Scope Note**
> - **Synthetic & smoke-test baseline**: The saved reports, logs, and plots currently under `reports/`, `logs/`, and `outputs/` were generated using the **synthetic MRI phantom fallback** (200 generated images per class; 800 total; 120 test images) and short CPU runs (3 epochs for the custom model; 1-epoch `--quick_run` smoke tests for tuning, ablation, augmentation, and transfer comparison). They are pipeline verification artifacts only and **not** clinical or real-MRI benchmarks.
> - **Local runtime folders**: `data/` and `checkpoints/` are ignored in `.gitignore` and generated locally when running `main.py --prepare` and `--train`.

---

## Key Features
- **Custom Neural Architecture**: A modular 4-block CNN (`CerebroNetCNN`) built in PyTorch, featuring configurable channels, batch normalization, and dropout.
- **Grad-CAM Explainability**: Hook-based Grad-CAM implementation (without third-party Grad-CAM libraries) that captures forward feature maps and backward gradients from the target convolutional layer to generate heatmap overlays.
- **Transfer Learning Suite**: Comparison pipeline for `ResNet50`, `EfficientNet-B0`, and `DenseNet121` backbones.
- **Automated Experiment Runners**:
  - **Hyperparameter Grid Search**: Sweeping learning rates, batch sizes, and optimizers.
  - **Ablation Studies**: Evaluating validation performance when Batch Normalization, Dropout, or Data Augmentation are removed.
  - **Augmentation Impact Analysis**: Evaluating individual transforms (rotations, flips, contrast, brightness, and Gaussian noise).
- **Synthetic Fallback for Pipeline Testing**: Supports downloading a dataset when available, with a synthetic phantom image generator fallback (2D geometric brain-like shapes) for offline pipeline smoke-testing.
- **Automated Reporting**: Generates ROC curves, Precision-Recall curves, confusion matrices, filter/activation plots, and Markdown experiment summaries.

---

## Repository Structure

```
CerebroNet/
├── configs/
│   ├── base_config.yaml           # Primary training/model settings
│   └── tuning_config.yaml         # Config for HP tuning, augmentations, and ablations
├── logs/                          # Execution and experiment logs from prior runs
├── notebooks/
│   └── demo_inference.ipynb       # Single-scan inference and Grad-CAM notebook
├── outputs/
│   ├── plots/                     # PR, ROC, learning curves, confusion matrix, error grids
│   ├── gradcam/                   # Grad-CAM heatmap overlays
│   └── features/                  # Conv filters and activation maps
├── reports/
│   ├── dataset_statistics.md      # Dataset split and pixel statistics report
│   ├── augmentation_experiment_report.md
│   └── research_report.md         # Experiment summary report
├── runs/                          # TensorBoard logs from ablation and augmentation runs
├── src/
│   ├── config.py                  # YAML configuration parser
│   ├── dataset.py                 # PyTorch Dataset & synthetic phantom generator
│   ├── transforms.py              # Albumentations transforms setup
│   ├── model.py                   # CerebroNetCNN and transfer learning architectures
│   ├── train.py                   # PyTorch trainer
│   ├── evaluate.py                # Test set evaluator & error analysis
│   ├── inference.py               # Single-scan inference & Grad-CAM visualizer CLI
│   ├── gradcam.py                 # Hook-based Grad-CAM class
│   ├── visualization.py           # Plotting utilities
│   ├── metrics.py                 # Scikit-learn metrics calculation
│   └── utils.py                   # Reproducibility seed, logging, and report builder
├── tests/                         # Unit tests
├── requirements.txt               # Python dependencies
├── main.py                        # CLI for prepare, train, evaluate, gradcam, and features
└── run_experiments.py             # CLI for HPO, ablations, augmentations, and transfer runs
```

---

## Installation & Setup

1. **Navigate to the Repository**:
   ```bash
   cd CerebroNet
   ```

2. **Set up Virtual Environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate       # Windows PowerShell/CMD
   source .venv/bin/activate    # Linux/MacOS
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage Guide

### 1. Data Preparation
Prepare the dataset splits and write the statistics report. Pass `--synthetic` to generate synthetic phantom images for pipeline verification:
```bash
python main.py --prepare --synthetic --num_samples 200
```
*Run without `--synthetic` to attempt downloading a real Brain MRI dataset (falling back to synthetic phantoms only if download fails).*

### 2. Model Training
Train `CerebroNetCNN` with settings from `configs/base_config.yaml`:
```bash
python main.py --train --model custom --epochs 15
```

### 3. Evaluation & Visual Metrics
Evaluate the saved model checkpoint on the test split, saving Confusion Matrix, ROC curves, PR curves, and an error-analysis collage:
```bash
python main.py --evaluate --model custom
```

### 4. Explainability (Grad-CAM)
Generate Grad-CAM grids (Original Image, Heatmap, Blended Overlay) for one test sample per class:
```bash
python main.py --gradcam --model custom
```
Outputs are saved to `outputs/gradcam/`.

### 5. Intermediate Features Visualization
Plot first-layer convolutional filters and intermediate activation feature maps:
```bash
python main.py --features --model custom
```
Plots are saved to `outputs/features/`.

### 6. Run Experiments Suite
Run a quick pipeline smoke test across tuning, ablation, augmentation, and transfer learning:
```bash
python run_experiments.py --epochs 1 --quick_run
```
For full multi-epoch experiments, omit `--quick_run` and pass an appropriate `--epochs` count (e.g., `--epochs 15`). Results are written to `reports/research_report.md` and `reports/augmentation_experiment_report.md`.

---

## Explainability: How Grad-CAM Works
CerebroNet registers PyTorch hooks directly on the target convolutional layer:
1. **Forward Hook**: Captures the feature map activation tensor $A$ of the target convolutional layer (e.g., Block 4's `Conv2d` layer).
2. **Backward Hook**: Captures the backpropagated gradient tensor $G = \frac{\partial Y^c}{\partial A}$ for target class $c$.
3. **Channel Weights**: Global-average-pools gradients across spatial dimensions to compute weights $\alpha_c^k$.
4. **Weighted ReLU Map**: Computes a weighted sum of feature maps followed by $\text{ReLU}$:
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_k \alpha_c^k A^k\right)$$
