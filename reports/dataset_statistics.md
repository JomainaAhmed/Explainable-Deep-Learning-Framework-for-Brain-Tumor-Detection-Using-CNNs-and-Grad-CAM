# CEREBRONET Dataset Statistics Report

This report summarizes the distribution and statistics of the **synthetic phantom** MRI dataset generated during Stage 1 (`logs/onconet.log`, 200 generated images per class).

> **Note:** These counts reflect synthetic geometric phantom images used for pipeline testing, not real patient MRI scans. With 120 total test images (30 per class), each test sample represents ~0.83% of overall accuracy.

## Class Distribution Table

| Class      |   test |   train |   val |   Total |
|:-----------|-------:|--------:|------:|--------:|
| glioma     |     30 |     140 |    30 |     200 |
| meningioma |     30 |     140 |    30 |     200 |
| no_tumor   |     30 |     140 |    30 |     200 |
| pituitary  |     30 |     140 |    30 |     200 |

## Data Summary Details

- **Total Training Images**: 560
- **Total Validation Images**: 120
- **Total Test Images**: 120
- **Total Images**: 800
- **Calculated Image Mean (0-1 range)**: 0.1539
- **Calculated Image Std (0-1 range)**: 0.1643

### Splits Allocation percentages:
- Train: 70.0%
- Validation: 15.0%
- Test: 15.0%
