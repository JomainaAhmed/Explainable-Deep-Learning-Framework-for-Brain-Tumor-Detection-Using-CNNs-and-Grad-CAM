# CEREBRONET Data Augmentation Impact Analysis

This study evaluates individual image augmentation transforms on validation performance of `CerebroNetCNN` using the **synthetic phantom dataset** (560 train / 120 val images).

- **Run Configuration**: `epochs=1`, `quick_run=True`, `device=cpu` (from `logs/experiments.log`).

### Experiment Results Table:

| augmentation | val_loss | val_accuracy | val_f1 |
|:-------------|---------:|-------------:|-------:|
| rotation     |  1.83036 |         0.50 |  0.375 |
| none         |  1.06383 |         0.50 |  0.333 |
| noise        |  2.50950 |         0.25 |  0.100 |

### Measured Summary:
- Only `rotation`, `none`, and `noise` were run under `--quick_run` for **1 epoch on CPU**; `horizontal_flip`, `vertical_flip`, `contrast`, and `brightness` were skipped and remain **unmeasured**.
- In this 1-epoch smoke test, `rotation` matched `none` in validation accuracy (`0.50`) with slightly higher validation F1 (`0.375` vs. `0.333`) but higher validation loss (`1.8304` vs. `1.0638`), while `noise` degraded validation accuracy to `0.25` (`0.100` F1).
- Multi-epoch training on real MRI data is required before drawing conclusions about augmentation effectiveness.
