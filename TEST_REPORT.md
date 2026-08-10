# Local execution report

Date: 2026-08-10

## Dataset validation

- Source: `D:\data\data`
- Training: 2,023 images, 5,376 instances
- Validation: 577 images, 1,454 instances
- Test: 292 images, 859 instances
- Total: 2,892 images, 7,689 instances
- All image files have matching YOLO TXT labels.
- All coordinates are normalized to `[0, 1]`.
- Class IDs 0-5 occur in every subset.

## Tested software and hardware

- Python 3.11.13
- PyTorch 2.6.0+cu118
- torchvision 0.21.0+cu118
- Ultralytics 8.3.159
- NVIDIA GeForce RTX 2080 Ti

The manuscript reports an NVIDIA RTX 3080 Ti. This local run verifies software
and data compatibility only.

## Smoke-test configuration

Both `yolov8s.yaml` and `yolo11s.yaml` were initialized without pretrained
weights and completed the following pipeline:

1. One training epoch using 5% of the training subset.
2. AdamW optimizer with an initial learning rate of 0.001.
3. Input size 640 x 640 and batch size 16.
4. CUDA training, backward propagation, and checkpoint saving.
5. Evaluation on the complete independent test set of 292 images.

Both runs completed successfully. The smoke-test metrics are not manuscript
benchmark results because only one epoch and 5% of the training subset were used.
The full 300-epoch experiments were not rerun during this code-path check.
