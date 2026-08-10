# Ceramic-substrate YOLO benchmarks

This folder reproduces the manuscript benchmark configuration for YOLOv8s and
YOLO11s. Both models are initialized from their YAML definitions, without
pretrained weights.

## Tested environment

- Python 3.11.13
- PyTorch 2.6.0+cu118
- torchvision 0.21.0+cu118
- Ultralytics 8.3.159
- Windows 11
- NVIDIA GeForce RTX 2080 Ti (code verification only)

The manuscript reports experiments on an RTX 3080 Ti. Results generated on the
RTX 2080 Ti should therefore be treated as a code-path check, not an exact
reproduction of the reported benchmark.

Install the CUDA build of PyTorch first, followed by the pinned Ultralytics
version:

```powershell
pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Prepare the released folder structure

The released data use `image/` and `lables/txt/`. Ultralytics expects sibling
`images/` and `labels/` directories. The preparation script validates all labels
and creates a local compatible view using hard links where possible; it does not
modify the source dataset.

```powershell
python prepare_dataset.py --source D:\data\data
```

This command also creates the local `dataset.yaml`. The committed
`dataset.example.yaml` documents the expected format without exposing a
machine-specific absolute path.

## Smoke test

```powershell
python train_benchmarks.py --model both --smoke --workers 0
```

## Full benchmark

```powershell
python train_benchmarks.py --model both --epochs 300 --batch 16 --imgsz 640
```

The training settings are AdamW, initial learning rate 0.001, input size 640,
batch size 16, and 300 epochs. `lrf=1.0`, `cos_lr=False`, and
`warmup_epochs=0.0` keep the learning rate constant, matching the manuscript
statement that no learning-rate schedule was used. Test metrics are calculated
using the independent test split.
