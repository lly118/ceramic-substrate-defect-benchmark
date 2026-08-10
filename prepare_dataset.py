from __future__ import annotations

import argparse
import os
import shutil
from collections import Counter
from pathlib import Path


SPLITS = ("train", "val", "test")
EXPECTED_IMAGES = {"train": 2023, "val": 577, "test": 292}
EXPECTED_CLASSES = set(range(6))
CLASS_NAMES = (
    "adhesion",
    "scar",
    "spot",
    "uneven",
    "abnormal thickness",
    "edge defect",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the released dataset and create an Ultralytics-compatible view."
    )
    parser.add_argument("--source", type=Path, default=Path(r"D:\data\data"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "dataset_view",
    )
    return parser.parse_args()


def link_file(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        try:
            destination.symlink_to(source)
        except OSError:
            shutil.copy2(source, destination)


def validate_label(path: Path, counts: Counter[int]) -> None:
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_number}: expected 5 fields")
        class_id = int(fields[0])
        coordinates = [float(value) for value in fields[1:]]
        if class_id not in EXPECTED_CLASSES:
            raise ValueError(f"{path}:{line_number}: invalid class ID {class_id}")
        if any(value < 0.0 or value > 1.0 for value in coordinates):
            raise ValueError(f"{path}:{line_number}: coordinates must be normalized")
        counts[class_id] += 1


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    total_counts: Counter[int] = Counter()

    for split in SPLITS:
        image_source = source / "image" / split
        label_source = source / "lables" / "txt" / split
        image_output = output / "images" / split
        label_output = output / "labels" / split
        image_output.mkdir(parents=True, exist_ok=True)
        label_output.mkdir(parents=True, exist_ok=True)

        images = sorted(path for path in image_source.iterdir() if path.is_file())
        labels = sorted(label_source.glob("*.txt"))
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}

        if len(images) != EXPECTED_IMAGES[split]:
            raise ValueError(
                f"{split}: expected {EXPECTED_IMAGES[split]} images, found {len(images)}"
            )
        if image_stems != label_stems:
            missing = sorted(image_stems - label_stems)[:5]
            orphaned = sorted(label_stems - image_stems)[:5]
            raise ValueError(
                f"{split}: image/label mismatch; missing={missing}, orphaned={orphaned}"
            )

        split_counts: Counter[int] = Counter()
        for image in images:
            link_file(image, image_output / image.name)
        for label in labels:
            validate_label(label, split_counts)
            link_file(label, label_output / label.name)

        missing_classes = EXPECTED_CLASSES - set(split_counts)
        if missing_classes:
            raise ValueError(f"{split}: missing classes {sorted(missing_classes)}")
        total_counts.update(split_counts)
        print(
            f"{split}: images={len(images)}, instances={sum(split_counts.values())}, "
            f"classes={dict(sorted(split_counts.items()))}"
        )

    print(f"total: images={sum(EXPECTED_IMAGES.values())}, instances={sum(total_counts.values())}")
    print(f"Ultralytics-compatible dataset view: {output}")

    yaml_path = Path(__file__).resolve().parent / "dataset.yaml"
    yaml_lines = [
        f"path: {output.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    yaml_lines.extend(f"  {index}: {name}" for index, name in enumerate(CLASS_NAMES))
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="ascii")
    print(f"Dataset configuration: {yaml_path}")


if __name__ == "__main__":
    main()
