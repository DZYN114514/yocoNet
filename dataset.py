import csv
import json
from dataclasses import dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = PROJECT / "splits" / "dataset_a.csv"
CLASSES = {"benign": 0, "malignant": 1}
SPLITS = ("train", "validation", "test")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Example:
    split: str
    image: Path
    label: str
    box: Box


def read_dataset(root: Path, manifest: Path) -> list[Example]:
    images = root / "images"
    labels = root / "labels"
    if not images.is_dir() or not labels.is_dir():
        raise ValueError(f"Expected an images/ and labels/ directory under {root}")

    examples, seen = [], set()
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            split, name, label = row["split"], row["image"], row["label"]
            image = images / name
            if (split not in SPLITS or label not in CLASSES or image.suffix.lower() not in IMAGE_SUFFIXES
                    or name != image.name or "/" in name or "\\" in name or image.stem.casefold() in seen):
                raise ValueError(f"Invalid or duplicate manifest row: {row}")
            if not image.is_file():
                raise FileNotFoundError(image)
            seen.add(image.stem.casefold())
            path = labels / (image.stem + ".txt")
            fields = [line.split() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            if len(fields) != 1 or len(fields[0]) != 5 or fields[0][0] not in {"0", "1"}:
                raise ValueError(f"Expected one YOLO box in {path}")
            if int(fields[0][0]) != CLASSES[label]:
                raise ValueError(f"Manifest class does not match the label in {path}")
            cx, cy, width, height = map(float, fields[0][1:])
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
                raise ValueError(f"Invalid normalized box in {path}")
            examples.append(Example(split, image, label, (cx, cy, width, height)))

    for split in SPLITS:
        if {example.label for example in examples if example.split == split} != set(CLASSES):
            raise ValueError(f"The {split} split must contain both classes")
    return examples


def pixel_box(box: Box, width: int, height: int) -> Box:
    cx, cy, bw, bh = box
    return (
        max(0.0, (cx - bw / 2) * width), max(0.0, (cy - bh / 2) * height),
        min(width, (cx + bw / 2) * width), min(height, (cy + bh / 2) * height),
    )


def write_detector_config(examples: list[Example], destination: Path) -> Path:
    """Point YOLO at split-specific lists of the original image paths."""
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for split in ("train", "validation"):
        (destination / f"{split}.txt").write_text(
            "".join(f"{example.image.resolve().as_posix()}\n" for example in examples if example.split == split),
            encoding="utf-8",
        )
    (destination / "data.yaml").write_text(
        f"path: {json.dumps(destination.as_posix(), ensure_ascii=False)}\n"
        "train: train.txt\nval: validation.txt\nnames:\n  0: nodule\n",
        encoding="utf-8",
    )
    return destination / "data.yaml"
