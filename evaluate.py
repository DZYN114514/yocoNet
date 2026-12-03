from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image
from sklearn.metrics import roc_auc_score

from dataset import Box, CLASSES, DEFAULT_MANIFEST, pixel_box, read_dataset
from predict import add_model_args, model_from_args


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def intersection_over_union(a: Box, b: Box) -> float:
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area_a + area_b - overlap)


def score(rows: list[dict]) -> dict:
    matched = [row for row in rows if row["matched"]]
    matched_correct = [row for row in matched if row["prediction"] == row["true_label"]]
    counts_by_class = {}
    for label in CLASSES:
        total = sum(row["true_label"] == label for row in rows)
        localized = sum(row["true_label"] == label for row in matched)
        correct = sum(row["true_label"] == label for row in matched_correct)
        counts_by_class[label] = {
            "images": total,
            "localized": localized,
            "localized_and_correct": correct,
            "end_to_end_correct_rate": correct / total,
        }

    labels = [CLASSES[row["true_label"]] for row in matched]
    auc = None
    if len(set(labels)) == 2:
        auc = float(roc_auc_score(labels, [row["malignant_probability"] for row in matched]))

    return {
        "images": len(rows),
        "no_detection": sum(row["prediction"] is None for row in rows),
        "detected_but_unmatched": sum(row["prediction"] is not None and not row["matched"] for row in rows),
        "correctly_localized": len(matched),
        "localization_recall": len(matched) / len(rows),
        "localized_and_correct": len(matched_correct),
        "end_to_end_correct_rate": len(matched_correct) / len(rows),
        "classification_on_localized_only": {
            "images": len(matched),
            "accuracy": len(matched_correct) / len(matched) if matched else None,
            "auc": auc,
        },
        "by_true_class": counts_by_class,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate the full cascade on the manifest's shared test split.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, required=True, help="New report directory")
    parser.add_argument("--match-iou", type=float, default=0.50, help="Minimum IoU for correct localization")
    add_model_args(parser)
    args = parser.parse_args()
    if not 0 < args.match_iou <= 1:
        parser.error("--match-iou must be in (0, 1]")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    test = [example for example in read_dataset(args.data, args.manifest) if example.split == "test"]
    cascade = model_from_args(args)
    rows = []
    for example in test:
        with Image.open(example.image) as opened:
            image = opened.convert("RGB")
        ground_truth = pixel_box(example.box, *image.size)
        prediction = cascade.predict(image)
        iou = intersection_over_union(ground_truth, prediction.box_xyxy) if prediction else None
        rows.append({
            "image": example.image.name,
            "true_label": example.label,
            "prediction": prediction.label if prediction else None,
            "malignant_probability": prediction.malignant_probability if prediction else None,
            "detection_confidence": prediction.detection_confidence if prediction else None,
            "ground_truth_xyxy": ground_truth,
            "detected_xyxy": prediction.box_xyxy if prediction else None,
            "iou": iou,
            "matched": iou is not None and iou >= args.match_iou,
        })

    report = {
        "split": "test",
        "manifest": {"file": args.manifest.name, "sha256": sha256(args.manifest)},
        "weights": {"file": args.weights.name, "sha256": sha256(args.weights)},
        "device": str(cascade.device),
        "thresholds": {"detection": args.conf, "malignancy": args.threshold, "match_iou": args.match_iou},
        **score(rows),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "test_predictions.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
