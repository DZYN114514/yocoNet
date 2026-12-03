from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw

from dataset import IMAGE_SUFFIXES
from network import DEFAULT_CONFIDENCE, DEFAULT_THRESHOLD, DEFAULT_WEIGHTS, Lesion, Predictor


def add_model_args(parser: argparse.ArgumentParser):
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Unified network checkpoint")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE, help="Minimum detection confidence")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Malignancy probability threshold")


def model_from_args(args: argparse.Namespace) -> Predictor:
    return Predictor(args.weights, args.device, args.conf, args.threshold)


def find_images(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
        return [source]
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    raise ValueError(f"Expected a supported image or image directory: {source}")


def draw_result(image: Image.Image, lesion: Lesion | None, target: Path):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    if lesion is None:
        caption = "No lesion detected"
    else:
        color = "#ff6466" if lesion.label == "malignant" else "#51edaa"
        draw.rectangle(lesion.box_xyxy, outline=color, width=max(2, image.width // 320))
        caption = f"{lesion.label} | P(malignant) {lesion.malignant_probability:.3f}"
    bounds = draw.textbbox((10, 8), caption)
    draw.rectangle((0, 0, bounds[2] + 8, bounds[3] + 5), fill="#141414")
    draw.text((10, 8), caption, fill="white")
    canvas.save(target)


def main():
    parser = argparse.ArgumentParser(description="Return an annotated ultrasound image and benign/malignant result.")
    parser.add_argument("--source", type=Path, required=True, help="An image or a directory of images")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    add_model_args(parser)
    args = parser.parse_args()
    paths = find_images(args.source)
    if not paths:
        parser.error("No supported images found")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    cascade = model_from_args(args)
    rows = []
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "overlays").mkdir()

    failures = 0
    for path in paths:
        try:
            with Image.open(path) as opened:
                image = opened.convert("RGB")
        except (OSError, ValueError) as error:
            rows.append({"image": path.name, "status": "image_error", "error": str(error), "lesion": None})
            failures += 1
            continue

        lesion = cascade.predict(image)
        row = {
            "image": path.name,
            "status": "classified" if lesion else "no_detection",
            "lesion": asdict(lesion) if lesion else None,
        }
        overlay = Path("overlays") / (path.name + ".png")
        draw_result(image, lesion, args.output / overlay)
        row["overlay"] = overlay.as_posix()
        rows.append(row)
        if len(paths) == 1:
            print(f"{path.name}: {lesion.label} (P(malignant)={lesion.malignant_probability:.4f})"
                  if lesion else f"{path.name}: no lesion detected")

    report = {
        "device": str(cascade.device),
        "weights": args.weights.name,
        "detection_confidence_threshold": args.conf,
        "malignancy_threshold": args.threshold,
        "images": rows,
    }
    target = args.output / "predictions.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} results to {target} ({failures} image errors)")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
