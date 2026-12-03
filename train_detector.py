import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from dataset import DEFAULT_MANIFEST, PROJECT, read_dataset, write_detector_config


def main():
    parser = argparse.ArgumentParser(description="Train YOLO26n on the shared train/validation split.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--initial-weights", type=Path, default=PROJECT / "initialization" / "yolo26n.pt")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. 0 or cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    examples = read_dataset(args.data, args.manifest)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.manifest, output / "split_manifest.csv")
    data = write_detector_config(examples, output / "dataset_config")
    model = YOLO(str(args.initial_weights.resolve()), task="detect")
    model.train(
        data=str(data), epochs=args.epochs, imgsz=512, batch=args.batch, workers=args.workers,
        device=args.device, seed=args.seed, single_cls=True, cache=False, plots=False,
        project=str(output), name="detector",
    )


if __name__ == "__main__":
    main()
