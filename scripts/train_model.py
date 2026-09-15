"""Retrain a chosen model on the original local train split (opt-in, expensive)."""

import argparse
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handball_tracking.config import configure_runtime, ROOT, resolve_path
from handball_tracking.evaluation import dataset_definition


def main() -> None:
    """Start a new training run without overwriting the preserved checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["people", "ball", "court"])
    parser.add_argument("--weights", required=True, help="Existing local initialization checkpoint")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="retraining")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("Epochs and batch size must be positive")
    weights = resolve_path(args.weights)
    if not weights.is_file() or weights.stat().st_size < 1000:
        raise FileNotFoundError("Supply a real local checkpoint, not a Git LFS pointer")
    configure_runtime()
    from ultralytics import YOLO
    _, definition = dataset_definition(args.model)
    # Without a verified left/right keypoint permutation, horizontal flips would
    # assign semantic court labels to the wrong side of the image.
    definition.pop("flip_idx", None)
    output = ROOT / "outputs/training" / args.name
    output.mkdir(parents=True, exist_ok=True)
    data = output / "dataset.yaml"
    data.write_text(yaml.safe_dump(definition, sort_keys=False))
    model = YOLO(str(weights))
    expected_task = "pose" if args.model == "court" else "detect"
    if model.task != expected_task:
        raise ValueError(f"Training {args.model} requires a {expected_task} checkpoint")
    model.train(data=str(data), epochs=args.epochs, batch=args.batch,
                imgsz=args.image_size or (800 if args.model == "ball" else 640),
                device=args.device, workers=0, project=str(output), name="run",
                fliplr=0.0 if args.model == "court" else .5,
                mosaic=0.0 if args.model == "court" else 1.0, seed=0)


if __name__ == "__main__":
    main()
