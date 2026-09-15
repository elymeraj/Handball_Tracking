"""Audit local assets or evaluate each complete held-out dataset split."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handball_tracking.config import ROOT, load_config, resolve_path
from handball_tracking.evaluation import audit_datasets, evaluate_model, model_inventory


def main() -> None:
    """Run requested checks and save machine-readable reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", choices=["people", "ball", "court", "all"], default="all")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    (ROOT / "reports").mkdir(exist_ok=True)
    if args.audit_only:
        datasets = audit_datasets()
        (ROOT / "reports/dataset_inventory.json").write_text(json.dumps(datasets, indent=2) + "\n")
        models = model_inventory(cfg, resolve_path("input_videos/video2.mp4"))
        (ROOT / "reports/model_inventory.json").write_text(json.dumps(models, indent=2) + "\n")
        print("Saved reports/dataset_inventory.json and reports/model_inventory.json")
    else:
        names = ["people", "ball", "court"] if args.model == "all" else [args.model]
        for name in names:
            result = evaluate_model(name, cfg, args.split, args.image_size)
            print(json.dumps({"model": name, "metrics": result["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
