"""Local dataset audits and reproducible held-out Ultralytics evaluation."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import time

import yaml
from PIL import Image

from .config import ROOT, configure_runtime, resolve_path

DATASETS = {
    "people": "training/Handball_Player_Detection-2/data.yaml",
    "ball": "training/handball-ballon-13/data.yaml",
    "court": "training/handball-pitch-points-6/data.yaml",
}


def sha256(path: Path) -> str:
    """Hash file contents in bounded memory for reproducibility."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_definition(name: str, require_local: bool = True) -> tuple[Path, dict]:
    """Resolve a nested Roboflow export and optionally require downloaded splits."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")
    path = resolve_path(DATASETS[name])
    data = yaml.safe_load(path.read_text())
    data["path"] = str(path.parent.resolve())
    for split, directory in (("train", "train"), ("val", "valid"), ("test", "test")):
        data[split] = str(path.parent / path.parent.name / directory / "images")
    data["nc"] = len(data["names"])
    missing = [data[split] for split in ("train", "val", "test")
               if not Path(data[split]).is_dir()]
    if require_local and missing:
        raise FileNotFoundError(
            f"Local {name} dataset is not installed. Download the exact Roboflow "
            f"version and layout documented in docs/DATASETS.md. Missing: {missing[0]}")
    return path, data


def audit_datasets() -> dict:
    """Count images, dimensions, instances, malformed labels and exact leakage."""
    report = {}
    for name in DATASETS:
        source, data = dataset_definition(name)
        result = {"yaml": str(source.relative_to(ROOT)), "names": data["names"],
                  "roboflow": data.get("roboflow"), "splits": {}}
        hashes = {}
        for split in ("train", "val", "test"):
            directory = Path(data[split])
            images = sorted(p for p in directory.iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"})
            sizes, instances, visibility = Counter(), Counter(), Counter()
            invalid, missing, empty = [], [], 0
            split_hashes = set()
            for image in images:
                with Image.open(image) as img:
                    sizes[f"{img.width}x{img.height}"] += 1
                split_hashes.add(sha256(image))
                label = directory.parent / "labels" / (image.stem + ".txt")
                if not label.exists():
                    missing.append(image.name)
                    continue
                rows = label.read_text().splitlines()
                empty += not bool(rows)
                for row in rows:
                    values = list(map(float, row.split()))
                    expected = 116 if name == "court" else 5
                    if len(values) != expected or int(values[0]) not in range(len(data["names"])):
                        invalid.append(label.name)
                        continue
                    if not all(0 <= v <= 1 for v in values[1:5]):
                        invalid.append(label.name)
                    instances[str(int(values[0]))] += 1
                    if name == "court":
                        visibility.update(str(int(v)) for v in values[7::3])
            hashes[split] = split_hashes
            result["splits"][split] = {"images": len(images), "sizes": dict(sizes),
                "instances": dict(instances), "missing_labels": missing, "invalid_labels": invalid,
                "empty_labels": empty, "visibility": dict(visibility)}
        result["exact_image_overlap"] = {f"{a}_{b}": len(hashes[a] & hashes[b])
                                         for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
        report[name] = result
    return report


def model_inventory(config: dict, sample: Path) -> list[dict]:
    """Load every repository checkpoint and run one real-frame prediction."""
    configure_runtime()
    import cv2
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(config["runtime"]["threads"])
    cap = cv2.VideoCapture(str(sample))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"No sample frame: {sample}")
    report = []
    for path in [*sorted((ROOT / "models").glob("*.pt")), *sorted(ROOT.glob("*.pt"))]:
        record = {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
                  "sha256": sha256(path)}
        with path.open("rb") as stream:
            pointer = stream.read(80).startswith(b"version https://git-lfs.github.com/spec/")
        if pointer:
            record.update(status="git_lfs_pointer", inference_verified=False)
            report.append(record)
            continue
        model = YOLO(str(path))
        args = model.ckpt.get("train_args", {})
        result = model.predict(frame, imgsz=args.get("imgsz", 640), device="cpu", verbose=False)[0]
        record.update(status="loaded", task=model.task, classes=model.names,
                      architecture=model.model.yaml.get("yaml_file") or args.get("model"),
                      parameters=sum(p.numel() for p in model.model.parameters()),
                      keypoint_shape=getattr(model.model.model[-1], "kpt_shape", None),
                      training={k: args.get(k) for k in ("model", "data", "imgsz", "epochs", "batch", "fliplr")},
                      checkpoint_training_metrics=model.ckpt.get("train_metrics"),
                      inference_verified=True, sample_boxes=len(result.boxes),
                      sample_image_size=list(frame.shape[:2]), speed_ms=result.speed)
        report.append(record)
    return report


def evaluate_model(name: str, config: dict, split: str = "test", image_size: int | None = None) -> dict:
    """Evaluate the full official held-out split; never silently sample train data."""
    if split not in {"val", "test"}:
        raise ValueError("Evaluation only supports val or test")
    configure_runtime()
    import torch
    import ultralytics
    from ultralytics import YOLO
    torch.set_num_threads(config["runtime"]["threads"])
    _, data = dataset_definition(name)
    cfg = config["models"][name]
    size = image_size or cfg["image_size"]
    output = ROOT / "reports" / "evaluation" / f"{name}_{split}_{size}"
    output.mkdir(parents=True, exist_ok=True)
    data_path = output / "dataset.yaml"
    data_path.write_text(yaml.safe_dump(data, sort_keys=False))
    model = YOLO(str(resolve_path(cfg["path"])))
    if list(model.names.values()) != data["names"]:
        raise ValueError("Model class names do not match the dataset")
    start = time.perf_counter()
    validators = []

    def capture_validator(**kwargs):
        """Retain the version-specific validator for its confusion matrix."""
        validator = model._smart_load("validator")(**kwargs)
        validators.append(validator)
        return validator

    metrics = model.val(validator=capture_validator, data=str(data_path), split=split, imgsz=size, batch=1,
                        device=config["runtime"]["device"], workers=0, plots=True,
                        project=str(output), name="plots", exist_ok=True, verbose=False)
    per_class = []
    for i, class_id in enumerate(metrics.box.ap_class_index):
        p, r, ap50, ap = metrics.box.class_result(i)
        per_class.append({"class_id": int(class_id), "class_name": model.names[int(class_id)],
                          "precision": float(p), "recall": float(r),
                          "mAP50": float(ap50), "mAP50_95": float(ap)})
    report = {"model": name, "split": split, "image_size": size,
              "images": len(list(Path(data[split]).glob("*.jpg"))),
              "checkpoint_sha256": sha256(resolve_path(cfg["path"])),
              "metrics": {k: float(v) for k, v in metrics.results_dict.items()},
              "per_class_box_metrics": per_class,
              "confusion_matrix": validators[0].confusion_matrix.matrix.tolist(),
              "speed_ms": metrics.speed, "wall_seconds": time.perf_counter() - start,
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "ultralytics": ultralytics.__version__, "device": config["runtime"]["device"]},
              "provenance": "newly_computed_on_local_official_split"}
    (ROOT / "reports" / f"{name}_{split}_{size}_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
