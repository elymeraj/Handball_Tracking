"""YOLO inference with checked task metadata and optional content-addressed cache."""

import hashlib
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .config import configure_runtime, resolve_path
from .evaluation import sha256

LOG = logging.getLogger(__name__)


class Detectors:
    """Load the three trained models once and expose JSON-compatible predictions."""

    def __init__(self, config: dict):
        """Check checkpoint types and configure a CPU or available accelerator."""
        configure_runtime()
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(config["runtime"]["threads"])
        self.config = config
        device = config["runtime"]["device"]
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            LOG.warning("MPS is unavailable; using CPU")
            device = "cpu"
        self.device = device
        self.models = {}
        for name in ("people", "ball", "court"):
            path = resolve_path(config["models"][name]["path"])
            if not path.is_file() or path.stat().st_size < 1000:
                raise FileNotFoundError(f"Missing checkpoint or Git LFS pointer: {path}")
            model = YOLO(str(path))
            if model.task != ("pose" if name == "court" else "detect"):
                raise ValueError(f"Wrong YOLO task for {name}: {model.task}")
            self.models[name] = model
        if self.models["people"].names != {0: "Goalkeeper", 1: "Player", 2: "Referee"}:
            raise ValueError("People checkpoint does not have the expected class mapping")
        if self.models["ball"].names != {0: "ballon"}:
            raise ValueError("Ball checkpoint does not have the expected class mapping")
        if list(self.models["court"].model.model[-1].kpt_shape) != [37, 3]:
            raise ValueError("Court checkpoint must have 37 landmark triples")

    def predict(self, frames: list[np.ndarray]) -> list[dict]:
        """Run bounded batches, scaling stretched court coordinates back to pixels."""
        output = [{"people": [], "ball": [], "keypoints": None} for _ in frames]
        for name, model in self.models.items():
            settings = self.config["models"][name]
            size = settings["image_size"]
            # The court dataset used square stretching. Match that preprocessing.
            source = [cv2.resize(f, (size, size)) for f in frames] if name == "court" else frames
            kwargs = dict(imgsz=size, conf=settings["confidence"], iou=self.config["models"]["nms_iou"],
                          device=self.device, verbose=False, agnostic_nms=False)
            try:
                results = model.predict(source, **kwargs)
            except (RuntimeError, NotImplementedError):
                if self.device != "mps":
                    raise
                LOG.warning("MPS inference failed; retrying this batch on CPU", exc_info=True)
                self.device = "cpu"
                results = model.predict(source, **{**kwargs, "device": "cpu"})
            for i, result in enumerate(results):
                if name == "court":
                    if result.keypoints is not None and len(result.boxes):
                        best = int(result.boxes.conf.argmax())
                        keypoints = result.keypoints.data[best].cpu().numpy().copy()
                        keypoints[:, :2] *= [frames[i].shape[1] / size, frames[i].shape[0] / size]
                        output[i]["keypoints"] = keypoints.tolist()
                else:
                    output[i][name] = [
                        {"bbox": [float(x) for x in box], "confidence": float(conf), "class_id": int(cls)}
                        for box, conf, cls in zip(result.boxes.xyxy.cpu().numpy(),
                                                 result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy())]
        return output


class DetectionCache:
    """Explicit opt-in cache keyed by content, model settings and preprocessing."""

    def __init__(self, directory: Path, video: Path, config: dict):
        """Fingerprint the input and weights, preventing reuse after any change."""
        import ultralytics
        signature = {"schema": 2, "preprocessing": "court_square_stretch",
                     "video": sha256(video), "models": config["models"],
                     "device": config["runtime"]["device"], "ultralytics": ultralytics.__version__,
                     "weights": {name: sha256(resolve_path(config["models"][name]["path"]))
                                 for name in ("people", "ball", "court")}}
        key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        self.directory = directory / key
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "manifest.json").write_text(json.dumps(signature, indent=2) + "\n")

    def read(self, index: int) -> dict | None:
        """Read only a complete cache record; missing frames require inference."""
        path = self.directory / f"{index:08d}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def write(self, index: int, predictions: dict) -> None:
        """Atomically store raw inference without mixing it with track state."""
        path = self.directory / f"{index:08d}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(predictions, allow_nan=False))
        temporary.replace(path)
