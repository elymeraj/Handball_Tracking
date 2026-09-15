"""Generate the README video preview and measured-performance chart."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache/matplotlib"))
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from handball_tracking.config import ROOT


BACKGROUND = "#101820"
TEXT = "#edf2f4"
MUTED = "#9fb1bf"
CYAN = "#4dd6c7"
BLUE = "#75a7ff"


def save_performance_chart(path: Path) -> None:
    """Plot held-out mAP values from the versioned evaluation reports."""
    labels = ["People boxes", "Ball boxes", "Court box", "Court keypoints"]
    people = json.loads((ROOT / "reports/people_test_640_metrics.json").read_text())
    ball = json.loads((ROOT / "reports/ball_test_800_metrics.json").read_text())
    court = json.loads((ROOT / "reports/court_test_640_metrics.json").read_text())
    reports = [(people, "B"), (ball, "B"), (court, "B"), (court, "P")]
    map50 = np.array([report["metrics"][f"metrics/mAP50({task})"]
                      for report, task in reports])
    map5095 = np.array([report["metrics"][f"metrics/mAP50-95({task})"]
                        for report, task in reports])
    y = np.arange(len(labels))
    figure, ax = plt.subplots(figsize=(12.5, 6.8), facecolor=BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    ax.barh(y - 0.18, map50, height=0.30, color=CYAN, label="mAP50")
    ax.barh(y + 0.18, map5095, height=0.30, color=BLUE, label="mAP50–95")
    for values, offset in ((map50, -0.18), (map5095, 0.18)):
        for index, value in enumerate(values):
            ax.text(value + 0.014, index + offset, f"{value:.3f}", color=TEXT,
                    va="center", fontsize=10, fontweight="bold")
    ax.set_yticks(y, labels=labels, color=TEXT, fontsize=12)
    ax.set_xlim(0, 1.08)
    ax.invert_yaxis()
    ax.set_xlabel("mean Average Precision", color=MUTED, fontsize=11)
    ax.set_title("HELD-OUT MODEL PERFORMANCE", loc="left", color=TEXT,
                 fontsize=19, fontweight="bold", pad=18)
    ax.grid(axis="x", color="#334555", linewidth=0.8, alpha=0.75)
    ax.tick_params(axis="x", colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend = ax.legend(loc="lower right", frameon=False, fontsize=11)
    for label in legend.get_texts():
        label.set_color(TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor=BACKGROUND)
    plt.close(figure)


def _read_video_frames(video: Path, indices: list[int], width: int) -> list[Image.Image]:
    """Read selected frames once and resize with Lanczos sampling."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open demo video: {video}")
    wanted = set(indices)
    images: dict[int, Image.Image] = {}
    frame_index = 0
    while wanted:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index in wanted:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            height = round(image.height * width / image.width)
            images[frame_index] = image.resize((width, height), Image.Resampling.LANCZOS)
            wanted.remove(frame_index)
        frame_index += 1
    capture.release()
    if wanted:
        raise ValueError(f"Demo video ended before frames: {sorted(wanted)}")
    return [images[index] for index in indices]


def _global_palette(frames: list[Image.Image], colors: int = 224) -> Image.Image:
    """Learn one palette across the animation to limit color flicker."""
    thumb_width = frames[0].width // 4
    thumb_height = frames[0].height // 4
    columns = 4
    rows = int(np.ceil(len(frames) / columns))
    mosaic = Image.new("RGB", (thumb_width * columns, thumb_height * rows), BACKGROUND)
    for index, frame in enumerate(frames):
        thumb = frame.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        mosaic.paste(thumb, ((index % columns) * thumb_width, (index // columns) * thumb_height))
    return mosaic.quantize(colors=colors, method=Image.Quantize.MEDIANCUT,
                           dither=Image.Dither.NONE)


def save_demo_gif(video: Path, path: Path, width: int = 1120) -> None:
    """Create a sharp multi-scene preview under GitHub's inline-image limit."""
    segments = [(16, 64, 4), (300, 348, 4), (770, 802, 3)]
    indices = [index for start, stop, step in segments for index in range(start, stop + 1, step)]
    frames = _read_video_frames(video, indices, width)
    palette = _global_palette(frames)
    quantized = [frame.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
                 for frame in frames]
    quantized[0].save(
        path, save_all=True, append_images=quantized[1:], duration=145,
        loop=0, optimize=True, disposal=2,
    )


def main() -> None:
    """Regenerate the chart and, when requested, the animated video preview."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path,
                        default=ROOT / "output_videos/handball_tracking_demo.mp4")
    parser.add_argument("--skip-gif", action="store_true",
                        help="Generate only the chart without requiring the demo video")
    args = parser.parse_args()
    output = ROOT / "docs/assets"
    output.mkdir(parents=True, exist_ok=True)
    chart = output / "model_performance.png"
    save_performance_chart(chart)
    print(f"{chart.relative_to(ROOT)}: {chart.stat().st_size / 1024:.1f} KiB")
    if not args.skip_gif:
        preview = output / "demo_preview.gif"
        save_demo_gif(args.video.resolve(), preview)
        print(f"{preview.relative_to(ROOT)}: {preview.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
