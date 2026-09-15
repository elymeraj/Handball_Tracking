"""Visualize exported trajectories without running neural inference again."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handball_tracking.config import configure_runtime
configure_runtime()
import matplotlib.pyplot as plt
import pandas as pd
from handball_tracking.geometry import Court


def plot_trajectories(csv_path: Path, output: Path, scene: int = 0) -> None:
    """Draw metric trails for one scene, preserving separate track identities."""
    rows = pd.read_csv(csv_path)
    rows = rows[(rows.scene_id == scene) & rows.court_x_m.notna() & rows.observed]
    fig, ax = plt.subplots(figsize=(12, 6))
    for points, dashed in Court().lines():
        ax.plot(points[:, 0], points[:, 1], "--" if dashed else "-", color="gray", lw=1)
    for (kind, track_id), group in rows.groupby(["object_type", "track_id"]):
        ax.plot(group.court_x_m, group.court_y_m, lw=2 if kind == "ball" else .8,
                label=f"{kind} {track_id}", alpha=.85)
    ax.set(xlim=(-1, 41), ylim=(21, -1), aspect="equal", xlabel="Court x (m)", ylabel="Court y (m)",
           title=f"Observed projected trajectories / scene {scene}")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=7)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Parse a CSV and render a standalone analysis figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="outputs/demo/trajectories.csv")
    parser.add_argument("--output", default="outputs/demo/trajectories.png")
    parser.add_argument("--scene", type=int, default=0)
    args = parser.parse_args()
    plot_trajectories(Path(args.input), Path(args.output), args.scene)


if __name__ == "__main__":
    main()
