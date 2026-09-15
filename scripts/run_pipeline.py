"""Run streaming handball analysis and export an annotated video and CSV data."""

import argparse
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handball_tracking.config import load_config
from handball_tracking.pipeline import run_pipeline


def main() -> None:
    """Parse paths and clip bounds without modifying source code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", default="input_videos/video2.mp4")
    parser.add_argument("--output", default="output_videos/handball_analysis.mp4")
    parser.add_argument("--output-dir")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--device", choices=["cpu", "mps", "auto"])
    parser.add_argument("--cache", help="Opt-in inference cache directory")
    parser.add_argument("--calibration", help="Optional video-specific manual seed YAML")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = load_config(args.config)
    if args.device:
        config["runtime"]["device"] = args.device
    run_pipeline(config, args.input, args.output, args.output_dir, args.start, args.end,
                 args.max_frames, args.cache, args.calibration)


if __name__ == "__main__":
    main()
