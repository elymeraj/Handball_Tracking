"""Inspect video metadata, extract sampled frames, and optionally convert a clip."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from handball_tracking.video import video_info, iter_frames, VideoWriter
from handball_tracking.config import resolve_path


def main() -> None:
    """Export video samples with source frame indices and original FPS."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="outputs/frames")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float)
    parser.add_argument("--every", type=int, default=25)
    parser.add_argument("--clip-output")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if args.every < 1:
        parser.error("--every must be positive")
    source, output = resolve_path(args.input), resolve_path(args.output_dir)
    info = video_info(source)
    print(json.dumps(info.to_dict(), indent=2))
    if args.metadata_only:
        return
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        writer = None
        if args.clip_output:
            destination = resolve_path(args.clip_output)
            if destination.resolve() == source.resolve():
                raise ValueError("Clip output must differ from the source")
            writer = stack.enter_context(VideoWriter(destination, info.fps, (info.width, info.height)))
        for frame_index, frame in iter_frames(source, args.start, args.end):
            if frame_index % args.every == 0:
                if not cv2.imwrite(str(output / f"frame_{frame_index:06d}.jpg"), frame):
                    raise OSError("Frame export failed")
            if writer:
                writer.write(frame)


if __name__ == "__main__":
    main()
