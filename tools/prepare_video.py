"""Trim one continuous incident and create a timestamped contact sheet."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw


def contact_sheet(video, output, every=1.0):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot decode {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise RuntimeError("Invalid source frame rate")
    step = max(1, round(fps * every))
    tiles, index = [], 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image.thumbnail((320, 180))
                tile = Image.new("RGB", (320, 205), "white")
                tile.paste(image, (0, 0))
                ImageDraw.Draw(tile).text((8, 185), f"{index / fps:.2f}s", fill="black")
                tiles.append(tile)
            index += 1
    finally:
        capture.release()
    if not tiles:
        raise RuntimeError("No video frames decoded")
    columns = min(5, len(tiles))
    sheet = Image.new("RGB", (columns * 320, ((len(tiles) + columns - 1) // columns) * 205), "#dddddd")
    for j, tile in enumerate(tiles):
        sheet.paste(tile, ((j % columns) * 320, (j // columns) * 205))
    sheet.save(output)
    return {"decoded_frames": index, "fps": fps, "duration_seconds": index / fps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float)
    args = parser.parse_args()
    if args.start < 0 or (args.end is not None and args.end <= args.start):
        parser.error("Require 0 <= start < end")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
               "-n", "-i", str(args.input), "-ss", str(args.start)]
    if args.end is not None:
        command.extend(["-t", str(args.end - args.start)])
    command.extend(["-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264",
                    "-preset", "fast", "-crf", "20", "-c:a", "aac",
                    "-movflags", "+faststart", str(args.output)])
    subprocess.run(command, check=True)
    info = contact_sheet(args.output, args.output.with_suffix(".contact.jpg"))
    info.update({"input": str(args.input), "start_seconds": args.start, "end_seconds": args.end})
    args.output.with_suffix(".clip.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
