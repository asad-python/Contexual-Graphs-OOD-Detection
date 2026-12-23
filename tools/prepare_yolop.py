"""Fetch the pinned official YOLOP source and pretrained BDD100K weights."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

REVISION = "8d8f68df318c71f01d6f813c024df646c7d1978f"
ARCHIVE = f"https://codeload.github.com/hustvl/YOLOP/zip/{REVISION}"
WEIGHTS = f"https://raw.githubusercontent.com/hustvl/YOLOP/{REVISION}/weights/End-to-end.pth"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".video-tools/yolop"))
    args = parser.parse_args()
    metadata_file = args.output / "source_revision.json"
    weights = args.output / "weights/End-to-end.pth"
    if metadata_file.exists():
        metadata = json.loads(metadata_file.read_text())
        if metadata.get("commit") != REVISION:
            raise ValueError(f"A different source revision already exists in {args.output}")
        if weights.is_file() and weights.stat().st_size == 95_756_827:
            print(f"Pinned YOLOP source and weights already present: {args.output}")
            return
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Downloading official YOLOP revision {REVISION}", flush=True)
    with urlopen(ARCHIVE, timeout=120) as response:
        archive = ZipFile(io.BytesIO(response.read()))
    files = 0
    for member in archive.infolist():
        parts = Path(member.filename).parts
        if member.is_dir() or len(parts) < 2 or ".." in parts:
            continue
        relative = Path(*parts[1:])
        if relative.suffix not in {".py", ".yaml", ".yml", ".md"} and relative.name not in {
                "LICENSE", "requirements.txt", "CMakeLists.txt"}:
            continue
        destination = args.output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(archive.read(member))
        files += 1
    weights.parent.mkdir(parents=True, exist_ok=True)
    temporary = weights.with_suffix(".download")
    print("Downloading official BDD100K End-to-end weights", flush=True)
    with urlopen(WEIGHTS, timeout=120) as response, temporary.open("wb") as handle:
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
    if temporary.stat().st_size != 95_756_827:
        raise ValueError("Unexpected official checkpoint size; incomplete download retained as .download")
    temporary.replace(weights)
    metadata = {"repository": "https://github.com/hustvl/YOLOP", "commit": REVISION,
                "source_archive": ARCHIVE, "files": files, "weights_url": WEIGHTS}
    metadata_file.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Ready: {args.output}")


if __name__ == "__main__":
    main()
