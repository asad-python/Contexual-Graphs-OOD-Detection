"""Save the public Storyful playback of the flying-mattress dashcam clip."""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin


SOURCE_URL = "https://video.storyful.com/record/33322"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def download(output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Already downloaded: {output}")
    html = fetch(SOURCE_URL).decode("utf-8")
    match = re.search(r'iwPlayer\.options\["ImagenPlayer"\]=\s*(\{.*?\});', html)
    if match is None:
        raise RuntimeError("The public player configuration was not found.")
    options = json.loads(match.group(1))
    stream_url = options["url"] + options.get("signature", "")
    manifest = fetch(stream_url).decode("utf-8")
    if "#EXT-X-KEY" in manifest or "#EXT-X-STREAM-INF" in manifest:
        raise RuntimeError("Expected a single, unencrypted public playback playlist.")
    if "#EXT-X-ENDLIST" not in manifest:
        raise RuntimeError("Expected a complete video-on-demand playlist.")
    segments = [line.strip() for line in manifest.splitlines()
                if line.strip() and not line.startswith("#")]
    if not segments:
        raise RuntimeError("No playback segments were found.")
    duration = sum(float(v) for v in re.findall(r"#EXTINF:([\d.]+)", manifest))
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    try:
        with partial.open("wb") as handle:
            for index, segment in enumerate(segments, 1):
                handle.write(fetch(urljoin(stream_url, segment)))
                print(f"Downloaded segment {index}/{len(segments)}", flush=True)
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    metadata = {
        "source_url": SOURCE_URL,
        "title": "Dramatic Moment Mattress Flies Off Truck Captured on Dashcam",
        "credit": "Tina Callahan via Storyful",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": duration,
        "source_fps": options.get("rate"),
        "file": output.name,
        "bytes": output.stat().st_size,
        "version": "Public playback stream; source watermark retained",
    }
    output.with_suffix(".source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {output} ({duration:.3f}s, {output.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("data/videos/flying_mattress/source.ts"))
    args = parser.parse_args()
    download(args.output)


if __name__ == "__main__":
    main()
