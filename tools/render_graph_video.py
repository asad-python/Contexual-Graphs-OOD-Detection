"""Render saved VGAE results with directed graph arrows and relative score colours."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from video_inference import annotate, graph_edges_for_boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label-style", choices=["scores", "ids", "none"], default="ids")
    args = parser.parse_args()
    metadata = json.loads((args.input_run / "run.json").read_text())
    torch.set_num_threads(int(metadata.get("threads", 4)))
    rows = [json.loads(line) for line in (args.input_run / "predictions.jsonl").read_text().splitlines()]
    all_scores = [p["vgae_score"] for row in rows for p in row["proposals"]]
    if not all_scores or any(s is None or not np.isfinite(s) for s in all_scores):
        parser.error("Expected saved, finite VGAE scores; region proposals alone cannot provide score colours")
    # These quantiles control display colours only, not OOD decisions.
    limits = tuple(float(v) for v in np.percentile(all_scores, [5, 95]))
    output_video = args.output / "annotated.mp4"
    if output_video.exists():
        parser.error(f"Already exists: {output_video}")
    video_path = Path(metadata["video"])
    if not video_path.is_absolute() and not video_path.exists():
        video_path = REPO / video_path
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot decode {video_path}")
    width, height = metadata["width"], metadata["height"]
    args.output.mkdir(parents=True, exist_ok=True)
    frames_dir = args.output / "frames"
    frames_dir.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"),
                             metadata["output_fps"], (width, height))
    if not writer.isOpened():
        raise RuntimeError("Cannot create graph-overlay video")
    k = int(metadata.get("knn_k") or 6)
    exploratory = metadata.get("scaler_provenance", {}).get("exact_training_statistics") is False
    index = 0
    total_edges, reconstructed = 0, 0
    try:
        with (args.output / "predictions.jsonl").open("w") as handle:
            for row in rows:
                target = row["frame_index"]
                if target < index:
                    raise ValueError("Expected strictly ordered frame indices")
                while index <= target:
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"Video ended before frame {target}")
                    index += 1
                proposals = row["proposals"]
                boxes = np.array([p["bbox_2d"] for p in proposals], dtype=np.float64)
                scores = np.array([p["vgae_score"] for p in proposals])
                ids = np.array([p["proposal_id"] for p in proposals])
                if row.get("edge_index") is not None:
                    edges = np.array(row["edge_index"], dtype=np.int64)
                else:
                    edges = graph_edges_for_boxes(boxes, (width, height), k)
                    reconstructed += 1
                if edges.shape[0] != 2 or (edges.size and (edges.min() < 0 or edges.max() >= len(boxes))):
                    raise ValueError(f"Invalid graph indices in frame {target}")
                annotated = annotate(frame, boxes, scores, None, row["timestamp_seconds"], ids,
                                     exploratory=exploratory, edge_index=edges, score_limits=limits,
                                     label_style=args.label_style)
                writer.write(annotated)
                cv2.imwrite(str(frames_dir / f"{target:06d}.jpg"), annotated)
                handle.write(json.dumps({**row, "edge_index": edges.tolist(),
                                          "display_colours": "relative_vgae_score"}, allow_nan=False) + "\n")
                total_edges += edges.shape[1]
    finally:
        capture.release()
        writer.release()
    rendering = {"input_run": str(args.input_run), "frames": len(rows), "directed_edges": total_edges,
                 "knn_k": k, "edge_direction": "source node -> target node, matching graph_model.knn_edges",
                 "reconstructed_graph_frames": reconstructed,
                 "edge_reconstruction": "same normalized box centres and KNN function as scoring",
                 "score_colour_limits": limits, "colour_scale": "5th to 95th percentile of saved clip scores",
                 "colour_meaning": "relative anomaly score only; red means higher score",
                 "ood_threshold": None, "label_style": args.label_style,
                 "neural_inference_rerun": False}
    (args.output / "run.json").write_text(json.dumps({**metadata, "output": str(args.output),
                                                       "rendering": rendering}, indent=2) + "\n")
    print(json.dumps(rendering, indent=2))
    print(f"Saved {output_video}")


if __name__ == "__main__":
    main()
