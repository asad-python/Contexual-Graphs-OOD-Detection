"""Export the reviewed graph presentation and real YOLOP detections without added text."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

from export_mattress_comparison import h264, rows
from mattress_metrics import target_iou
from render_mattress_presentation import draw_presentation


def graph_panel(frame, record):
    ego = record.get("ego_reference")
    rendered, edges = draw_presentation(
        frame, record["traffic"], record["mattress_annotation"], record["timestamp_seconds"],
        graph_boxes=record["display_graph_node_boxes"], neighbors=record["knn_k"],
        ego_position=ego["pixel_position"] if ego else None, draw_text=False)
    if not np.array_equal(edges, np.asarray(record["display_graph_edges"])):
        raise ValueError("The clean presentation must retain the saved directed graph")
    counts = np.bincount(edges[1], minlength=len(record["display_graph_node_boxes"]))
    if not np.all(counts == 6):
        raise ValueError("Expected six incoming neighbor edges per presentation node")
    return rendered


def yolop_panel(frame, predictions, confidence):
    output = frame.copy()
    for prediction in predictions:
        if prediction["confidence"] >= confidence:
            x1, y1, x2, y2 = (int(round(v)) for v in prediction["bbox_2d"])
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 200, 0), 2)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presentation", type=Path, default=Path("out/video/mattress_style_k6_ego"))
    parser.add_argument("--output", type=Path, default=Path("results/flying_mattress"))
    parser.add_argument("--video", type=Path, default=Path("data/videos/flying_mattress/event.mp4"))
    parser.add_argument("--frames", type=int, nargs=3, default=[138, 141, 147])
    parser.add_argument("--confidence", type=float, default=.25)
    args = parser.parse_args()
    torch.set_num_threads(4)
    records = rows(args.presentation / "display_annotations.jsonl")
    selected = set(args.frames)
    if len(selected) != 3:
        raise ValueError("Choose three distinct frames")
    baselines = {r["frame_index"]: r["predictions"]
                 for r in rows(args.output / "predictions/yolop_all_frames.jsonl")}
    metadata = json.loads((args.presentation / "run.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot decode {args.video}")
    fps = 8.0
    temporary_graph = args.output / "graph_no_text_temporary.mp4"
    temporary_comparison = args.output / "comparison_no_text_temporary.mp4"
    writers = [cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
               for path, size in [(temporary_graph, (1280, 720)), (temporary_comparison, (1280, 1440))]]
    if not all(writer.isOpened() for writer in writers):
        raise RuntimeError("Cannot create the clean video outputs")
    panels = {}
    selection = []
    panel_directory = args.output / "frames_no_text"
    panel_directory.mkdir(exist_ok=True)
    try:
        # A failed check here also catches accidental legends or ego labels.
        with patch.object(cv2, "putText", side_effect=AssertionError("No added text is allowed")):
            for record in records:
                frame_id = record["frame_index"]
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
                ok, original = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot decode frame {frame_id}")
                top = graph_panel(original, record)
                bottom = yolop_panel(original, baselines[frame_id], args.confidence)
                writers[0].write(top)
                writers[1].write(np.concatenate([top, bottom], axis=0))
                if frame_id in selected:
                    target = record["mattress_annotation"]
                    candidates = [p for p in baselines[frame_id] if p["confidence"] >= args.confidence]
                    overlap = target_iou([p["bbox_2d"] for p in candidates], target)
                    best_iou = float(overlap.max()) if len(overlap) else 0.
                    if best_iou >= .5:
                        raise ValueError("Selected YOLOP frame has a target match; predictions were not modified")
                    panels[frame_id] = (top, bottom)
                    for name, image in [("graph", top), ("yolop", bottom)]:
                        cv2.imwrite(str(panel_directory / f"{name}_{frame_id:06d}.png"), image)
                    selection.append({"frame_index": frame_id, "yolop_boxes_shown": len(candidates),
                                      "yolop_best_target_iou": best_iou})
    finally:
        capture.release()
        for writer in writers:
            writer.release()
    if set(panels) != selected:
        raise ValueError("One or more selected frames are missing")
    grid = np.concatenate([np.concatenate([panels[f][r] for f in args.frames], axis=1)
                           for r in [0, 1]], axis=0)
    cv2.imwrite(str(args.output / "comparison_2x3_no_text.png"), grid)
    cv2.imwrite(str(args.output / "comparison_2x3_no_text.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 96])
    Image.fromarray(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB)).save(
        args.output / "comparison_2x3_no_text.pdf", resolution=200.)
    graph_video = args.output / "05_graph_presentation_no_text.mp4"
    comparison_video = args.output / "06_graph_vs_yolop_no_text.mp4"
    h264(temporary_graph, graph_video)
    h264(temporary_comparison, comparison_video)
    temporary_graph.unlink()
    temporary_comparison.unlink()
    verification = {}
    for video in [graph_video, comparison_video]:
        stream = cv2.VideoCapture(str(video))
        count = 0
        while stream.read()[0]:
            count += 1
        stream.release()
        if count != len(records):
            raise RuntimeError(f"Incomplete video: {video}")
        verification[video.name] = {"decoded_frames": count, "fps": fps, "duration_seconds": count / fps}
    provenance = {"kind": "text_free_annotated_presentation_comparison",
                  "top_row": "reviewed red mattress track, filtered green traffic and saved K=6 display graph",
                  "top_row_is_automatic_ood_prediction": False,
                  "red_box_source": "reviewed annotation; not an automatic detection or calibrated OOD decision",
                  "graph_is_scoring_graph": False, "presentation_source": str(args.presentation),
                  "bottom_row": "saved YOLOP detections, unchanged except confidence admission",
                  "yolop_target_boxes_removed": False, "yolop_confidence": args.confidence,
                  "frame_indices": args.frames, "selected_frames": selection,
                  "added_text": False, "original_source_watermark_and_dashcam_overlay_retained": True,
                  "graph_neighbors": metadata["knn_k"], "ego_marker_drawn_without_label": True,
                  "video_verification": verification}
    (args.output / "comparison_no_text.json").write_text(json.dumps(provenance, indent=2) + "\n")
    file_list = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(args.output)}"
                 for path in sorted(args.output.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"]
    (args.output / "SHA256SUMS").write_text("\n".join(file_list) + "\n")
    print(f"Saved {args.output / 'comparison_2x3_no_text.png'} ({grid.shape[1]} x {grid.shape[0]})")
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
