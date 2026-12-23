"""Make an annotated demo: one red mattress track, filtered green traffic boxes.

This is a presentation overlay. Its reviewed red target and display graph are
separate from the original VGAE predictions and scoring graph.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
import torchvision
from torchvision import transforms

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from video_inference import graph_edges_for_boxes, proposal_keep_mask

# Exact BGR palette from the notebook's directed graph overlay (cell 17).
GREEN = (0, 200, 0)
RED = (0, 0, 200)
EDGE = (255, 255, 255)
EGO = (255, 160, 0)
VEHICLE_CLASSES = {2, 3, 4, 6, 8}


def filter_traffic(boxes, scores, labels, image_size, threshold=0.7, target_box=None):
    """Use final classifier confidence and NMS, rather than raw RPN proposals."""
    keep = torch.tensor([int(label) in VEHICLE_CLASSES for label in labels], dtype=torch.bool)
    keep &= scores >= threshold
    keep &= (boxes[:, 2] - boxes[:, 0] >= 12) & (boxes[:, 3] - boxes[:, 1] >= 12)
    keep &= torch.from_numpy(proposal_keep_mask(boxes.numpy(), image_size, True))
    if target_box is not None and len(boxes):
        target = torch.tensor(target_box, dtype=torch.float32).reshape(1, 4)
        overlap = torchvision.ops.box_iou(boxes, target).flatten()
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        inside = ((centers[:, 0] >= target[0, 0]) & (centers[:, 0] <= target[0, 2])
                  & (centers[:, 1] >= target[0, 1]) & (centers[:, 1] <= target[0, 3]))
        keep &= (overlap < 0.25) & ~inside
    indices = torch.where(keep)[0]
    if len(indices):
        selected = torchvision.ops.nms(boxes[indices], scores[indices], 0.45)
        indices = indices[selected]
    return indices


def presentation_graph_boxes(traffic, target_box, context_boxes=None, *, ego_position=None):
    """Keep visible boxes first and add unboxed proposal context for the graph."""
    boxes = [r["bbox_2d"] for r in traffic]
    if target_box is not None:
        boxes.append(target_box)
    visible = np.array(boxes, dtype=np.float64).reshape(-1, 4)
    if ego_position is not None:
        x, y = ego_position
        # A virtual point for the annotated display, not a detected box or a
        # feature supplied to the trained VGAE.
        boxes.append([x - 1, y - 1, x + 1, y + 1])
    centers = [tuple((np.asarray(b[:2]) + np.asarray(b[2:])) / 2) for b in boxes]
    for candidate in [] if context_boxes is None else context_boxes:
        candidate = np.asarray(candidate, dtype=np.float64)
        center = (candidate[:2] + candidate[2:]) / 2
        if len(visible):
            covered = ((center[0] >= visible[:, 0]) & (center[0] <= visible[:, 2])
                       & (center[1] >= visible[:, 1]) & (center[1] <= visible[:, 3]))
            if covered.any():
                continue
        if any(np.linalg.norm(center - np.asarray(previous)) < 2 for previous in centers):
            continue
        boxes.append(candidate.tolist())
        centers.append(tuple(center))
    return np.array(boxes, dtype=np.float64).reshape(-1, 4)


def draw_presentation(frame, traffic, target_box, timestamp, *, graph_boxes=None, neighbors=6,
                      ego_position=None, draw_text=True):
    visible_boxes = [r["bbox_2d"] for r in traffic]
    if target_box is not None:
        visible_boxes.append(target_box)
    visible_boxes = np.array(visible_boxes, dtype=np.float64).reshape(-1, 4)
    boxes = (presentation_graph_boxes(traffic, target_box, ego_position=ego_position)
             if graph_boxes is None else np.asarray(graph_boxes).reshape(-1, 4))
    if not np.array_equal(boxes[:len(visible_boxes)], visible_boxes):
        raise ValueError("Displayed object boxes must be the first graph nodes")
    edges = graph_edges_for_boxes(boxes, (frame.shape[1], frame.shape[0]), neighbors)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    ego_index = len(visible_boxes) if ego_position is not None else None
    if ego_index is not None and (len(boxes) <= ego_index or
                                  not np.allclose(centers[ego_index], ego_position)):
        raise ValueError("Ego reference must follow the displayed object nodes")
    output = frame.copy()
    for source, target in edges.T:
        start = tuple(int(round(v)) for v in centers[source])
        end = tuple(int(round(v)) for v in centers[target])
        if start != end:
            cv2.arrowedLine(output, start, end, EDGE, 1, cv2.LINE_AA, 0, 0.2)
    for index in range(len(visible_boxes), len(centers)):
        if index == ego_index:
            continue
        center = centers[index]
        cv2.circle(output, tuple(int(round(v)) for v in center), 2, EDGE, -1, cv2.LINE_AA)
    for index, box in enumerate(visible_boxes):
        is_mattress = target_box is not None and index == len(visible_boxes) - 1
        color = RED if is_mattress else GREEN
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        cv2.rectangle(output, (x0, y0), (x1, y1), color, 2)
        center = tuple(int(round(v)) for v in centers[index])
        cv2.circle(output, center, 3, color, -1, cv2.LINE_AA)
    if ego_index is not None:
        center = tuple(int(round(v)) for v in centers[ego_index])
        cv2.circle(output, center, 8, EGO, -1, cv2.LINE_AA)
        cv2.circle(output, center, 9, EDGE, 1, cv2.LINE_AA)
        if draw_text:
            cv2.putText(output, "EGO", (center[0] + 13, center[1] + 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, EGO, 1, cv2.LINE_AA)
    if draw_text:
        height = frame.shape[0]
        cv2.rectangle(output, (10, height - 90), (970, height - 46), (20, 20, 20), -1)
        reference = "ego reference + context points" if ego_index is not None else "unboxed context points"
        caption = f"{timestamp:.2f}s | Annotated demo | directed KNN: k={neighbors} | {reference}"
        cv2.putText(output, caption, (20, height - 62), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return output, edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-run", type=Path, default=Path("out/video/mattress_graph_exploratory"))
    parser.add_argument("--annotations", type=Path, default=Path("annotations/flying_mattress_presentation.json"))
    parser.add_argument("--output", type=Path, default=Path("out/video/mattress_red_green_presentation"))
    parser.add_argument("--confidence", type=float, default=0.7)
    parser.add_argument("--neighbors", type=int, default=6)
    parser.add_argument("--show-ego", action="store_true", help="Add a symbolic ego reference to the display graph only")
    parser.add_argument("--ego-x", type=float, default=0.5, help="Normalized horizontal position of the ego marker")
    parser.add_argument("--ego-y", type=float, default=0.84, help="Normalized vertical position of the ego marker")
    parser.add_argument("--reuse-presentation", type=Path,
                        help="Reuse saved traffic detections instead of rerunning Faster R-CNN")
    args = parser.parse_args()
    if args.neighbors < 1:
        parser.error("--neighbors must be positive")
    if not 0 <= args.ego_x <= 1 or not 0 <= args.ego_y <= 1:
        parser.error("--ego-x and --ego-y must be within [0, 1]")
    torch.set_num_threads(4)
    torch.hub.set_dir(str(REPO / ".video-tools/torch-cache"))
    metadata = json.loads((args.input_run / "run.json").read_text())
    source_rows = [json.loads(line) for line in (args.input_run / "predictions.jsonl").read_text().splitlines()]
    annotation = json.loads(args.annotations.read_text())
    if [metadata["width"], metadata["height"]] != annotation["image_size"]:
        parser.error("Target annotations use different image dimensions")
    if (args.output / "annotated.mp4").exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    frames_dir = args.output / "frames"
    frames_dir.mkdir(exist_ok=True)
    reused = None
    if args.reuse_presentation:
        reused_rows = [json.loads(line) for line in
                       (args.reuse_presentation / "display_annotations.jsonl").read_text().splitlines()]
        reused = {r["frame_index"]: r["traffic"] for r in reused_rows}
    else:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights="DEFAULT", min_size=480, max_size=854, rpn_post_nms_top_n_test=300,
            box_score_thresh=args.confidence, box_nms_thresh=0.4, box_detections_per_img=40).eval()
        names = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]
    video_path = Path(metadata["video"])
    if not video_path.is_absolute():
        video_path = REPO / video_path
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot decode {video_path}")
    writer = cv2.VideoWriter(str(args.output / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             metadata["output_fps"], (metadata["width"], metadata["height"]))
    if not writer.isOpened():
        raise RuntimeError("Cannot create presentation video")
    current, red_frames, green_boxes = 0, 0, 0
    total_edges, node_counts = 0, []
    try:
        with (args.output / "display_annotations.jsonl").open("w") as handle:
            for row in source_rows:
                frame_index = row["frame_index"]
                while current <= frame_index:
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError("Unexpected end of source clip")
                    current += 1
                target = annotation["boxes_by_frame"].get(str(frame_index))
                if reused is not None:
                    traffic = reused[frame_index]
                else:
                    tensor = transforms.functional.to_tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    with torch.inference_mode():
                        prediction = model([tensor])[0]
                    selected = filter_traffic(prediction["boxes"], prediction["scores"], prediction["labels"],
                                               (metadata["width"], metadata["height"]), args.confidence, target)
                    traffic = [{"bbox_2d": prediction["boxes"][j].tolist(),
                                "label": names[int(prediction["labels"][j])],
                                "detection_score": float(prediction["scores"][j]), "display_color": "green"}
                               for j in selected]
                context = [p["bbox_2d"] for p in row["proposals"]]
                ego_position = [args.ego_x * metadata["width"], args.ego_y * metadata["height"]] if args.show_ego else None
                graph_boxes = presentation_graph_boxes(traffic, target, context, ego_position=ego_position)
                if len(graph_boxes) <= args.neighbors:
                    raise ValueError(f"Frame {frame_index} needs at least {args.neighbors + 1} distinct graph nodes")
                annotated, edges = draw_presentation(frame, traffic, target, row["timestamp_seconds"],
                                                       graph_boxes=graph_boxes, neighbors=args.neighbors,
                                                       ego_position=ego_position)
                writer.write(annotated)
                cv2.imwrite(str(frames_dir / f"{frame_index:06d}.jpg"), annotated)
                handle.write(json.dumps({"frame_index": frame_index, "timestamp_seconds": row["timestamp_seconds"],
                                          "traffic": traffic, "mattress_annotation": target,
                                          "red_box_count": int(target is not None),
                                          "display_graph_node_boxes": graph_boxes.tolist(),
                                          "boxed_node_count": len(traffic) + int(target is not None),
                                          "ego_reference": {"node_index": len(traffic) + int(target is not None),
                                                            "pixel_position": ego_position,
                                                            "kind": "symbolic_camera_vehicle_reference",
                                                            "used_in_vgae_inference": False}
                                          if ego_position is not None else None,
                                          "knn_k": args.neighbors,
                                          "display_graph_edges": edges.tolist(),
                                          "is_automatic_ood_prediction": False}, allow_nan=False) + "\n")
                red_frames += int(target is not None)
                green_boxes += len(traffic)
                total_edges += edges.shape[1]
                node_counts.append(len(graph_boxes))
                print(f"Frame {frame_index}: {len(traffic)} green traffic boxes, {int(target is not None)} red mattress", flush=True)
    finally:
        capture.release()
        writer.release()
    result = args.output / "result.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-n",
                    "-i", str(args.output / "annotated.mp4"), "-c:v", "libx264", "-preset", "fast",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(result)], check=True)
    shutil.copyfile(frames_dir / "000144.jpg", args.output / "preview.jpg")
    report = {"kind": "annotated_presentation", "source_vgae_run": str(args.input_run),
              "target_annotations": str(args.annotations), "frames": len(source_rows),
              "red_mattress_frames": red_frames, "green_traffic_boxes": green_boxes,
              "traffic_confidence_threshold": args.confidence,
              "knn_k": args.neighbors, "directed_edges": total_edges,
              "minimum_graph_nodes": min(node_counts), "maximum_graph_nodes": max(node_counts),
              "unboxed_context_source": "Saved VGAE proposal centres, excluding centres already covered by visible boxes",
              "palette_bgr": {"green": GREEN, "red": RED, "edges": EDGE},
              "object_labels_drawn": False, "reused_presentation": str(args.reuse_presentation) if reused is not None else None,
              "ego_reference_drawn": args.show_ego,
              "ego_reference_position_normalized": [args.ego_x, args.ego_y] if args.show_ego else None,
              "ego_added_to_vgae_inference": False,
              "traffic_source": "Faster R-CNN final classifier and box regressor, followed by NMS",
              "red_source": "reviewed mattress annotation", "is_automatic_ood_prediction": False,
              "graph_source": "KNN illustration over displayed objects and reference/context nodes, separate from source VGAE graph",
              "original_vgae_predictions_modified": False, "result": str(result)}
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
