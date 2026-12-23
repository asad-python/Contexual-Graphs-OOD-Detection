"""Save shareable videos, a 2-by-3 comparison, and the measured pilot results."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from mattress_metrics import target_iou

REPO = Path(__file__).resolve().parents[1]
GREEN, RED, ORANGE = (0, 200, 0), (0, 0, 200), (30, 150, 255)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def h264(source, destination):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(source), "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264",
                    "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-movflags", "+faststart", str(destination)], check=True)


def reference_box(frame, box):
    if box is None:
        return
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    for start, end in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                       ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
        length = max(abs(end[0] - start[0]), abs(end[1] - start[1]))
        for offset in range(0, length, 18):
            a, b = offset / max(length, 1), min(offset + 10, length) / max(length, 1)
            p = tuple(round(start[i] + a * (end[i] - start[i])) for i in [0, 1])
            q = tuple(round(start[i] + b * (end[i] - start[i])) for i in [0, 1])
            cv2.line(frame, p, q, (255, 255, 255), 2)


def overlay(frame, predictions, target=None, *, ranked=False, evaluation_colors=False):
    image = frame.copy()
    for index, prediction in enumerate(predictions):
        box = prediction["bbox_2d"]
        if evaluation_colors:
            color = RED if target_iou([box], target)[0] >= .5 else GREEN
        else:
            color = ORANGE if ranked else GREEN
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        if ranked:
            label = f"rank {index + 1}  score {prediction['vgae_score']:.0f}"
            cv2.putText(image, label, (max(0, x1), max(22, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(image, label, (max(0, x1), max(22, y1 - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, .62, color, 2, cv2.LINE_AA)
    reference_box(image, target)
    return image


def figure(graph, baselines, targets, selected, video, destination, confidence):
    import matplotlib.pyplot as plt

    capture = cv2.VideoCapture(str(video))
    chart, axes = plt.subplots(2, 3, figsize=(18, 8.1), constrained_layout=True)
    frame_dir = destination / "frames"
    frame_dir.mkdir(exist_ok=True)
    selection = []
    try:
        for column, frame_id in enumerate(selected):
            target = targets[frame_id]
            ranked = sorted(graph[frame_id]["proposals"], key=lambda p: -p["vgae_score"])[:3]
            yolop = [p for p in baselines[frame_id] if p["confidence"] >= confidence]
            graph_iou = target_iou([p["bbox_2d"] for p in ranked], target)
            yolop_iou = target_iou([p["bbox_2d"] for p in yolop], target)
            matches = np.flatnonzero(graph_iou >= .5)
            best_yolop = float(yolop_iou.max()) if len(yolop_iou) else 0.
            if not len(matches) or best_yolop >= .5:
                raise ValueError(f"Frame {frame_id} does not meet the stated illustrative selection")
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot decode frame {frame_id}")
            panels = [overlay(frame, ranked, target, evaluation_colors=True),
                      overlay(frame, yolop, target, evaluation_colors=True)]
            for row, (name, panel) in enumerate(zip(["vgae", "yolop"], panels)):
                cv2.imwrite(str(frame_dir / f"{name}_{frame_id:06d}.jpg"), panel,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                axes[row, column].imshow(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
                axes[row, column].axis("off")
            rank = int(matches[0]) + 1
            axes[0, column].set_title(f"VGAE top 3 | frame {frame_id} ({frame_id / 24:.3f}s)\n"
                                       f"Target proposal rank {rank}; IoU {graph_iou[matches[0]]:.3f}", fontsize=11)
            axes[1, column].set_title(f"YOLOP | same frame {frame_id}\n"
                                       f"No target match; best IoU {best_yolop:.3f}", fontsize=11)
            selection.append({"frame_index": frame_id, "timestamp_seconds": frame_id / 24,
                              "vgae_first_matching_rank": rank,
                              "vgae_first_matching_iou": float(graph_iou[matches[0]]),
                              "yolop_best_iou_at_display_confidence": best_yolop})
    finally:
        capture.release()
    chart.suptitle("Selected mattress examples: VGAE proposals above, YOLOP detections below\n"
                   "Red = reference-matched prediction (IoU >= 0.50); green = other shown predictions; dashed white = reviewed reference",
                   fontsize=13)
    chart.supxlabel(f"VGAE shows its top 3 scores without an OOD threshold. YOLOP confidence >= {confidence:.2f}. "
                    "Examples selected for this comparison; complete 13-frame metrics are reported separately.", fontsize=10)
    chart.savefig(destination / "comparison_2x3.png", dpi=200)
    chart.savefig(destination / "comparison_2x3.pdf")
    plt.close(chart)
    return selection


def comparison_video(graph_rows, evaluated_baselines, targets, video, destination, confidence, fps, cache):
    """Use saved YOLOP rows; infer only unsampled-by-evaluation frames if needed."""
    all_yolop = dict(evaluated_baselines)
    if cache.exists():
        all_yolop.update({r["frame_index"]: r["predictions"] for r in rows(cache)})
    bundle = None
    capture = cv2.VideoCapture(str(video))
    temporary = destination.with_name("comparison_temporary.mp4")
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 424))
    if not capture.isOpened() or not writer.isOpened():
        raise RuntimeError("Cannot open the comparison video streams")
    try:
        for index, row in enumerate(graph_rows):
            frame_id = row["frame_index"]
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot decode frame {frame_id}")
            if frame_id not in all_yolop:
                if bundle is None:
                    import torch
                    from run_mattress_baselines import load_yolop, yolop_baseline
                    torch.set_num_threads(4)
                    bundle = load_yolop(REPO / ".video-tools/yolop")
                all_yolop[frame_id] = yolop_baseline(bundle, frame)
            ranked = sorted(row["proposals"], key=lambda p: -p["vgae_score"])[:3]
            yolop = [p for p in all_yolop[frame_id] if p["confidence"] >= confidence]
            target = targets.get(frame_id)
            canvas = np.zeros((424, 1280, 3), dtype=np.uint8)
            canvas[40:400, :640] = cv2.resize(overlay(frame, ranked, target, ranked=True), (640, 360))
            canvas[40:400, 640:] = cv2.resize(overlay(frame, yolop, target), (640, 360))
            labels = [("VGAE: top 3 scores, no OOD threshold", (12, 26), ORANGE),
                      (f"YOLOP: confidence >= {confidence:.2f}", (652, 26), GREEN),
                      (f"frame {frame_id} | {row['timestamp_seconds']:.3f}s | white dashed: reviewed reference | exploratory VGAE",
                       (12, 418), (235, 235, 235))]
            for text, point, color in labels:
                cv2.putText(canvas, text, point, cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
            writer.write(canvas)
            if index % 12 == 0:
                print(f"Comparison video: {index + 1}/{len(graph_rows)} frames", flush=True)
    finally:
        writer.release()
        capture.release()
    cache.write_text("".join(json.dumps({"frame_index": row["frame_index"],
                                          "predictions": all_yolop[row["frame_index"]]}, allow_nan=False) + "\n"
                             for row in graph_rows))
    h264(temporary, destination)
    temporary.unlink()
    return all_yolop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-run", type=Path, default=Path("out/evaluation/flying_mattress/graph_raw"))
    parser.add_argument("--baseline-run", type=Path, default=Path("out/evaluation/flying_mattress/baselines_full"))
    parser.add_argument("--presentation", type=Path, default=Path("out/video/mattress_style_k6_ego"))
    parser.add_argument("--metrics", type=Path, default=Path("out/evaluation/flying_mattress/metrics"))
    parser.add_argument("--output", type=Path, default=Path("results/flying_mattress"))
    parser.add_argument("--frames", type=int, nargs=3, default=[138, 141, 147])
    parser.add_argument("--confidence", type=float, default=.25)
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(REPO / ".video-tools/matplotlib"))
    graph_metadata = json.loads((args.graph_run / "run.json").read_text())
    if graph_metadata.get("suppress_wide_bottom_boxes") or graph_metadata.get("mode") != "vgae_scores":
        raise ValueError("Export requires the raw automatic evaluation run")
    annotation_file = REPO / "annotations/flying_mattress_presentation.json"
    annotation = json.loads(annotation_file.read_text())
    targets = {int(f): b for f, b in annotation["boxes_by_frame"].items()}
    graph_rows = rows(args.graph_run / "predictions.jsonl")
    graph = {r["frame_index"]: r for r in graph_rows}
    baselines = {r["frame_index"]: r["methods"]["yolop_bdd100k"]
                 for r in rows(args.baseline_run / "predictions.jsonl")}
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = args.output / "predictions"
    predictions.mkdir(exist_ok=True)
    shutil.copy2(REPO / graph_metadata["video"], args.output / "01_original_clip.mp4")
    shutil.copy2(args.presentation / "result.mp4", args.output / "02_latest_graph_presentation.mp4")
    h264(args.graph_run / "annotated.mp4", args.output / "03_vgae_automatic_errors.mp4")
    comparison_video(graph_rows, baselines, targets, REPO / graph_metadata["video"],
                     args.output / "04_vgae_vs_yolop.mp4", args.confidence, graph_metadata["output_fps"],
                     predictions / "yolop_all_frames.jsonl")
    selection = figure(graph, baselines, targets, args.frames, REPO / graph_metadata["video"], args.output, args.confidence)
    for source, name in [(args.graph_run / "predictions.jsonl", "graph_raw.jsonl"),
                         (args.baseline_run / "predictions.jsonl", "baselines_evaluation.jsonl"),
                         (args.graph_run / "run.json", "graph_run.json"),
                         (args.baseline_run / "run.json", "baseline_run.json"),
                         (args.presentation / "run.json", "presentation_run.json"),
                         (annotation_file, "reference_boxes.json")]:
        shutil.copy2(source, predictions / name)
    shutil.copytree(args.metrics, args.output / "metrics", dirs_exist_ok=True)
    verification = {}
    for video in sorted(args.output.glob("*.mp4")):
        capture = cv2.VideoCapture(str(video))
        decoded = 0
        fps = capture.get(cv2.CAP_PROP_FPS)
        while capture.read()[0]:
            decoded += 1
        capture.release()
        if not decoded or fps <= 0 or abs(decoded / fps - 9.5) > .1:
            raise RuntimeError(f"Incomplete video export: {video}")
        verification[video.name] = {"decoded_frames": decoded, "fps": fps, "duration_seconds": decoded / fps}
    manifest = {"source": json.loads((REPO / "data/videos/flying_mattress/source.source.json").read_text()),
                "clip": json.loads((REPO / "data/videos/flying_mattress/event.json").read_text()),
                "presentation_is_automatic_prediction": False,
                "presentation_red_boxes": "reviewed annotations, not model detections",
                "figure_selection": "illustrative target-in-VGAE-top3 and YOLOP-miss frames; not a new metric subset",
                "figure_coloring": "red uses reference IoU >= 0.5; green denotes other shown predictions",
                "video_comparison_coloring": "orange VGAE top3 and green YOLOP; reference boxes dashed white",
                "yolop_display_confidence": args.confidence, "selected_frames": selection,
                "graph_normalization": "estimated; exploratory", "video_verification": verification}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    file_list = []
    for path in sorted(args.output.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            file_list.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(args.output)}")
    (args.output / "SHA256SUMS").write_text("\n".join(file_list) + "\n")
    print(f"Saved videos, six-panel comparison, individual panels and metrics: {args.output}")


if __name__ == "__main__":
    main()
