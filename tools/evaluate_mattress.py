"""Evaluate saved automatic predictions against the reviewed, target-only boxes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from mattress_metrics import evaluate_method

REPO = Path(__file__).resolve().parents[1]
LABELS = {
    "vgae": "VGAE (40 raw proposals)",
    "yolop_bdd100k": "YOLOP / BDD100K",
    "frcnn_coco": "Faster R-CNN / COCO (1000 proposals)",
    "frcnn_road_users": "Faster R-CNN / road-user subset",
    "rpn_objectness": "RPN objectness (same 40 proposals)",
    "frcnn_roi_rejection": "ROI confidence rejection (same 40)",
    "frcnn_shared40_coco": "Faster R-CNN final boxes (40 proposals)",
}


def load_jsonl(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    frames = [row["frame_index"] for row in rows]
    if len(set(frames)) != len(frames):
        raise ValueError(f"Duplicate frame IDs in {path}")
    return rows


def file_record(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def percent(value):
    return "n/a" if value is None else f"{100 * value:.1f}%"


def plot_results(metrics, output):
    import matplotlib.pyplot as plt

    names = ["vgae", "yolop_bdd100k", "frcnn_coco", "frcnn_road_users"]
    short = ["VGAE\n40 proposals", "YOLOP", "Faster R-CNN\n1000 proposals / 480 px", "Faster R-CNN\nroad users / 480 px"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    values = [metrics[name]["localization_recall50"] * 100 for name in names]
    bars = axes[0].bar(short, values, color=["#b72e32", "#398653", "#5476a5", "#809dbf"])
    axes[0].bar_label(bars, labels=[f"{metrics[n]['localized_frames_iou50']}/13\n{v:.1f}%" for n, v in zip(names, values)], padding=4)
    axes[0].set(ylim=(0, 100), ylabel="Target localization recall (%)",
                title="Coverage: IoU >= 0.50; detector confidence >= 0.05")
    axes[0].tick_params(axis="x", labelsize=9)
    axes[0].grid(axis="y", alpha=.2)
    for name in ["vgae", "rpn_objectness", "frcnn_roi_rejection"]:
        curve = metrics[name]["roc_curve"]
        axes[1].plot(curve["fpr"], curve["tpr"], label=f"{LABELS[name]}: {metrics[name]['conditional_auroc']:.3f}")
    axes[1].plot([0, 1], [0, 1], ":", color="gray")
    axes[1].set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Other-proposal false positive rate",
                ylabel="Matched-target proposal true positive rate",
                title="Ranking on the identical 40-proposal pool")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(alpha=.2)
    figure.suptitle("One mattress event, 13 reviewed frames | exploratory normalization", fontsize=12)
    figure.savefig(output / "metrics.png", dpi=180)
    figure.savefig(output / "metrics.pdf")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for name in ["vgae", "rpn_objectness", "frcnn_roi_rejection", "yolop_bdd100k", "frcnn_coco"]:
        curve = metrics[name]["precision_recall_curve"]
        axes[0].step(curve["recall"], curve["precision"], where="post",
                     label=f"{LABELS[name]}: AP {100 * metrics[name]['target_ap50_by_ranking_score']:.2f}%")
    axes[0].set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Mattress frame recall", ylabel="Target-only precision",
                title="Target retrieval by anomaly score / stated proxy")
    axes[0].legend(fontsize=7)
    for name in ["vgae", "yolop_bdd100k", "frcnn_coco"]:
        by_frame = metrics[name]["best_iou_by_frame"]
        frame_ids = sorted(by_frame)
        axes[1].plot(np.array(frame_ids) / 24, [by_frame[f] for f in frame_ids], "o-", label=LABELS[name])
    axes[1].axhline(.5, color="gray", linestyle="--", label="IoU 0.50")
    axes[1].set(ylim=(0, 1.02), xlabel="Time in the trimmed video (s)", ylabel="Best available box IoU",
                title="Localization over the complete annotated interval")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.grid(alpha=.2)
    figure.savefig(output / "curves.png", dpi=180)
    plt.close(figure)


def comparison_image(methods, targets, video, output):
    """Display automatic selections; GT is a separate dashed reference only."""
    import cv2
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    # First, middle, last annotated frames; fixed by chronology, not performance.
    ordered = sorted(targets)
    selected = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
    names = ["vgae", "yolop_bdd100k", "frcnn_coco"]
    figure, axes = plt.subplots(3, 3, figsize=(16, 10.1), constrained_layout=True)
    capture = cv2.VideoCapture(str(video))
    try:
        for column, frame_id in enumerate(selected):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot decode frame {frame_id}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            for row, name in enumerate(names):
                axis = axes[row, column]
                axis.imshow(rgb)
                predictions = methods[name][frame_id]
                if name == "vgae":
                    shown = sorted(predictions, key=lambda p: -p["ranking_score"])[:3]
                else:
                    shown = [p for p in predictions if p["confidence"] >= .25]
                for prediction in shown:
                    x1, y1, x2, y2 = prediction["bbox_2d"]
                    color = "#ff9637" if name == "vgae" else "#35e273"
                    axis.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor=color, linewidth=1.2))
                x1, y1, x2, y2 = targets[frame_id]
                axis.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor="white", linestyle="--", linewidth=1.8))
                axis.set_title(f"{LABELS[name]} | frame {frame_id} ({frame_id / 24:.3f}s)", fontsize=9)
                axis.axis("off")
    finally:
        capture.release()
    figure.suptitle("Automatic predictions and dashed white reference boxes\n"
                     "VGAE: top 3 scores (orange); baselines: confidence >= 0.25 (green). No reference-based prediction selection.", fontsize=12)
    figure.savefig(output / "comparison.png", dpi=180)
    plt.close(figure)


def report_text(metrics, graph_metadata):
    graph, yolop, faster = (metrics[name] for name in ["vgae", "yolop_bdd100k", "frcnn_coco"])
    lines = ["# Flying-mattress pilot evaluation", "",
        f"The automatic VGAE pipeline localizes the mattress in {graph['localized_frames_iou50']}/13 reviewed frames "
        f"({percent(graph['localization_recall50'])}), versus {yolop['localized_frames_iou50']}/13 for YOLOP "
        f"and {faster['localized_frames_iou50']}/13 for Faster R-CNN with the larger proposal pool. "
        "Localization here means overlap, irrespective of the predicted class. It does not mean that a model recognized a mattress.", "",
        "VGAE uses raw Faster R-CNN proposals and assigns anomaly scores; it does not generate or refine bounding boxes. "
        "Its coverage equals the identical RPN control. The graph's ranking is stronger than both controls on that pool, "
        "but the highest-scoring box localizes the mattress in only "
        f"{graph['top1_localized_frames_iou50']}/13 frames. A successful-looking manually edited presentation is not an automatic detection result.", "",
        "## Protocol", "",
        "- One 9.5-second, 24-FPS clip; graph inference on all 76 every-third frames. "
        "The evaluation uses all 13 reviewed mattress-flight frames (117–153, step 3). The other frames are not labeled negatives.",
        "- These are manually reviewed presentation annotations reused as pilot reference boxes, not an independently annotated benchmark. "
        "All frames come from the same event and are strongly correlated; there are no statistical generalization claims.",
        "- Reference coordinates are used only for matching. No manual target track, ego display node, "
        "or clip-specific wide-box suppression is used in the automatic graph run.",
        "- VGAE: K=6, 40 raw proposals, eight-sample averaged node scores. Feature normalization is estimated "
        f"from {graph_metadata['scaler_provenance']['graphs']} original nuScenes image graphs "
        f"({graph_metadata['scaler_provenance']['nodes']:,} nodes), because the original training scaler is unavailable. All graph results are exploratory.",
        "- YOLOP: pinned official BDD100K End-to-end weights, official RGB/ImageNet normalization and 640-pixel letterbox. "
        "Only its detection head is evaluated; drivable-area and lane outputs are not obstacle detections.",
        "- Faster R-CNN: torchvision ResNet50-FPN COCO_V1, 480-pixel short edge / 854 maximum, "
        "1000 post-NMS proposals with RPN NMS 0.7 and proposal score floor 0.05. This uses the same stem resolution as VGAE, not the untouched default 800-pixel configuration. "
        "The road-user subset keeps person, bicycle, car, motorcycle, bus and truck.",
        "- Detector confidence floor 0.05, maximum 100 final boxes. "
        "Additional confidence sensitivity at 0.25, 0.50 and 0.70 is reported below; the official YOLOP demo uses 0.25.",
        "- Identical-pool controls use the exact same 40 boxes as VGAE (verified minimum correspondence IoU 1.0): "
        "RPN objectness and ROI rejection score 1 minus maximum foreground softmax probability. "
        "The 40-proposal final-detector row additionally applies class regression and final NMS.", "",
        "## Metric definitions", "",
        "- **Localization R50:** fraction of the 13 target frames containing any predicted box with IoU >= 0.50. "
        "A known-class mislabel still counts as localization; this is candidate coverage, not calibrated OOD recall.",
        "- **Top-1 R50:** fraction where the highest stated ranking score localizes the target. "
        "Every frame, including a missed-proposal frame, stays in the denominator.",
        "- **Target AP50:** 101-point interpolated precision-recall area for mattress retrieval at IoU >= 0.50. "
        "One match per frame; duplicate and non-target boxes count as false positives. "
        "VGAE ranks by anomaly score; detector anomaly proxies rank by 1 minus confidence; RPN ranks by objectness. "
        "This is target-specific AP under stated rankings, not COCO mAP or general OOD AP. Detector-confidence AP is also shown separately.",
        "- **Conditional target AUROC / FPR95:** proposal ranking with IoU >= 0.50 as positives and IoU <= 0.10 as negatives; "
        "intermediate overlaps are ignored. FPR95 is the first empirical operating point with TPR >= 0.95. "
        "Frames without a matched proposal cannot contribute positives here, so read this alongside localization recall. "
        "Other proposals are non-targets, not independently verified in-distribution objects. This is not a dataset-wide ID/OOD AUROC.", "",
        "## Automatic results", "",
        "| Method | Localization R50 | Top-1 R50 | Target AP50, stated rank | Conditional target AUROC | Conditional FPR95 |",
        "|---|---:|---:|---:|---:|---:|"]
    for name, label in LABELS.items():
        m = metrics[name]
        lines.append(f"| {label} | {m['localized_frames_iou50']}/13 ({percent(m['localization_recall50'])}) "
                     f"| {percent(m['top1_localization_recall50'])} | {percent(m['target_ap50_by_ranking_score'])} "
                     f"| {percent(m['conditional_auroc'])} | {percent(m['conditional_fpr95'])} |")
    lines += ["", f"The VGAE ROC uses {graph['conditional_positive_proposals']} matched-target proposals and "
              f"{graph['conditional_negative_proposals']} other proposals; {graph['ambiguous_proposals_ignored']} intermediate overlaps are ignored. "
              "Its six covered target frames include duplicate proposals. The high conditional AUROC therefore does not imply reliable end-to-end detection.", "",
              "## Detector confidence sensitivity", "",
              "| Detector | R50 at 0.05 | R50 at 0.25 | R50 at 0.50 | R50 at 0.70 | Target AP50 ranked by confidence |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in ["yolop_bdd100k", "frcnn_coco", "frcnn_road_users", "frcnn_shared40_coco"]:
        m = metrics[name]
        sensitivity = m["confidence_sensitivity_recall50"]
        lines.append("| " + LABELS[name] + " | " + " | ".join(percent(sensitivity[str(t)]) for t in [.05, .25, .5, .7])
                     + f" | {percent(m['target_ap50_by_confidence'])} |")
    lines += ["", "## Misses and predicted classes", ""]
    for name in ["vgae", "yolop_bdd100k", "frcnn_coco"]:
        m = metrics[name]
        missed = [str(f) for f, iou in m["best_iou_by_frame"].items() if iou < .5]
        classes = sorted({label for labels in m["matched_predicted_labels_by_frame"].values() for label in labels})
        lines.append(f"- **{LABELS[name]}:** missed frames {', '.join(missed)}; labels on matching boxes: {', '.join(classes)}.")
    lines += ["", "## Interpretation and limits", "",
        "This event is a useful failure case for a driving detector: YOLOP misses most mattress-flight frames, "
        "and its matches are known vehicle predictions rather than explicit novelty detections. "
        "Faster R-CNN also puts boxes on the mattress, sometimes more often than this graph pipeline, while assigning unrelated known classes. "
        "It would be inaccurate to claim that conventional detectors never localize the mattress.", "",
        "The evidence supports improved target-proposal ranking by this VGAE relative to the tested same-pool scores on one event. "
        "It does not isolate a causal benefit of graph edges: that requires a retrained no-context or feature-only baseline under the same protocol. "
        "The proposal misses, low target AP, and low top-1 recall remain practical limitations. "
        "No OOD threshold was calibrated, so this run does not establish thresholded precision, F1, false alarms per minute or a deployable detector.", "",
        "For a broader evaluation, collect independent clips with several novel-object types, normal driving clips, "
        "and annotations for all relevant unknown objects. Choose thresholds on separate validation clips, "
        "recover the exact training scaler, and report proposal recall, object-level OOD AP, AUROC/FPR95, "
        "false alarms per minute and event detection latency on held-out clips. Resample by event, not adjacent frame, for uncertainty estimates.", "",
        "## Files and reproduction", "",
        "- `metrics.json`: exact values, per-frame IoUs/classes, curves, source hashes and run metadata.",
        "- `metrics.csv` / `per_frame.csv`: summary and frame-level results.",
        "- `metrics.png` / `metrics.pdf`: localization and same-proposal ranking figure.",
        "- `curves.png`: target retrieval and complete per-frame localization curves.",
        "- `comparison.png`: chronologically first, middle and last annotated frames. "
        "White dashed boxes are references; graph shows its top three scores and baselines show confidence >= 0.25. No oracle selection is used.", "",
        "From the repository root:", "", "```bash",
        ".venv-video-native/bin/python tools/evaluate_mattress.py", "```", "",
        "See `docs/VIDEO_EVALUATION.md` for inference and baseline setup commands.", "",
        "Sources: [YOLOP official model](https://pytorch.org/hub/hustvl_yolop/), "
        "[pinned YOLOP source](https://github.com/hustvl/YOLOP/tree/8d8f68df318c71f01d6f813c024df646c7d1978f), "
        "[torchvision Faster R-CNN](https://docs.pytorch.org/vision/0.17/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html).", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-run", type=Path, default=Path("out/evaluation/flying_mattress/graph_raw"))
    parser.add_argument("--baseline-run", type=Path, default=Path("out/evaluation/flying_mattress/baselines_full"))
    parser.add_argument("--annotations", type=Path, default=Path("annotations/flying_mattress_presentation.json"))
    parser.add_argument("--output", type=Path, default=Path("out/evaluation/flying_mattress/metrics"))
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(REPO / ".video-tools/matplotlib"))
    annotations = json.loads(args.annotations.read_text())
    targets = {int(frame): box for frame, box in annotations["boxes_by_frame"].items()}
    graph_metadata = json.loads((args.graph_run / "run.json").read_text())
    baseline_metadata = json.loads((args.baseline_run / "run.json").read_text())
    if graph_metadata.get("suppress_wide_bottom_boxes") or graph_metadata.get("mode") != "vgae_scores":
        raise ValueError("Use raw automatic VGAE output without the clip-specific wide-box filter")
    if graph_metadata["video"] != annotations["video"]:
        raise ValueError("Annotation and prediction videos differ")
    if baseline_metadata.get("ground_truth_boxes_used_for_inference") is not False:
        raise ValueError("Baseline provenance must explicitly exclude reference-box input")
    graph_rows = load_jsonl(args.graph_run / "predictions.jsonl")
    baseline_rows = load_jsonl(args.baseline_run / "predictions.jsonl")
    for rows in [graph_rows, baseline_rows]:
        if not set(targets).issubset({row["frame_index"] for row in rows}):
            raise ValueError("Missing inference records for one or more annotated frames")
    methods = {"vgae": {row["frame_index"]: [dict(p, ranking_score=float(p["vgae_score"]),
                                                confidence=None, label="unclassified") for p in row["proposals"]]
                        for row in graph_rows if row["frame_index"] in targets}}
    methods.update({name: {row["frame_index"]: row["methods"][name] for row in baseline_rows
                           if row["frame_index"] in targets} for name in LABELS if name != "vgae"})
    metrics = {name: evaluate_method(methods[name], targets) for name in LABELS}
    for control in ["rpn_objectness", "frcnn_roi_rejection"]:
        if metrics[control]["best_iou_by_frame"] != metrics["vgae"]["best_iou_by_frame"]:
            raise ValueError(f"Control {control} does not use the identical proposal pool")
    args.output.mkdir(parents=True, exist_ok=True)
    source_paths = [args.annotations, args.graph_run / "predictions.jsonl", args.graph_run / "run.json",
                    args.baseline_run / "predictions.jsonl", args.baseline_run / "run.json"]
    payload = {"scope": "one-event target-only exploratory pilot; not a full OOD benchmark",
               "matching_iou": .5, "roc_negative_max_iou": .1, "ap_interpolation_points": 101,
               "graph_run": graph_metadata, "baseline_run": baseline_metadata,
               "reference_annotations": annotations, "source_files": [file_record(p) for p in source_paths],
               "methods": metrics}
    (args.output / "metrics.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    columns = ["target_frames", "localized_frames_iou50", "localization_recall50", "localization_recall25",
               "top1_localization_recall50", "mean_best_iou", "target_ap50_by_ranking_score",
               "target_ap50_by_confidence", "conditional_auroc", "conditional_fpr95",
               "conditional_positive_proposals", "conditional_negative_proposals"]
    with (args.output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", *columns], lineterminator="\n")
        writer.writeheader()
        for name, m in metrics.items():
            writer.writerow({"method": name, **{c: m[c] for c in columns}})
    with (args.output / "per_frame.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["method", "frame_index", "timestamp_seconds", "best_iou", "localized_iou50", "matched_labels"])
        for name, m in metrics.items():
            for frame in sorted(targets):
                overlap = m["best_iou_by_frame"][frame]
                writer.writerow([name, frame, frame / annotations["source_fps"], overlap, overlap >= .5,
                                 ";".join(m["matched_predicted_labels_by_frame"][frame])])
    (args.output / "REPORT.md").write_text(report_text(metrics, graph_metadata))
    plot_results(metrics, args.output)
    comparison_image(methods, targets, REPO / graph_metadata["video"], args.output)
    for name, m in metrics.items():
        print(f"{name}: coverage {m['localized_frames_iou50']}/13; "
              f"target AP {percent(m['target_ap50_by_ranking_score'])}; "
              f"conditional target AUROC {percent(m['conditional_auroc'])}")
    print(f"Wrote {args.output / 'REPORT.md'}")


if __name__ == "__main__":
    main()
