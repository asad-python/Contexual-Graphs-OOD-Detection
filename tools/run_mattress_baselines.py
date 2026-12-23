"""Run pinned RGB baselines on the reviewed mattress frames, without target-box input."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from torchvision import transforms
from torchvision.models.detection.rpn import concat_box_prediction_layers

REPO = Path(__file__).resolve().parents[1]


def load_yolop(root):
    sys.path.insert(0, str(root.resolve()))
    from lib.config import cfg
    from lib.models import get_net
    from lib.core.general import non_max_suppression, scale_coords
    from lib.utils.augmentations import letterbox_for_img

    model = get_net(cfg)
    state = torch.load(root / "weights/End-to-end.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval()
    return model, non_max_suppression, scale_coords, letterbox_for_img


def record(box, rank, confidence=None, label="unclassified", **extra):
    return {"bbox_2d": [float(v) for v in box], "ranking_score": float(rank),
            "confidence": None if confidence is None else float(confidence), "label": label, **extra}


@torch.inference_mode()
def faster_baselines(model, frame, automatic_boxes, names):
    tensor = transforms.functional.to_tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    original_size = tuple(tensor.shape[-2:])
    images, _ = model.transform([tensor])
    features = model.backbone(images.tensors)
    boxes = torch.tensor(automatic_boxes, dtype=torch.float32).reshape(-1, 4)
    new_h, new_w = images.image_sizes[0]
    scale = torch.tensor([new_w / original_size[1], new_h / original_size[0]] * 2)
    scaled = boxes * scale

    # Apply the standard ROI classifier to exactly the same automatic proposals
    # used by VGAE. No ground-truth coordinates are used here.
    pooled = model.roi_heads.box_roi_pool(features, [scaled], images.image_sizes)
    logits, regression = model.roi_heads.box_predictor(model.roi_heads.box_head(pooled))
    probabilities = logits.softmax(dim=1)
    max_foreground, labels = probabilities[:, 1:].max(dim=1)
    labels = labels + 1
    roi = [record(box.tolist(), 1 - conf.item(), conf.item(), names[int(label)],
                  background_probability=float(background))
           for box, conf, label, background in zip(boxes, max_foreground, labels, probabilities[:, 0])]

    det_boxes, det_scores, det_labels = model.roi_heads.postprocess_detections(
        logits, regression, [scaled], images.image_sizes)
    final = model.transform.postprocess([{"boxes": det_boxes[0], "scores": det_scores[0],
                                         "labels": det_labels[0]}], images.image_sizes, [original_size])[0]
    detections = [record(box.tolist(), 1 - float(conf), conf, names[int(label)])
                  for box, conf, label in zip(final["boxes"], final["scores"], final["labels"])]
    shared_detections = detections

    # A proposal-only control isolates candidate coverage from anomaly scoring.
    objectness, deltas = model.rpn.head(list(features.values()))
    per_level = [v[0].numel() for v in objectness]
    anchors = model.rpn.anchor_generator(images, list(features.values()))
    objectness, deltas = concat_box_prediction_layers(objectness, deltas)
    decoded = model.rpn.box_coder.decode(deltas.detach(), anchors).view(1, -1, 4)
    proposed, obj_scores = model.rpn.filter_proposals(decoded, objectness, images.image_sizes, per_level)
    raw = model.transform.postprocess([{"boxes": proposed[0]}], images.image_sizes, [original_size])[0]["boxes"]
    overlap = torchvision.ops.box_iou(boxes, raw)
    matched_iou, matched_index = overlap.max(dim=1)
    if float(matched_iou.min()) < 0.95:
        raise RuntimeError("RPN control did not reproduce the VGAE proposal pool")
    proposal_control = [record(box.tolist(), obj_scores[0][j].item(), obj_scores[0][j].item(), "object_proposal")
                        for box, j in zip(boxes, matched_index)]
    # Also evaluate the standard 1000-proposal / 0.7 RPN-NMS setting, rather
    # than restricting the final Faster R-CNN baseline to VGAE's 40 proposals.
    old_count, old_nms = model.rpn._post_nms_top_n["testing"], model.rpn.nms_thresh
    try:
        model.rpn._post_nms_top_n["testing"] = 1000
        model.rpn.nms_thresh = 0.7
        standard_proposals, _ = model.rpn.filter_proposals(decoded, objectness, images.image_sizes, per_level)
        standard, _ = model.roi_heads(features, standard_proposals, images.image_sizes)
        standard = model.transform.postprocess(standard, images.image_sizes, [original_size])[0]
        detections = [record(box.tolist(), 1 - float(conf), conf, names[int(label)])
                      for box, conf, label in zip(standard["boxes"], standard["scores"], standard["labels"])]
    finally:
        model.rpn._post_nms_top_n["testing"], model.rpn.nms_thresh = old_count, old_nms
    road_users = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
    return {"rpn_objectness": proposal_control, "frcnn_roi_rejection": roi,
            "frcnn_shared40_coco": shared_detections,
            "frcnn_coco": detections,
            "frcnn_road_users": [d for d in detections if d["label"] in road_users]}, float(matched_iou.min())


@torch.inference_mode()
def yolop_baseline(bundle, frame):
    model, nms, scale_coords, letterbox = bundle
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image, ratio, pad = letterbox(rgb, new_shape=640, auto=True)
    # Match the official YOLOP demo's ImageNet normalization.
    tensor = transforms.functional.to_tensor(image)
    tensor = transforms.functional.normalize(tensor, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)).unsqueeze(0)
    detection, _, _ = model(tensor)
    predictions = nms(detection[0], conf_thres=0.05, iou_thres=0.45)[0][:100]
    if len(predictions):
        predictions[:, :4] = scale_coords(tensor.shape[2:], predictions[:, :4], frame.shape,
                                          ratio_pad=(ratio, pad))
    return [record(p[:4].tolist(), 1 - float(p[4]), p[4], "vehicle_class_0") for p in predictions]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-run", type=Path, default=Path("out/evaluation/flying_mattress/graph_raw"))
    parser.add_argument("--annotations", type=Path, default=Path("annotations/flying_mattress_presentation.json"))
    parser.add_argument("--yolop-source", type=Path, default=Path(".video-tools/yolop"))
    parser.add_argument("--output", type=Path, default=Path("out/evaluation/flying_mattress/baselines"))
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(REPO / ".video-tools/matplotlib"))
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.hub.set_dir(str(REPO / ".video-tools/torch-cache"))
    metadata = json.loads((args.graph_run / "run.json").read_text())
    if metadata.get("suppress_wide_bottom_boxes"):
        raise ValueError("Evaluation requires automatic predictions without the clip-specific wide-box filter")
    # Read annotations only to choose the evaluated frame IDs. Bboxes are not
    # passed to either baseline. Matching is done later by the evaluator.
    frame_ids = set(json.loads(args.annotations.read_text())["boxes_by_frame"])
    rows = [json.loads(line) for line in (args.graph_run / "predictions.jsonl").read_text().splitlines()]
    rows = [row for row in rows if str(row["frame_index"]) in frame_ids]
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "predictions.jsonl"
    if destination.exists():
        raise FileExistsError(destination)
    faster = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights="DEFAULT", min_size=480, max_size=854, rpn_post_nms_top_n_test=40,
        rpn_nms_thresh=0.5, rpn_score_thresh=0.05, box_score_thresh=0.05,
        box_nms_thresh=0.5, box_detections_per_img=100).eval()
    names = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]
    yolop = load_yolop(args.yolop_source)
    capture = cv2.VideoCapture(str(REPO / metadata["video"]))
    min_control_iou = 1.0
    try:
        with destination.open("w") as handle:
            for row in rows:
                capture.set(cv2.CAP_PROP_POS_FRAMES, row["frame_index"])
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Cannot decode frame {row['frame_index']}")
                methods, agreement = faster_baselines(faster, frame, [p["bbox_2d"] for p in row["proposals"]], names)
                methods["yolop_bdd100k"] = yolop_baseline(yolop, frame)
                min_control_iou = min(min_control_iou, agreement)
                handle.write(json.dumps({"frame_index": row["frame_index"],
                                          "timestamp_seconds": row["timestamp_seconds"],
                                          "methods": methods}, allow_nan=False) + "\n")
                print(f"Baseline frame {row['frame_index']}: " + ", ".join(f"{name}={len(v)}" for name,v in methods.items()), flush=True)
    finally:
        capture.release()
    source = json.loads((args.yolop_source / "source_revision.json").read_text())
    report = {"evaluated_frames": len(rows), "confidence_floor": 0.05, "max_final_detections": 100,
              "yolop": source, "yolop_preprocessing": "official letterbox 640, RGB, ImageNet normalization",
              "yolop_classes": 1, "faster_rcnn_weights": "COCO_V1",
              "faster_rcnn_preprocessing": "480 short edge, maximum 854; same stem resolution as VGAE",
              "faster_rcnn_standard_rpn": {"post_nms_proposals":1000,"nms_iou":0.7},
              "shared_proposal_controls": {"post_nms_proposals":40,"nms_iou":0.5},
              "minimum_shared_proposal_iou": min_control_iou,
              "baseline_anomaly_proxy": "1 - foreground confidence (not a trained unknown-object head)",
              "rpn_ranking": "objectness, higher means more object-like, not unknown probability",
              "ground_truth_boxes_used_for_inference": False, "display_annotations_used_for_predictions": False}
    (args.output / "run.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
