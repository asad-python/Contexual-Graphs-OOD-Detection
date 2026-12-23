"""Target-only localization and score-ranking diagnostics for one reviewed event."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def target_iou(boxes, target):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    target = np.asarray(target, dtype=np.float64)
    intersection = np.maximum(0, np.minimum(boxes[:, 2:], target[2:]) - np.maximum(boxes[:, :2], target[:2])).prod(axis=1)
    areas = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    target_area = np.maximum(0, target[2:] - target[:2]).prod()
    return intersection / np.maximum(areas + target_area - intersection, 1e-12)


def target_ap50(frames, targets, score_key="ranking_score"):
    """101-point interpolated AP for one target per annotated frame.

    Unmatched predictions and duplicate matches are false positives. Missed
    targets remain in the recall denominator; they are never assigned a score.
    """
    ranked = []
    for frame, target in targets.items():
        predictions = frames.get(frame, [])
        overlap = target_iou([p["bbox_2d"] for p in predictions], target)
        for prediction, iou in zip(predictions, overlap):
            ranked.append((float(prediction[score_key]), frame, float(iou)))
    ranked.sort(key=lambda p: -p[0])
    used = set()
    tp, fp = [], []
    for _, frame, iou in ranked:
        match = iou >= 0.5 and frame not in used
        if match:
            used.add(frame)
        tp.append(int(match)); fp.append(int(not match))
    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)
    recall = cumulative_tp / max(1, len(targets))
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1)
    interpolated = [float(precision[recall >= r].max()) if (recall >= r).any() else 0.
                    for r in np.linspace(0, 1, 101)]
    return float(np.mean(interpolated)), recall, precision


def conditional_roc(frames, targets):
    """Matched target proposals vs non-target proposals; ambiguous overlap ignored."""
    labels, scores = [], []
    ambiguous = 0
    for frame, target in targets.items():
        predictions = frames.get(frame, [])
        overlap = target_iou([p["bbox_2d"] for p in predictions], target)
        for prediction, iou in zip(predictions, overlap):
            if 0.1 < iou < 0.5:
                ambiguous += 1
                continue
            labels.append(int(iou >= 0.5))
            scores.append(float(prediction["ranking_score"]))
    positive = sum(labels); negative = len(labels) - positive
    if not positive or not negative:
        return {"auroc": None, "fpr95": None, "positives": positive, "negatives": negative,
                "ambiguous_ignored": ambiguous, "fpr": [], "tpr": []}
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    operating = np.where(tpr >= 0.95)[0][0]
    return {"auroc": float(roc_auc_score(labels, scores)), "fpr95": float(fpr[operating]),
            "positives": positive, "negatives": negative, "ambiguous_ignored": ambiguous,
            "fpr": fpr.tolist(), "tpr": tpr.tolist()}


def evaluate_method(frames, targets):
    if not targets:
        raise ValueError("No annotated target frames")
    best = {}
    matches = {}
    for frame, target in targets.items():
        predictions = frames.get(frame, [])
        overlap = target_iou([p["bbox_2d"] for p in predictions], target)
        best[frame] = float(overlap.max()) if len(overlap) else 0.
        matches[frame] = [p.get("label", "unclassified") for p,iou in zip(predictions,overlap) if iou >= 0.5]
    ap, recall_curve, precision_curve = target_ap50(frames, targets)
    has_confidence = any(p.get("confidence") is not None
                         for frame in targets for p in frames.get(frame, []))
    confidence_ap = None
    if has_confidence:
        confident = {frame: [p for p in frames.get(frame, []) if p.get("confidence") is not None]
                     for frame in targets}
        confidence_ap, _, _ = target_ap50(confident, targets, score_key="confidence")
    roc = conditional_roc(frames, targets)
    sensitivity = {}
    if has_confidence:
        for threshold in [0.05, 0.25, 0.5, 0.7]:
            hits = 0
            for frame,target in targets.items():
                retained = [p for p in frames.get(frame,[]) if p.get("confidence") is not None and p["confidence"] >= threshold]
                overlap = target_iou([p["bbox_2d"] for p in retained],target)
                hits += int(len(overlap) > 0 and overlap.max() >= 0.5)
            sensitivity[str(threshold)] = hits / len(targets)
    hits = sum(v >= .5 for v in best.values())
    top1_hits = 0
    for frame, target in targets.items():
        predictions = frames.get(frame, [])
        if predictions:
            highest = max(predictions, key=lambda p:p["ranking_score"])
            top1_hits += int(target_iou([highest["bbox_2d"]], target)[0] >= 0.5)
    return {"target_frames":len(targets), "localized_frames_iou50":hits,
            "top1_localized_frames_iou50":top1_hits,"top1_localization_recall50":top1_hits/len(targets),
            "localization_recall50":hits/len(targets), "localization_recall25":sum(v>=.25 for v in best.values())/len(targets),
            "mean_best_iou":float(np.mean(list(best.values()))), "target_ap50_by_ranking_score":ap,
            "target_ap50_by_confidence":confidence_ap,
            "conditional_auroc":roc["auroc"], "conditional_fpr95":roc["fpr95"],
            "conditional_positive_proposals":roc["positives"], "conditional_negative_proposals":roc["negatives"],
            "ambiguous_proposals_ignored":roc["ambiguous_ignored"], "confidence_sensitivity_recall50":sensitivity,
            "best_iou_by_frame":best, "matched_predicted_labels_by_frame":matches,
            "precision_recall_curve":{"recall":recall_curve.tolist(),"precision":precision_curve.tolist()},
            "roc_curve":{"fpr":roc["fpr"],"tpr":roc["tpr"]}}
