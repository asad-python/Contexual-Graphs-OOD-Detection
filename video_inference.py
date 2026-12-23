"""Draw class-agnostic region proposals and optional trained graph OOD scores."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision import transforms


def crop_preprocessing():
    return transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


@torch.inference_mode()
def extract_graph_features(image, boxes, backbone, preproc, device, crop_rounding="round"):
    """Raw DINO + geometry features, including the notebook's invalid-crop handling."""
    width, height = image.size
    embeddings = torch.zeros((len(boxes), backbone.num_features), device=device)
    crops, crop_indices, geo, pos = [], [], [], []
    for index, box in enumerate(boxes):
        x0, y0, x1, y1 = [float(v) for v in box]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
        geo.append([cx / width, cy / height, w / width, h / height,
                    w / h, w * h / (width * height)])
        pos.append([cx / width, cy / height])
        if not np.isfinite(box).all():
            continue
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        x0, y0 = max(0, min(x0, width - 1)), max(0, min(y0, height - 1))
        if crop_rounding == "round":
            x1, y1 = max(x0 + 1, min(x1, width)), max(y0 + 1, min(y1, height))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            if (x1 - x0) * (y1 - y0) > 0.98 * width * height:
                x0, y0, x1, y1 = x0 + 1, y0 + 1, x1 - 1, y1 - 1
            crop_box = tuple(int(round(v)) for v in [x0, y0, x1, y1])
        else:
            x1, y1 = max(0, min(x1, width - 1)), max(0, min(y1, height - 1))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            crop_box = tuple(int(v) for v in [x0, y0, x1, y1])
        crops.append(preproc(image.crop(crop_box)))
        crop_indices.append(index)
    for start in range(0, len(crops), 32):
        batch = torch.stack(crops[start:start + 32]).to(device)
        embeddings[crop_indices[start:start + 32]] = backbone(batch).float()
    geometry = torch.tensor(geo, dtype=torch.float32, device=device).reshape(-1, 6)
    positions = torch.tensor(pos, dtype=torch.float32, device=device).reshape(-1, 2)
    return torch.cat([embeddings, geometry], dim=1), positions


class GraphScorer:
    def __init__(self, path, device, backbone_name=None, samples=1, cache_dir=None,
                 feature_stats=None, backbone_weights=None, embedding_device=None):
        from graph_model import VGAE

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        metadata = checkpoint if "state_dict" in checkpoint else {}
        state = metadata.get("state_dict", checkpoint)
        saved_backbone = metadata.get("backbone_name")
        if saved_backbone and backbone_name and saved_backbone != backbone_name:
            raise ValueError("--backbone disagrees with the checkpoint's backbone_name")
        self.backbone_name = saved_backbone or backbone_name
        if not self.backbone_name:
            raise ValueError("A bare vgae.pt needs --backbone with the exact training model name.")
        self.in_dim = state["mu.g1.lin.weight"].shape[1]
        self.normalization = metadata.get("normalization", "train_zscore")
        self.crop_rounding = metadata.get("crop_rounding", "round")
        self.scaler_provenance = {}
        if self.normalization == "train_zscore":
            if feature_stats:
                with np.load(feature_stats, allow_pickle=False) as stats:
                    mean, std = stats["mu"].copy(), stats["sd"].copy()
                    if "metadata_json" in stats.files:
                        self.scaler_provenance = json.loads(str(stats["metadata_json"].item()))
            elif "feature_mean" in metadata and "feature_std" in metadata:
                mean, std = metadata["feature_mean"], metadata["feature_std"]
            else:
                raise ValueError("Notebook weights require --feature-stats containing the original "
                                 f"{self.in_dim}-element training feature mu and sd. Mahalanobis statistics "
                                 "and per-frame normalization cannot replace these.")
            self.feature_mean = torch.as_tensor(mean, dtype=torch.float32, device=device).flatten()
            self.feature_std = torch.as_tensor(std, dtype=torch.float32, device=device).flatten()
            if self.feature_mean.numel() != self.in_dim or self.feature_std.numel() != self.in_dim:
                raise ValueError(f"Feature statistics must each contain {self.in_dim} values")
            if (not torch.isfinite(self.feature_mean).all() or
                    not torch.isfinite(self.feature_std).all() or (self.feature_std <= 0).any()):
                raise ValueError("Feature statistics must be finite, with strictly positive sd")
        elif self.normalization != "per_graph_zscore":
            raise ValueError("Unsupported checkpoint feature normalization")
        if self.scaler_provenance.get("backbone_name", self.backbone_name) != self.backbone_name:
            raise ValueError("Feature statistics were estimated with a different visual backbone")
        self.exploratory = self.scaler_provenance.get("exact_training_statistics") is False
        hid = state["mu.g1.lin.weight"].shape[0]
        latent = state["mu.g2.lin.weight"].shape[0]
        self.model = VGAE(self.in_dim, hid=hid, z=latent).to(device).eval()
        self.model.load_state_dict(state, strict=True)
        self.k = int(metadata.get("knn_k", 6))
        self.samples, self.device = samples, device
        self.embedding_device = torch.device(embedding_device) if embedding_device else device
        if cache_dir:
            os.environ.setdefault("HF_HOME", str(Path(cache_dir) / "huggingface"))
        import timm

        backbone_kwargs = {"pretrained_cfg_overlay": {"file": str(backbone_weights)}} if backbone_weights else {}
        self.backbone = timm.create_model(
            self.backbone_name, pretrained=True, num_classes=0, **backbone_kwargs).to(self.embedding_device).eval()
        if self.backbone.num_features + 6 != self.in_dim:
            raise ValueError("Backbone feature dimension does not match the trained checkpoint")
        self.preproc = crop_preprocessing()

    def __call__(self, image, boxes):
        return self.score_graph(image, boxes)[0]

    @torch.inference_mode()
    def score_graph(self, image, boxes):
        from graph_model import knn_edges, normalize_features, node_scores

        if len(boxes) < 2:
            return None, np.empty((2, 0), dtype=np.int64)
        x, pos = extract_graph_features(image, boxes, self.backbone, self.preproc,
                                        self.embedding_device, self.crop_rounding)
        x, pos = x.to(self.device), pos.to(self.device)
        if self.normalization == "per_graph_zscore":
            x = normalize_features(x)
        else:
            x = torch.nan_to_num((x - self.feature_mean) / self.feature_std,
                                 nan=0.0, posinf=1e4, neginf=-1e4)
        edges = knn_edges(pos, self.k)
        scores = node_scores(self.model, x, edges, samples=self.samples)
        if not torch.isfinite(scores).all():
            raise RuntimeError("Non-finite graph scores; inspect checkpoint and frame features")
        return scores.cpu().numpy(), edges.cpu().numpy()


class RegionProposer:
    def __init__(self, device, max_proposals=40, min_size=480, max_size=854, weights=None):
        kwargs = dict(min_size=min_size, max_size=max_size,
                      rpn_post_nms_top_n_test=max_proposals,
                      rpn_nms_thresh=0.5, rpn_score_thresh=0.05)
        if weights:
            self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
                weights=None, weights_backbone=None, **kwargs)
            self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        else:
            self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
                weights="DEFAULT", **kwargs)
        self.model.to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, image):
        tensor = transforms.functional.to_tensor(image).to(self.device)
        original_size = tuple(tensor.shape[-2:])
        images, _ = self.model.transform([tensor])
        features = self.model.backbone(images.tensors)
        if isinstance(features, torch.Tensor):
            features = OrderedDict([("0", features)])
        proposals, _ = self.model.rpn(images, features)
        result = self.model.transform.postprocess(
            [{"boxes": proposals[0]}], images.image_sizes, [original_size])[0]
        boxes = result["boxes"]
        valid = ((boxes[:, 2] - boxes[:, 0]) >= 8) & ((boxes[:, 3] - boxes[:, 1]) >= 8)
        return boxes[valid].cpu().numpy()


def proposal_keep_mask(boxes, image_size, suppress_wide_bottom_boxes=False):
    """Optionally suppress broad lower-frame background proposals.

    This is an explicit dashcam heuristic, applied before graph construction.
    It does not depend on proposal rank or the test object's class.
    """
    keep = np.ones(len(boxes), dtype=bool)
    if not suppress_wide_bottom_boxes or len(boxes) == 0:
        return keep
    width, height = image_size
    box_width = boxes[:, 2] - boxes[:, 0]
    box_height = boxes[:, 3] - boxes[:, 1]
    wide_lower_region = (
        (box_width >= 0.85 * width)
        & (box_width * box_height >= 0.30 * width * height)
        & ((boxes[:, 1] + boxes[:, 3]) / 2 >= 0.55 * height)
        & (boxes[:, 3] >= 0.80 * height)
    )
    return ~wide_lower_region


def score_color(score, limits):
    """Blue/yellow/red relative score scale; this is not an OOD decision."""
    lo, hi = limits
    t = float(np.clip((score - lo) / max(hi - lo, 1e-6), 0, 1))
    low, middle, high = np.array([220, 180, 40]), np.array([0, 210, 255]), np.array([40, 40, 255])
    color = low + 2 * t * (middle - low) if t <= 0.5 else middle + (2 * t - 1) * (high - middle)
    return tuple(int(round(v)) for v in color)


def graph_edges_for_boxes(boxes, image_size, k=6):
    from graph_model import knn_edges

    width, height = image_size
    pos = [[(float(b[0]) + float(b[2])) / (2 * width),
            (float(b[1]) + float(b[3])) / (2 * height)] for b in boxes]
    return knn_edges(torch.tensor(pos, dtype=torch.float32).reshape(-1, 2), k).numpy()


def annotate(frame, boxes, scores, threshold, timestamp, proposal_ids=None, exploratory=False,
             *, edge_index=None, score_limits=None, label_style="scores"):
    output = frame.copy()
    centers = np.array([[(float(b[0]) + float(b[2])) / 2,
                         (float(b[1]) + float(b[3])) / 2] for b in boxes]).reshape(-1, 2)
    if edge_index is not None:
        edge_layer = output.copy()
        for source, target in np.asarray(edge_index).T:
            start = tuple(int(round(v)) for v in centers[source])
            end = tuple(int(round(v)) for v in centers[target])
            if start != end:
                cv2.arrowedLine(edge_layer, start, end, (230, 225, 215), 1,
                                cv2.LINE_AA, 0, 0.18)
        output = cv2.addWeighted(edge_layer, 0.75, output, 0.25, 0)
    # Draw higher-scoring boxes last, above graph edges and overlapping boxes.
    order = np.argsort(scores, kind="stable") if scores is not None and score_limits is not None else range(len(boxes))
    for index in order:
        box = boxes[index]
        possible_ood = scores is not None and threshold is not None and scores[index] >= threshold
        color = (40, 40, 255) if possible_ood else (0, 210, 255)
        if score_limits is not None and scores is not None and threshold is None:
            color = score_color(scores[index], score_limits)
        x0, y0, x1, y1 = [int(round(float(v))) for v in box]
        thickness = 3 if score_limits is not None and scores is not None and scores[index] >= score_limits[1] else 2
        cv2.rectangle(output, (x0, y0), (x1, y1), color, thickness)
        if edge_index is not None:
            center = tuple(int(round(v)) for v in centers[index])
            cv2.circle(output, center, 3, color, -1, cv2.LINE_AA)
        proposal_id = index if proposal_ids is None else proposal_ids[index]
        text = f"p{proposal_id:02d}"
        if scores is not None and label_style == "scores":
            text += f" {scores[index]:.2f}"
        if possible_ood:
            text += " possible OOD"
        if label_style != "none":
            cv2.putText(output, text, (x0, max(45, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, color, 1, cv2.LINE_AA)
    title = "Faster R-CNN region proposals | graph scoring pending"
    if scores is not None:
        title = "Graph anomaly scores | " + (
            f"OOD threshold {threshold:g}" if threshold is not None else "threshold unset")
        if exploratory:
            title = "Exploratory graph scores | estimated normalization"
    if edge_index is not None:
        title = "Directed KNN graph | " + title
    if score_limits is not None and scores is not None:
        title = "Directed KNN graph | relative VGAE score colours" if edge_index is not None else "Relative VGAE score colours"
        if exploratory:
            title += " | exploratory"
    cv2.rectangle(output, (0, 0), (output.shape[1], 33), (20, 20, 20), -1)
    cv2.putText(output, f"{timestamp:.2f}s | {title}", (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if score_limits is not None and scores is not None:
        height = output.shape[0]
        cv2.rectangle(output, (10, height - 94), (880, height - 38), (20, 20, 20), -1)
        cv2.putText(output, "Relative score colours: red = higher. No OOD decision threshold.",
                    (20, height - 74), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        lo, hi = score_limits
        for offset in range(180):
            color = score_color(lo + (hi - lo) * offset / 179, score_limits)
            cv2.line(output, (20 + offset, height - 64), (20 + offset, height - 52), color, 1)
        top = int(np.argmax(scores))
        top_id = top if proposal_ids is None else proposal_ids[top]
        legend = f"{lo:.0f} to {hi:.0f} | top: p{top_id:02d} {scores[top]:.1f}"
        cv2.putText(output, legend, (215, height - 52), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("out/video/flying_mattress"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--proposals-only", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--backbone", help="Exact training timm model; required for bare notebook weights")
    parser.add_argument("--backbone-weights", type=Path, help="Optional local pretrained visual-backbone weights")
    parser.add_argument("--feature-stats", type=Path, help="NPZ with training feature mu and sd for notebook weights")
    parser.add_argument("--threshold", type=float, help="OOD score threshold from separate validation data")
    parser.add_argument("--score-samples", type=int, default=1)
    parser.add_argument("--every", type=int, default=6, help="Process every Nth frame; preserve playback speed")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--max-proposals", type=int, default=40)
    parser.add_argument("--suppress-wide-bottom-boxes", action="store_true",
                        help="Filter very wide lower-frame road/dashboard proposals before graph scoring")
    parser.add_argument("--min-size", type=int, default=480)
    parser.add_argument("--max-size", type=int, default=854)
    parser.add_argument("--proposal-weights", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--embedding-device", help="Optional separate visual-feature device, such as mps on Apple Silicon")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--draw-graph", action="store_true", help="Draw the directed KNN edges actually used for graph scoring")
    args = parser.parse_args(argv)
    for name in ["score_samples", "every", "max_proposals", "min_size", "max_size", "threads"]:
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.threshold is not None and (not math.isfinite(args.threshold) or not args.checkpoint):
        parser.error("--threshold requires a graph checkpoint and a finite value")
    if args.feature_stats and not args.checkpoint:
        parser.error("--feature-stats requires a graph checkpoint")
    if args.draw_graph and not args.checkpoint:
        parser.error("--draw-graph requires a graph checkpoint")
    for path in [args.video, args.checkpoint, args.proposal_weights, args.feature_stats, args.backbone_weights]:
        if path is not None and not path.is_file():
            parser.error(f"File does not exist: {path}")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cache_dir = Path(__file__).resolve().parent / ".video-tools"
    torch.hub.set_dir(str(cache_dir / "torch-cache"))
    device = torch.device(args.device)
    output_video = args.output / "annotated.mp4"
    if output_video.exists():
        raise FileExistsError(f"Choose a new --output directory; already exists: {output_video}")
    scorer = GraphScorer(args.checkpoint, device, args.backbone,
                         args.score_samples, cache_dir, args.feature_stats,
                         args.backbone_weights, args.embedding_device) if args.checkpoint else None
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot decode {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = [int(capture.get(key)) for key in [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT]]
    if not math.isfinite(fps) or fps <= 0 or min(width, height) < 1:
        capture.release()
        raise RuntimeError("Video dimensions or frame rate are invalid")
    proposer = RegionProposer(device, args.max_proposals, args.min_size,
                              args.max_size, args.proposal_weights)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.save_frames:
        (args.output / "frames").mkdir(exist_ok=True)
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps / args.every, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError("Cannot create annotated MP4")
    processed, index = 0, 0
    try:
        with (args.output / "predictions.jsonl").open("w") as handle:
            while args.max_frames is None or processed < args.max_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % args.every:
                    index += 1
                    continue
                timestamp = index / fps
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                raw_boxes = proposer(image)
                keep = proposal_keep_mask(raw_boxes, image.size, args.suppress_wide_bottom_boxes)
                proposal_ids = np.flatnonzero(keep)
                boxes = raw_boxes[keep]
                scores, edge_index = scorer.score_graph(image, boxes) if scorer else (None, None)
                records = []
                for j, box in enumerate(boxes):
                    score = float(scores[j]) if scores is not None else None
                    records.append({"proposal_id": int(proposal_ids[j]), "bbox_2d": box.tolist(),
                                    "vgae_score": score,
                                    "possible_ood": bool(score >= args.threshold)
                                    if score is not None and args.threshold is not None else None})
                handle.write(json.dumps({
                    "frame_index": index, "timestamp_seconds": timestamp,
                    "graph_status": ("scored_exploratory" if scorer.exploratory else "scored") if scores is not None else (
                        "insufficient_nodes" if scorer else "checkpoint_not_supplied"),
                    "raw_proposal_count": len(raw_boxes),
                    "edge_index": edge_index.tolist() if edge_index is not None else None,
                    "filtered_proposals": [
                        {"proposal_id": int(j), "bbox_2d": raw_boxes[j].tolist(),
                         "reason": "wide_lower_frame_region"}
                        for j in np.flatnonzero(~keep)
                    ],
                    "proposals": records,
                }, allow_nan=False) + "\n")
                annotated = annotate(frame, boxes, scores, args.threshold, timestamp, proposal_ids,
                                     exploratory=scorer.exploratory if scorer else False,
                                     edge_index=edge_index if args.draw_graph else None)
                writer.write(annotated)
                if args.save_frames:
                    cv2.imwrite(str(args.output / "frames" / f"{index:06d}.jpg"), annotated)
                processed += 1
                index += 1
                print(f"Frame {index - 1}: {timestamp:.2f}s, {len(boxes)} proposals", flush=True)
    finally:
        capture.release()
        writer.release()
    if processed == 0:
        raise RuntimeError("No frames were decoded")
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metadata.update({"input_fps": fps, "output_fps": fps / args.every,
                     "processed_frames": processed, "width": width, "height": height,
                     "mode": "vgae_scores" if scorer else "region_proposals_only",
                     "backbone_name": scorer.backbone_name if scorer else None,
                     "normalization": scorer.normalization if scorer else None,
                     "scaler_provenance": scorer.scaler_provenance if scorer else None,
                     "knn_k": scorer.k if scorer else None,
                     "proposal_source": "Faster R-CNN ResNet50 FPN RPN before class filtering",
                     "audio": "Annotated output is silent; original clip retains audio"})
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {output_video} and predictions.jsonl ({processed} frames)")


if __name__ == "__main__":
    main()
