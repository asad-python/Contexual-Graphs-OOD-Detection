"""Estimate a feature scaler from original nuScenes ID images for an exploratory run.

This does not recover the exact scaler from unavailable augmented training images.
The saved provenance marks the estimate so video outputs are labelled accordingly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--output", type=Path,
                        default=Path("out/video/normalization/estimated_feature_stats.npz"))
    parser.add_argument("--backbone", default="vit_base_patch16_224.dino")
    parser.add_argument("--backbone-weights", type=Path)
    parser.add_argument("--graphs", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.graphs < 1:
        parser.error("--graphs must be positive")
    if args.output.exists():
        parser.error(f"Already exists: {args.output}")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(REPO / ".video-tools/matplotlib"))
    os.environ.setdefault("HF_HOME", str(REPO / ".video-tools/huggingface"))
    torch.hub.set_dir(str(REPO / ".video-tools/torch-cache"))
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    import timm
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.geometry_utils import BoxVisibility, view_points
    from video_inference import crop_preprocessing, extract_graph_features

    root = args.dataset.resolve()
    jsondir = root / args.version
    load = lambda name: json.loads((jsondir / name).read_text())
    rows = load("sample_data.json")
    samples = {r["token"]: r for r in load("sample.json")}
    scenes = load("scene.json")
    sensors = {r["token"]: r for r in load("sensor.json")}
    calibrated = {r["token"]: r for r in load("calibrated_sensor.json")}
    # Match the notebook's table-order overwrite of each sample/camera entry,
    # including non-keyframe sample_data rows.
    sample_to_camera = {}
    for row in rows:
        channel = sensors[calibrated[row["calibrated_sensor_token"]]["sensor_token"]]["channel"]
        if channel.startswith("CAM_"):
            sample_to_camera.setdefault(row["sample_token"], {})[channel] = row
    nusc = NuScenes(version=args.version, dataroot=str(root), verbose=False)
    kwargs = {"pretrained_cfg_overlay": {"file": str(args.backbone_weights)}} if args.backbone_weights else {}
    backbone = timm.create_model(args.backbone, pretrained=True, num_classes=0, **kwargs).to(device).eval()
    preproc = crop_preprocessing()
    channels = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
    cache_dir = args.output.parent / "feature_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    collected, manifest = [], []
    for scene in scenes:
        sample_token = scene["first_sample_token"]
        while sample_token:
            for channel in channels:
                row = sample_to_camera.get(sample_token, {}).get(channel)
                if row is None:
                    continue
                image_path = root / row["filename"]
                if not image_path.is_file():
                    continue
                _, objects, intrinsic = nusc.get_sample_data(row["token"], box_vis_level=BoxVisibility.ANY)
                boxes = []
                for obj in objects:
                    projected = view_points(obj.corners(), intrinsic, normalize=True)
                    boxes.append([float(projected[0].min()), float(projected[1].min()),
                                  float(projected[0].max()), float(projected[1].max())])
                if len(boxes) < 2:
                    continue
                stat = image_path.stat()
                fingerprint = json.dumps({"path": str(image_path), "mtime": stat.st_mtime_ns,
                                          "size": stat.st_size, "boxes": boxes,
                                          "backbone": args.backbone, "crop_rounding": "round"}, sort_keys=True)
                key = hashlib.sha256(fingerprint.encode()).hexdigest()
                cached = cache_dir / f"{key}.npy"
                if cached.exists():
                    features = torch.from_numpy(np.load(cached, allow_pickle=False))
                else:
                    with Image.open(image_path) as image:
                        features, _ = extract_graph_features(image.convert("RGB"), boxes, backbone,
                                                             preproc, device, "round")
                    features = features.cpu().clone()
                    np.save(cached, features.numpy())
                if features.shape != (len(boxes), backbone.num_features + 6) or not torch.isfinite(features).all():
                    raise RuntimeError(f"Invalid feature matrix for {row['token']}")
                collected.append(features)
                manifest.append({"sample_data_token": row["token"], "scene": scene["name"],
                                 "channel": channel, "filename": row["filename"], "nodes": len(boxes)})
                print(f"Feature graphs {len(collected)}/{args.graphs}: {scene['name']} {channel}, {len(boxes)} nodes", flush=True)
                if len(collected) >= args.graphs:
                    break
            if len(collected) >= args.graphs:
                break
            sample_token = samples[sample_token]["next"]
        if len(collected) >= args.graphs:
            break
    if len(collected) < args.graphs:
        raise RuntimeError(f"Only {len(collected)} valid graphs; requested {args.graphs}")
    raw = torch.cat(collected).float()
    mean = raw.mean(dim=0).numpy()
    std = raw.std(dim=0).clamp_min(1e-3).numpy()
    metadata = {"kind": "estimated_from_original_nuscenes", "exact_training_statistics": False,
                "dataset_root": str(root), "version": args.version, "backbone_name": args.backbone,
                "crop_rounding": "round", "graphs": len(collected), "nodes": len(raw),
                "feature_extraction_device": args.device,
                "note": "Original nuScenes ID images; augmented training images and original scaler unavailable",
                "method": "Notebook graph ordering; mean and unbiased std over first valid graphs; sd clamped at 1e-3"}
    np.savez_compressed(args.output, mu=mean, sd=std, metadata_json=json.dumps(metadata))
    args.output.with_suffix(".json").write_text(json.dumps({**metadata, "manifest": manifest}, indent=2) + "\n")
    print(f"Saved exploratory normalization: {args.output}, {len(raw)} nodes, {len(mean)} features", flush=True)


if __name__ == "__main__":
    main()
