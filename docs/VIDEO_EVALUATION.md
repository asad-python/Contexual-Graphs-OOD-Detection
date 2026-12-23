# Flying-mattress quantitative pilot

This local experiment compares the **automatic** VGAE pipeline with the
BDD100K-pretrained [YOLOP autonomous-driving model](https://pytorch.org/hub/hustvl_yolop/)
and torchvision Faster R-CNN ResNet50-FPN COCO_V1. The manually edited red-box
presentation is not evaluated as a model prediction.

All 13 reviewed mattress-flight frames in
`annotations/flying_mattress_presentation.json` are used. They come from one
event, so this is a pilot case study rather than a general OOD benchmark.
Only the target is annotated; the rest of the video is not treated as verified
negative data. Original training normalization is missing and was estimated
from 200 local nuScenes image graphs, so all VGAE results are exploratory.

## Measured results

The localization criterion is any predicted box with IoU >= 0.50 against the
reference mattress box, regardless of its class. Detector confidence admission
is 0.05; VGAE uses all 40 automatic proposals without the video-specific
wide-bottom-box filter.

| Method | Mattress localization | Conditional target-ranking AUROC |
|---|---:|---:|
| VGAE, 40 raw proposals | 6/13 (46.2%) | 95.8% |
| YOLOP, BDD100K | 2/13 (15.4%) | 50.2% |
| Faster R-CNN, COCO, 1000 proposals at 480-pixel short edge | 8/13 (61.5%) | 40.1% |
| Faster R-CNN, road-user classes only | 3/13 (23.1%) | 40.3% |
| Same 40 proposals, RPN objectness | 6/13 (46.2%) | 66.4% |
| Same 40 proposals, ROI confidence rejection | 6/13 (46.2%) | 20.8% |

The detector anomaly proxy is **1 minus foreground confidence**, not a trained
unknown-object head. RPN objectness is an objectness control, not an OOD score.
AUROC uses matched mattress proposals (IoU >= 0.50) against other proposals
(IoU <= 0.10), ignoring intermediate overlap. Other proposals are not verified
ID objects, and missing target proposals do not enter the ROC positives. This
conditional target-ranking metric must be read alongside localization recall.

VGAE's target AP50 is **8.73%**, conditional FPR95 **14.79%**, and top-ranked
box localizes the mattress in **1/13 frames**. These limitations matter despite
the high conditional AUROC. There is no calibrated OOD decision threshold.

At confidence >= 0.25, YOLOP localizes 1/13 frames and Faster R-CNN 5/13.
Faster R-CNN's matching boxes include truck, bus, kite, traffic light, car and
cake labels; YOLOP matches are its known vehicle class. These baselines can put
boxes on the mattress without recognizing its novelty. It would be inaccurate
to claim that all conventional detectors fail to localize it.

These numbers support improved target ranking against the tested scores on
identical proposals. They do not establish that graph edges cause the benefit;
that needs a trained feature-only or no-context ablation. More independent
events and fully annotated normal driving clips are needed for general claims.

## Local artifacts

The exported [comparison package](../results/flying_mattress/README.md) is
included in the repository. It contains four playable MP4 files, the requested
two-row/three-column VGAE–YOLOP figure, six individual panels, predictions and
a copy of the complete metrics. Regenerate it with:

```bash
.venv-video-native/bin/python tools/export_mattress_comparison.py
.venv-video-native/bin/python tools/render_clean_mattress_comparison.py
```

The second command makes the text-free three-above/three-below presentation
and two text-free videos. Its top row uses the reviewed graph presentation;
its bottom row retains actual YOLOP predictions. It does not change the metrics.

Generated outputs are ignored by Git and remain available locally:

- `out/evaluation/flying_mattress/metrics/REPORT.md`: full protocol and results.
- `out/evaluation/flying_mattress/metrics/metrics.json`: exact values, curves,
  source hashes and run metadata.
- `out/evaluation/flying_mattress/metrics/metrics.csv`: summary metrics.
- `out/evaluation/flying_mattress/metrics/per_frame.csv`: matching and classes.
- `out/evaluation/flying_mattress/metrics/metrics.png` and `metrics.pdf`:
  localization and ranking plots.
- `out/evaluation/flying_mattress/metrics/curves.png`: target retrieval and
  per-frame IoU over the full reviewed interval.
- `out/evaluation/flying_mattress/metrics/comparison.png`: first, middle and last
  reviewed frames, showing automatic predictions and separate dashed references.

Target AP50 uses 101-point precision interpolation with one target per frame;
non-target boxes and duplicate matches are false positives. This is target
retrieval AP under the stated anomaly-score rankings, not COCO mAP. The full
report also gives detector-confidence-ranked target AP and confidence sweeps.

## Reproduce locally

Use the existing native environment or install the additional dependencies:

```bash
.venv-video-native/bin/python -m pip install -r requirements-evaluation.txt
.venv-video-native/bin/python tools/prepare_yolop.py
```

YOLOP source and weights are pinned to official revision
`8d8f68df318c71f01d6f813c024df646c7d1978f`. They are cached under
`.video-tools/yolop`, retaining the upstream license. The preprocessing matches
its official demo: RGB, 640-pixel letterbox, ImageNet normalization.

The video, graph checkpoint, official DINO weights and estimated feature scaler
must be present as described in [VIDEO_DEMO.md](VIDEO_DEMO.md). Run automatic
inference without presentation changes:

```bash
.venv-video-native/bin/python video_inference.py \
  --video data/videos/flying_mattress/event.mp4 --every 3 \
  --checkpoint vgae.pt --backbone vit_base_patch16_224.dino \
  --backbone-weights .video-tools/torch-cache/checkpoints/dino_vitbase16_pretrain.pth \
  --feature-stats out/video/normalization/estimated_feature_stats.npz \
  --output out/evaluation/flying_mattress/graph_raw \
  --device cpu --embedding-device mps --score-samples 8
```

MPS requires Apple Silicon and GPU access. `--embedding-device cpu` is supported
but slower. Eight-sample stochastic scores can vary slightly by device.

Run the baselines and evaluator:

```bash
.venv-video-native/bin/python tools/run_mattress_baselines.py \
  --output out/evaluation/flying_mattress/baselines_full
.venv-video-native/bin/python tools/evaluate_mattress.py
.venv-video-native/bin/python -m unittest discover -s tests -p 'test_*.py' -v
```

Baseline inference reads annotations only to choose the evaluated frame IDs;
target coordinates are not supplied to the models. The identical-pool controls
verify the raw RPN matches the saved graph boxes. The larger Faster R-CNN pool
uses 1000 proposals and RPN NMS 0.7 at the graph pipeline's 480/854 resolution,
with proposal score floor 0.05. This is not the untouched 800-pixel default.
YOLOP uses its official input resolution and no clip-specific filtering.

Inference scripts refuse to overwrite existing predictions. Use a fresh output
directory for another run; pass its paths to the evaluator with `--graph-run`,
`--baseline-run` and `--output`. Evaluation can regenerate its reports without
rerunning inference.
