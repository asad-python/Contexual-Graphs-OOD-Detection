# Flying-mattress video experiment

Source: [Storyful public playback](https://video.storyful.com/record/33322),
credited to Tina Callahan via Storyful. The downloaded playback retains its
watermark. It is 71.125 seconds, including repeated versions of the incident.

Prepared local files (media and generated outputs are excluded from Git):

- `data/videos/flying_mattress/source.mp4`: complete playback.
- `data/videos/flying_mattress/event.mp4`: source seconds 8–17.5, one continuous
  9.5-second pass at 24 FPS, including the approach and aftermath.
- `data/videos/flying_mattress/event.contact.jpg`: timestamped contact sheet.
- `out/video/mattress_proposals/annotated.mp4`: initial region proposals at 4 FPS,
  preserving the clip's playback duration. The annotated output is silent.
- `out/video/mattress_proposals/predictions.jsonl`: proposal coordinates and
  timestamps for the 38 processed frames. OOD scores and flags are unset.

The initial Faster R-CNN region proposals visibly enclose the flying mattress
around clip seconds 5.75 and 6.00 (source seconds 13.75 and 14.00). This establishes
candidate localization; graph OOD detection has not yet been evaluated. The
proposals also include background regions and overlapping boxes.

## Local environment and reproduction

The repository-local `.venv-video` uses the existing Python installation's
PyTorch 2.2.2. Video dependencies are listed in `requirements-video.txt`.
The faster `.venv-video-native` environment uses native ARM Python 3.11 and the
same PyTorch/torchvision versions. It can extract DINO features on the Apple GPU
while keeping the proposal detector and graph operations on the CPU.

```bash
python -m venv --system-site-packages .venv-video
.venv-video/bin/python -m pip install -r requirements-video.txt
.venv-video/bin/python tools/download_mattress.py
.venv-video/bin/python tools/prepare_video.py \
  --input data/videos/flying_mattress/source.ts \
  --output data/videos/flying_mattress/event.mp4 --start 8 --end 17.5
.venv-video/bin/python video_inference.py \
  --video data/videos/flying_mattress/event.mp4 \
  --proposals-only --output out/video/mattress_proposals --save-frames
```

To remove the oversized road/dashboard candidate, add
`--suppress-wide-bottom-boxes`. This optional filter removes candidates at least
85% of the image width and 30% of its area, with a centre below 55% of the image
height and a bottom edge below 80%. It runs before graph scoring, preserves the
other boxes and their original proposal numbers, and records excluded boxes in
`filtered_proposals` in the output JSONL. It is a camera-view heuristic, not a
learned background classifier; include the same setting during calibration.
Large genuine objects can also satisfy this rule.

Download, preparation, and inference refuse to overwrite existing outputs.
Choose a new output path when repeating a run. Detector and embedding weights
download on first use; the inference entry point stores caches in `.video-tools`.

## Using the supplied notebook checkpoint

`vgae.pt` loads successfully and expects 774 input features: 768 visual features
and six geometric features. This matches the notebook's
`vit_base_patch16_224.dino` fallback. Its weights do **not** contain the feature
normalization statistics used in notebook training.

The notebook uses a training-set mean and standard deviation; the modular
`context_graph.py` uses per-graph normalization. These cannot be interchanged for
an already trained checkpoint. Mahalanobis statistics are also different.

The notebook's normalization cell now saves `vgae_feature_stats.npz` and retains
`VGAE_FEATURE_MU` and `VGAE_FEATURE_SD` before later cells reuse `mu` and `sd`.
If the original statistics were not saved, rebuild the **raw** graphs using the
graph-building cell (cell index 11), then run the normalization cell (index 12)
with the same training data, graph ordering, and embedding setup. This exports
the scaler without retraining the saved model. Do not compute it from graphs
that have already been normalized. Copy the resulting NPZ beside `vgae.pt`.

```bash
.venv-video/bin/python video_inference.py \
  --video data/videos/flying_mattress/event.mp4 \
  --checkpoint vgae.pt --backbone vit_base_patch16_224.dino \
  --feature-stats vgae_feature_stats.npz \
  --output out/video/mattress_graph --save-frames
```

This writes graph anomaly scores, not calibrated OOD decisions. Add `--threshold`
only with a threshold selected using separate validation scenes processed with
the same proposal generator and scoring settings. Scores are not probabilities.
No threshold is estimated from the test incident.

Training with the modular script now also saves `vgae_checkpoint.pt` containing
the model weights, backbone name, KNN setting and normalization policy. That
self-contained checkpoint can be passed directly with `--checkpoint`.

The video pipeline reuses the repository's graph architecture and score through
`graph_model.py`. Its KNN implementation uses PyTorch and does not require the
compiled `torch-cluster` extension. Frames are processed independently; tracking
and temporal anomaly reasoning are not implemented.

## Local dataset and exploratory normalization

The original dataset is available at `../Asad/Graph_Approach/nuscenes`; all 2,424
camera images selected by the notebook's indexing are present. The checkpoint
at `../Asad/Graph_Approach/data/Asad/NuScenesMiniNovel/vis_results/test_results/checkpoints/vgae.pt`
is byte-for-byte identical to the supplied `vgae.pt`. That directory contains
saved results, but no augmented training images, detection JSON files, or saved
input scaler.

For an exploratory run, the scaler can instead be estimated from the original
nuScenes ID data. This uses the SDK's original 3D-to-2D box projection, the
notebook's sample/camera ordering, and the same DINO crop features. It uses no
frames from the mattress video. The NPZ and companion JSON explicitly record
`exact_training_statistics: false`, and inference propagates that provenance
into `run.json` and the video banner.

```bash
.venv-video-native/bin/python tools/estimate_feature_stats.py \
  --dataset ../Asad/Graph_Approach/nuscenes --graphs 200 \
  --device mps \
  --backbone-weights .video-tools/torch-cache/checkpoints/dino_vitbase16_pretrain.pth
.venv-video-native/bin/python video_inference.py \
  --video data/videos/flying_mattress/event.mp4 --every 3 \
  --checkpoint vgae.pt --backbone vit_base_patch16_224.dino \
  --backbone-weights .video-tools/torch-cache/checkpoints/dino_vitbase16_pretrain.pth \
  --feature-stats out/video/normalization/estimated_feature_stats.npz \
  --device cpu --embedding-device mps --score-samples 8 \
  --suppress-wide-bottom-boxes --save-frames \
  --output out/video/mattress_graph_exploratory
```

The local DINO file is the original pretrained backbone from
[the DINO authors](https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth).
The estimate caches each image's raw features, so interrupted extraction can be
resumed without recomputing completed images. This provides a transfer
experiment with the existing graph weights; it does not reproduce the original
training normalization or establish calibrated OOD accuracy.

The local estimate uses 200 graphs, 5,038 annotated object regions, and 774
features. The resulting `out/video/mattress_graph_exploratory/` run uses the
supplied graph checkpoint and retains its eight-sample averaged VGAE scores.
No OOD decision threshold is applied.

## Directed graph and score-coloured visualization

The notebook has several visualization modes. Its `draw_frame_with_graph` and
`overlay_graph_on_image` functions colour boxes red using the OOD ground-truth
labels. Another notebook cell colours boxes by model scores. A red annotated
ground-truth box and a red high-score prediction have different meanings.

The initial video renderer showed numeric scores without graph edges. Future
inference runs can add `--draw-graph`; the exact directed `edge_index` used for
scoring is now also saved in every frame's JSON record.

To visualize the existing saved scores without rerunning the neural model:

```bash
.venv-video-native/bin/python tools/render_graph_video.py \
  --input-run out/video/mattress_graph_exploratory \
  --output out/video/mattress_graph_overlay --label-style ids
```

This draws directed KNN arrows, node centres, and score-coloured boxes. Higher
scores appear red; the display range is fixed across the clip using its 5th and
95th score percentiles. This range affects colours only. It does not create an
OOD decision threshold or change the saved scores or `possible_ood` flags.
The video legend explicitly states that red means a higher relative score.
For earlier runs without saved edges, edges are reconstructed using the same
normalized box centres, camera dimensions, KNN function, and K=6 used in scoring.

## Red mattress and green traffic presentation

`tools/render_mattress_presentation.py` makes a separate annotated presentation.
It draws one reviewed red mattress box during the visible flight and green
traffic boxes from Faster R-CNN's final classifier and box regressor. Confidence
filtering and nonmaximum suppression remove weak/background and duplicate
proposals. The road/dashboard filter remains enabled.

```bash
.venv-video-native/bin/python tools/render_mattress_presentation.py
```

The target track is stored in
`annotations/flying_mattress_presentation.json`. Its red colour is an annotation,
not an automatic OOD prediction. The displayed KNN graph illustrates the shown
objects; it is separate from the original VGAE scoring graph. The original
scores, graph-video outputs and predictions remain unchanged. The presentation
video and its `display_annotations.jsonl` record this distinction explicitly.

The matching-style version removes object text and uses the exact palette from
the notebook's directed graph overlay: BGR green `(0, 200, 0)`, red `(0, 0, 200)`
and white arrows. It retains unboxed context proposal centres so every graph
node can receive six distinct neighbour connections even when fewer than seven
objects have visible boxes. Context points do not add road/background boxes.

```bash
.venv-video-native/bin/python tools/render_mattress_presentation.py \
  --reuse-presentation out/video/mattress_red_green_presentation \
  --output out/video/mattress_style_k6 --neighbors 6
```

The existing traffic detections and reviewed target boxes are reused without
rerunning inference. The graph remains an explicitly annotated display graph;
its nodes include the additional context points recorded in each output frame.

## Ego reference and the six-camera training setup

`build_graphs` in both the notebook and `context_graph.py` constructs one graph
inside the camera loop. The six nuScenes cameras supply separate camera-image
graphs to the shared VGAE. There is no cross-camera graph fusion or fixed
six-image input tensor in this implementation. The six-panel video is a
visualization layout. K=6 is the graph's neighbour count, independent of the
number of cameras.

The actual dashcam inference used each frame's object proposals, DINO crop
features plus the same six geometric features, a KNN graph, and the saved VGAE
weights. This is a per-image transfer experiment with estimated normalization;
it does not establish performance across six camera views. The red-only
presentation videos use reviewed annotations and remain separate from that
model-score output.

Training graphs contain object nodes, with no explicit ego-vehicle node. The
optional ego reference is therefore a symbolic display node, placed at the
bottom-centre camera/vehicle location. It has six neighbour connections in the
annotated display graph, and is not passed to the VGAE or assigned a detection
box. Adding a meaningful ego node to model inference would require defining its
features and training/validating the graph construction accordingly.

```bash
.venv-video-native/bin/python tools/render_mattress_presentation.py \
  --reuse-presentation out/video/mattress_red_green_presentation \
  --output out/video/mattress_style_k6_ego --neighbors 6 --show-ego
```

For evaluation, annotate a fixed set of frames and measure proposal coverage,
graph anomaly scores, and false alarms separately. Keep manual boxes and labels
out of automatic inference. Night-time lighting and the change from annotated
training boxes to region proposals can both affect transfer to this clip.

The completed automatic-model pilot, YOLOP/Faster R-CNN comparisons, metrics
and reproduction commands are documented in [VIDEO_EVALUATION.md](VIDEO_EVALUATION.md).
The original, presentation and automatic-error videos, side-by-side video and
six-panel comparison are saved in the [comparison package](../results/flying_mattress/README.md).
Estimating feature statistics also requires the official `nuscenes-devkit` SDK,
which is listed in the repository's main `requirements.txt`.
