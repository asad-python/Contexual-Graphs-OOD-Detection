# Flying-mattress videos and model comparison

This folder contains the saved 9.5-second incident, the requested presentation,
automatic results including errors, and a VGAE/YOLOP comparison. Download the
MP4 files to play them if GitHub shows a download page.

| File | Contents |
|---|---|
| [01_original_clip.mp4](01_original_clip.mp4) | Basic, unannotated incident; 24 FPS with original audio. |
| [02_latest_graph_presentation.mp4](02_latest_graph_presentation.mp4) | Latest red mattress / green traffic presentation, directed K=6 display graph and symbolic ego reference; 8 FPS. The red mattress track is manually reviewed annotation. |
| [03_vgae_automatic_errors.mp4](03_vgae_automatic_errors.mp4) | Raw automatic VGAE output at 8 FPS, including wide road/dashboard proposals and missed targets. No clip-specific wide-box suppression. |
| [04_vgae_vs_yolop.mp4](04_vgae_vs_yolop.mp4) | Synchronized automatic comparison over all 76 sampled frames: VGAE top three scores on the left; YOLOP confidence >= 0.25 on the right. Dashed white boxes are references during the annotated flight interval. |
| [05_graph_presentation_no_text.mp4](05_graph_presentation_no_text.mp4) | Latest red/green K=6 presentation with no added caption or ego label; reviewed red track, green traffic boxes and white directed graph. |
| [06_graph_vs_yolop_no_text.mp4](06_graph_vs_yolop_no_text.mp4) | Text-free stacked comparison: reviewed graph presentation above and actual YOLOP detections below, over the complete incident. |

The latest presentation illustrates the requested style; its reviewed red boxes
are not counted as automatic detections. In automatic VGAE outputs, scores and
relative colors do not establish an OOD decision threshold.

## Text-free graph presentation and YOLOP comparison

![Three graph-presentation frames above and the same three YOLOP frames below](comparison_2x3_no_text.png)

This layout has exactly three panels above and three below, with no added text,
captions, titles, labels, margins or reference boxes on the YOLOP row. The original
footage's watermark and dashcam overlay are retained. The upper panels reuse the
reviewed red mattress track, filtered green traffic, six-neighbor directed display
graph and unlabeled ego marker. The reviewed red boxes are annotations, not
automatic VGAE detections; the display graph is separate from the scoring graph.

The lower panels show every saved YOLOP detection at confidence >= 0.25. No
detections were removed to create mattress misses. At frames 138, 141 and 147,
YOLOP has vehicle boxes and no mattress match at IoU >= 0.50.

Download the clean [PNG](comparison_2x3_no_text.png),
[JPG](comparison_2x3_no_text.jpg), [PDF](comparison_2x3_no_text.pdf), or
[individual panels](frames_no_text/). Provenance and video checks are saved in
[comparison_no_text.json](comparison_no_text.json).

```bash
.venv-video-native/bin/python tools/render_clean_mattress_comparison.py
```

## Three frames above and the same three below

![VGAE top-three proposals above and YOLOP detections below](comparison_2x3.png)

The top row shows the **three highest-scoring automatic VGAE proposals**, not
three manually supplied target boxes. The bottom row shows **YOLOP predictions
at confidence >= 0.25** for the same frames. Red marks a shown prediction whose
IoU with the reviewed reference is >= 0.50; other shown predictions are green.
Dashed white marks the reference. This red/green coloring uses reference overlap
for evaluation and is not an automatic unknown-class decision.

These are selected illustrative successes for the VGAE proposal ranking and
misses for YOLOP. They are not a replacement for the complete 13-frame metrics.
The large green proposal is retained because it is among the VGAE's highest
scores in these frames.

| Frame | Time in clip | First matching VGAE rank | Matching IoU | YOLOP matching box |
|---|---:|---:|---:|---|
| 138 | 5.750 s | 2 | 0.896 | None |
| 141 | 5.875 s | 2 | 0.928 | None |
| 147 | 6.125 s | 1 | 0.886 | None |

The YOLOP misses in these three frames also hold at the lower 0.05 confidence
floor used for the main evaluation. Download the [PNG](comparison_2x3.png),
[PDF](comparison_2x3.pdf), or the six individual images in [frames/](frames/).

## Full pilot metrics

Across all 13 reviewed target frames, any-box localization at IoU >= 0.50 is
6/13 for the VGAE proposal pipeline, 2/13 for YOLOP, and 8/13 for Faster R-CNN
with 1000 proposals at a 480-pixel short edge. Detector admission confidence is
0.05. Localization ignores the predicted class, so a truck/kite/traffic-light
mislabel can still count as box coverage.

The VGAE target AP50 is 8.73%, conditional target-proposal AUROC 95.8%, and
conditional FPR95 14.79%. Its top-ranked proposal matches the mattress in only
1/13 frames. Conditional ranking excludes missed proposals and does not measure
end-to-end detection reliability. This is one correlated event with estimated
training normalization; all graph results are exploratory.

- [Complete metric definitions, results and limitations](metrics/REPORT.md)
- [Summary CSV](metrics/metrics.csv) and [frame-level CSV](metrics/per_frame.csv)
- [Exact metrics and provenance](metrics/metrics.json)
- [Metric figure](metrics/metrics.png) and [curves](metrics/curves.png)
- [Saved automatic predictions and run metadata](predictions/)
- [Export manifest, frame selection and decoded-video checks](manifest.json)
- [SHA-256 file checksums](SHA256SUMS)

## Reproduce the exports

The required local inference outputs are described in
[VIDEO_DEMO.md](../../docs/VIDEO_DEMO.md) and
[VIDEO_EVALUATION.md](../../docs/VIDEO_EVALUATION.md). From the repository root:

```bash
.venv-video-native/bin/python tools/export_mattress_comparison.py
```

YOLOP evaluation frames are reused. The exporter infers YOLOP on the remaining
sampled frames for the complete side-by-side video, and saves those predictions.
Repeated exports reuse that cache. The original 13-frame evaluation is unchanged.
All four exported videos are H.264 MP4 files and were decoded in full after export.

Source: [Dramatic Moment Mattress Flies Off Truck Captured on Dashcam](https://video.storyful.com/record/33322),
Tina Callahan via Storyful. The source watermark is retained. The clip uses the
first incident pass (8.0–17.5 seconds of the source), excluding later replays.
