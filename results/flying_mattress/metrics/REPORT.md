# Flying-mattress pilot evaluation

The automatic VGAE pipeline localizes the mattress in 6/13 reviewed frames (46.2%), versus 2/13 for YOLOP and 8/13 for Faster R-CNN with the larger proposal pool. Localization here means overlap, irrespective of the predicted class. It does not mean that a model recognized a mattress.

VGAE uses raw Faster R-CNN proposals and assigns anomaly scores; it does not generate or refine bounding boxes. Its coverage equals the identical RPN control. The graph's ranking is stronger than both controls on that pool, but the highest-scoring box localizes the mattress in only 1/13 frames. A successful-looking manually edited presentation is not an automatic detection result.

## Protocol

- One 9.5-second, 24-FPS clip; graph inference on all 76 every-third frames. The evaluation uses all 13 reviewed mattress-flight frames (117–153, step 3). The other frames are not labeled negatives.
- These are manually reviewed presentation annotations reused as pilot reference boxes, not an independently annotated benchmark. All frames come from the same event and are strongly correlated; there are no statistical generalization claims.
- Reference coordinates are used only for matching. No manual target track, ego display node, or clip-specific wide-box suppression is used in the automatic graph run.
- VGAE: K=6, 40 raw proposals, eight-sample averaged node scores. Feature normalization is estimated from 200 original nuScenes image graphs (5,038 nodes), because the original training scaler is unavailable. All graph results are exploratory.
- YOLOP: pinned official BDD100K End-to-end weights, official RGB/ImageNet normalization and 640-pixel letterbox. Only its detection head is evaluated; drivable-area and lane outputs are not obstacle detections.
- Faster R-CNN: torchvision ResNet50-FPN COCO_V1, 480-pixel short edge / 854 maximum, 1000 post-NMS proposals with RPN NMS 0.7 and proposal score floor 0.05. This uses the same stem resolution as VGAE, not the untouched default 800-pixel configuration. The road-user subset keeps person, bicycle, car, motorcycle, bus and truck.
- Detector confidence floor 0.05, maximum 100 final boxes. Additional confidence sensitivity at 0.25, 0.50 and 0.70 is reported below; the official YOLOP demo uses 0.25.
- Identical-pool controls use the exact same 40 boxes as VGAE (verified minimum correspondence IoU 1.0): RPN objectness and ROI rejection score 1 minus maximum foreground softmax probability. The 40-proposal final-detector row additionally applies class regression and final NMS.

## Metric definitions

- **Localization R50:** fraction of the 13 target frames containing any predicted box with IoU >= 0.50. A known-class mislabel still counts as localization; this is candidate coverage, not calibrated OOD recall.
- **Top-1 R50:** fraction where the highest stated ranking score localizes the target. Every frame, including a missed-proposal frame, stays in the denominator.
- **Target AP50:** 101-point interpolated precision-recall area for mattress retrieval at IoU >= 0.50. One match per frame; duplicate and non-target boxes count as false positives. VGAE ranks by anomaly score; detector anomaly proxies rank by 1 minus confidence; RPN ranks by objectness. This is target-specific AP under stated rankings, not COCO mAP or general OOD AP. Detector-confidence AP is also shown separately.
- **Conditional target AUROC / FPR95:** proposal ranking with IoU >= 0.50 as positives and IoU <= 0.10 as negatives; intermediate overlaps are ignored. FPR95 is the first empirical operating point with TPR >= 0.95. Frames without a matched proposal cannot contribute positives here, so read this alongside localization recall. Other proposals are non-targets, not independently verified in-distribution objects. This is not a dataset-wide ID/OOD AUROC.

## Automatic results

| Method | Localization R50 | Top-1 R50 | Target AP50, stated rank | Conditional target AUROC | Conditional FPR95 |
|---|---:|---:|---:|---:|---:|
| VGAE (40 raw proposals) | 6/13 (46.2%) | 7.7% | 8.7% | 95.8% | 14.8% |
| YOLOP / BDD100K | 2/13 (15.4%) | 0.0% | 0.2% | 50.2% | 79.5% |
| Faster R-CNN / COCO (1000 proposals) | 8/13 (61.5%) | 0.0% | 1.1% | 40.1% | 97.5% |
| Faster R-CNN / road-user subset | 3/13 (23.1%) | 0.0% | 0.2% | 40.3% | 93.9% |
| RPN objectness (same 40 proposals) | 6/13 (46.2%) | 7.7% | 2.7% | 66.4% | 92.7% |
| ROI confidence rejection (same 40) | 6/13 (46.2%) | 0.0% | 0.6% | 20.8% | 95.3% |
| Faster R-CNN final boxes (40 proposals) | 6/13 (46.2%) | 0.0% | 2.1% | 36.1% | 94.1% |

The VGAE ROC uses 9 matched-target proposals and 507 other proposals; 4 intermediate overlaps are ignored. Its six covered target frames include duplicate proposals. The high conditional AUROC therefore does not imply reliable end-to-end detection.

## Detector confidence sensitivity

| Detector | R50 at 0.05 | R50 at 0.25 | R50 at 0.50 | R50 at 0.70 | Target AP50 ranked by confidence |
|---|---:|---:|---:|---:|---:|
| YOLOP / BDD100K | 15.4% | 7.7% | 7.7% | 0.0% | 0.2% |
| Faster R-CNN / COCO (1000 proposals) | 61.5% | 38.5% | 38.5% | 30.8% | 3.6% |
| Faster R-CNN / road-user subset | 23.1% | 15.4% | 15.4% | 7.7% | 0.6% |
| Faster R-CNN final boxes (40 proposals) | 46.2% | 38.5% | 38.5% | 23.1% | 3.7% |

## Misses and predicted classes

- **VGAE (40 raw proposals):** missed frames 117, 126, 129, 132, 135, 150, 153; labels on matching boxes: unclassified.
- **YOLOP / BDD100K:** missed frames 123, 126, 129, 132, 135, 138, 141, 144, 147, 150, 153; labels on matching boxes: vehicle_class_0.
- **Faster R-CNN / COCO (1000 proposals):** missed frames 126, 129, 132, 150, 153; labels on matching boxes: bus, cake, car, kite, traffic light, truck.

## Interpretation and limits

This event is a useful failure case for a driving detector: YOLOP misses most mattress-flight frames, and its matches are known vehicle predictions rather than explicit novelty detections. Faster R-CNN also puts boxes on the mattress, sometimes more often than this graph pipeline, while assigning unrelated known classes. It would be inaccurate to claim that conventional detectors never localize the mattress.

The evidence supports improved target-proposal ranking by this VGAE relative to the tested same-pool scores on one event. It does not isolate a causal benefit of graph edges: that requires a retrained no-context or feature-only baseline under the same protocol. The proposal misses, low target AP, and low top-1 recall remain practical limitations. No OOD threshold was calibrated, so this run does not establish thresholded precision, F1, false alarms per minute or a deployable detector.

For a broader evaluation, collect independent clips with several novel-object types, normal driving clips, and annotations for all relevant unknown objects. Choose thresholds on separate validation clips, recover the exact training scaler, and report proposal recall, object-level OOD AP, AUROC/FPR95, false alarms per minute and event detection latency on held-out clips. Resample by event, not adjacent frame, for uncertainty estimates.

## Files and reproduction

- `metrics.json`: exact values, per-frame IoUs/classes, curves, source hashes and run metadata.
- `metrics.csv` / `per_frame.csv`: summary and frame-level results.
- `metrics.png` / `metrics.pdf`: localization and same-proposal ranking figure.
- `curves.png`: target retrieval and complete per-frame localization curves.
- `comparison.png`: chronologically first, middle and last annotated frames. White dashed boxes are references; graph shows its top three scores and baselines show confidence >= 0.25. No oracle selection is used.

From the repository root:

```bash
.venv-video-native/bin/python tools/evaluate_mattress.py
```

See `docs/VIDEO_EVALUATION.md` for inference and baseline setup commands.

Sources: [YOLOP official model](https://pytorch.org/hub/hustvl_yolop/), [pinned YOLOP source](https://github.com/hustvl/YOLOP/tree/8d8f68df318c71f01d6f813c024df646c7d1978f), [torchvision Faster R-CNN](https://docs.pytorch.org/vision/0.17/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html).
