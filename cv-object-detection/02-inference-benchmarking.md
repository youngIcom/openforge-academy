# Inference Speed, Latency Benchmarking & Ultralytics YOLO Evaluation

An accurate detector that runs too slowly still fails on a moving conveyor belt or autonomous robot. Evaluating real-world deployment readiness requires measuring end-to-end latency fairly alongside standardized Ultralytics validation outputs.

## Latency, FPS & End-to-End Timing

Three speed numbers matter when deploying a vision model on workstations or edge hardware (e.g., NVIDIA Jetson):

| Metric | Definition | Formula / Components |
| --- | --- | --- |
| **Latency** | Time required to process a single image frame. | $\text{ms / frame}$ |
| **FPS (Frames Per Second)** | Throughput derived directly from latency. | $\text{FPS} = \frac{1000}{\text{latency (ms)}}$ |
| **End-to-End Latency** | The total delay actually experienced by the robot controller. | $\text{Preprocess} + \text{Inference} + \text{Postprocess (NMS)}$ |

For example, an end-to-end latency of **25 ms/frame** delivers:

$$\text{FPS} = \frac{1000}{25} = 40\text{ FPS}$$

> **Do Not Report Raw Forward-Pass Only:** Ignoring image resizing/normalization (`preprocess`) and Non-Maximum Suppression (`NMS`) produces artificially optimistic FPS figures that fail when integrated into a live camera loop.

## Rules for a Fair Inference Benchmark

To make timing comparisons reproducible across models, resolutions, and hardware targets, follow four strict rules:

1. **Warm-Up First (10–20 Iterations):** GPU kernels, CUDA contexts, and cuDNN autotuners incur one-time initialization overhead on the first few runs. Discard warm-up timings.
2. **Use `batch = 1`:** Live robots and camera streams process frames sequentially one at a time—not in offline batches of 32.
3. **Average ≥ 100 Runs & Report `p95`:** Mean latency hides occasional tail spikes (GC pauses, thermal throttling, busy frames with many NMS boxes). Reporting the **95th percentile (`p95`)** confirms whether real-time deadlines hold consistently.
4. **Log Full Context:** Always record the exact **hardware** (e.g., Jetson Orin Nano vs. RTX 4060), **input resolution** (`imgsz=640` vs. `320`), and **numerical precision** (`FP32`, `FP16`, or `INT8`).

```python
import time
import numpy as np
import torch
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)

# 1. Warm-up (15 iterations)
for _ in range(15):
    model.predict(dummy_frame, imgsz=640, verbose=False)

# 2. Measure 100 single-frame end-to-end runs
latencies_ms = []
for _ in range(100):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.predict(dummy_frame, imgsz=640, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

mean_ms = float(np.mean(latencies_ms))
p95_ms = float(np.percentile(latencies_ms, 95))
print(f"Mean: {mean_ms:.2f} ms ({1000.0 / mean_ms:.1f} FPS) | p95: {p95_ms:.2f} ms")
```

## Evaluating Models with Ultralytics YOLO

Ultralytics exposes a concise `.val()` API that computes mAP50, mAP50-95, per-class AP, stage-by-stage timing, and diagnostic plots automatically:

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
m = model.val(
    data="data.yaml",
    split="test",
    imgsz=640,
    conf=0.001,
    iou=0.6,
    plots=True,
)

print("mAP50 & mAP50-95:", m.box.map50, m.box.map)
print("Per-class mAP50-95:", m.box.maps)
print("Speed (ms/image):", m.speed)  # {'preprocess': ..., 'inference': ..., 'postprocess': ...}
```

### Why `conf=0.001` During `.val()`?

- **Validation (`conf=0.001`):** A very low confidence threshold ensures the full **Precision–Recall curve** is swept across all detections when computing AP and mAP.
- **Deployment (`conf ≈ F1 peak`):** The operational confidence threshold deployed on the robot is chosen *separately*—typically near the peak of the validation **F1–Confidence curve** (e.g., `0.40–0.50`).
- Setting `plots=True` automatically writes the PR curve, F1 curve, and normalized/raw confusion matrices into `runs/detect/val/` alongside `results.csv` (`metrics/mAP50(B)` and `metrics/mAP50-95(B)`).

## Structured Evaluation Lab & Report Checklist

A complete object-detection evaluation workflow follows five structured stages:

1. **Test-Set Validation (~25 min):** Evaluate `best.pt` on the held-out `test` split and record `mAP50`, `mAP50-95`, and per-class AP against project targets.
2. **Plot Interpretation (~25 min):** Inspect the PR curve, F1 curve, and confusion matrix; identify the weakest class and top class-confusion pairs.
3. **Cross-Hardware Benchmarking (~30 min):** Measure mean latency, `p95` latency, and end-to-end FPS on both workstation GPU and target edge device (`batch=1`).
4. **Manual Error Analysis (~40 min):** Collect ~20 FP and ~20 FN images from validation, categorize root causes, and rank by frequency and operational impact.
5. **Controlled Diagnosis Experiment (~50 min):** Apply **one** targeted improvement (e.g., fix annotations, add lighting augmentation, adjust `imgsz`, or rebalance classes), re-train as a new run, and compare before vs. after in an experiment tracker (such as MLflow or Weights & Biases).

### Evaluation Report Deliverables

- Metric comparison table against deployment targets (`mAP50`, `mAP50-95`, `FPS`, `mean/p95 latency`).
- Annotated PR curve and confusion matrix with written interpretation.
- Categorized FP/FN error analysis table and before/after run comparison.
- Top **three prioritized recommendations** for the next iteration.
