# Diagnostic Mini Cases: Debugging 5 Real-World Robot Vision Failures

Theory comes alive when you inspect real symptoms, weigh competing hypotheses, and verify what happens after a single targeted fix. Below are five realistic debugging scenarios from a **plastic-vs.-can waste-sorting robot** (`target mAP50-95 ≥ 0.60`, `Recall ≥ 0.75`, `Precision ≥ 0.80`, `Jetson FPS ≥ 30`). Read the evidence first, try diagnosing each case yourself, then expand the analysis!

## Case 1 — Wildan: When Color Augmentation Destroys a Key Cue

### Scenario & Evidence

Wildan wanted his waste-sorting model to handle changing room lighting, so he cranked up hue augmentation (`hsv_h`) to the maximum. Looking at augmented training samples, blue plastic bottles turned orange and orange aluminum cans turned blue!

- **Loss Curve:** No large gap between training loss and validation loss (not diverging).
- **Confusion Matrix:** `52` plastic correct, `47` can correct, **41 cans misclassified as plastic**, and **38 plastics misclassified as cans**.
- **Validation `mAP50-95`:** Dropped from `0.64` → **`0.49`**.

### Diagnosis & Controlled Fix

- **Root Cause:** **Excessive color augmentation** (`hsv_h` too high). Color was a critical discriminative cue separating blue plastic bottles from orange cans; randomizing hue erased that signal.
- **Why Not Overfitting / Underfitting / Imbalance?** Train–val gap is small (not overfitting), the model already converged on corrupted cues (more epochs only nudges mAP to `0.50`), and class counts are balanced.
- **Action:** Lower `hsv_h` back to a realistic small range (e.g., `0.015`).

| Metric | Before | After Fix | Target |
| --- | :---: | :---: | :---: |
| Validation `mAP50-95` | `0.49` | **`0.68`** | `≥ 0.60` |
| Plastic ↔ Can Confusions | `41` | **`8`** | Lower is better |

## Case 2 — Cris: High Test mAP, Failing Under Dim Evening Lights

### Scenario & Evidence

Cris's detector sailed past targets on the test set (`mAP50-95 = 0.72`, `Recall = 0.84`). Every single one of his 900 training/test photos was captured in bright daylight. When the robot ran in the late afternoon under dim lighting, more than half the waste rolled right past the arm.

- **Daylight Test Set:** `mAP50-95 = 0.72`, `Recall = 0.84`.
- **On Robot (Dim Lighting):** `Recall = 0.41`, `Precision = 0.88`.
- **Dataset Audit:** **`0` out of `900`** training photos were taken in dim conditions.

### Diagnosis & Controlled Fix

- **Root Cause:** **Dataset distribution shift** — training and test data do not represent the robot's real operating environment.
- **Why Not Simply Lower Confidence to `0.15`?** Lowering the threshold only patches the symptom: recall edges up to `0.56` while precision collapses to `0.52` as dark shadows trigger false positives.
- **Action:** Collect dim-lighting robot images and add realistic brightness/value augmentation (`hsv_v`).

| Metric | Before | After Fix | Target |
| --- | :---: | :---: | :---: |
| Robot Recall (Dim) | `0.41` | **`0.79`** | `≥ 0.75` |
| Daylight Test `mAP50-95` | `0.72` | **`0.73`** | `≥ 0.60` |

## Case 3 — Dika: Low Precision Caused by Missing Labels

### Scenario & Evidence

Dika labeled 1,000 images in a single overnight sprint. His trained detector achieved strong Recall (`0.82`) but poor Precision (`0.58`) and `mAP50-95` (`0.55`). Inspecting a validation image with three plastic bottles on the belt revealed three accurate blue predicted boxes—but only **two** green ground-truth boxes!

- **FP Audit (40 False Positives inspected):** **`23` were real, unannotated objects**; only `17` were actual false detections.

### Diagnosis & Controlled Fix

- **Root Cause:** **Incomplete / noisy annotations** (missing ground-truth boxes). Correct predictions on unlabeled objects are unfairly scored as False Positives *and* teach the detector contradictory supervision during training.
- **Why Not Raise Threshold or Upgrade to YOLOv8s?** Raising the threshold hurts recall (`0.82 → 0.61`) without fixing broken labels; upgrading to YOLOv8s barely moves precision (`0.58 → 0.60`) while tanking Jetson FPS (`40 → 22`, below the `30 FPS` target).
- **Action:** Audit and repair missing labels across train/val/test, then retrain.

| Metric | Before | After Fix | Target |
| --- | :---: | :---: | :---: |
| Precision | `0.58` | **`0.86`** | `≥ 0.80` |
| Recall | `0.82` | **`0.84`** | `≥ 0.75` |

## Case 4 — Jemima: Good Model Sabotaged by an Over-Strict Threshold

### Scenario & Evidence

Jemima's model achieved a strong `mAP50-95 = 0.70` during evaluation. Worried about false grabs, she hardcoded an operational confidence threshold of **`0.85`** on the robot. Suddenly, lots of valid bottles and cans rolled past ignored.

- **On Robot (`conf = 0.85`):** `Precision = 0.97`, **`Recall = 0.48`** (target `≥ 0.75`).
- **Validation F1–Confidence Curve:** Peaks cleanly around **`conf = 0.45`**, far below `0.85`.

### Diagnosis & Controlled Fix

- **Root Cause:** **Deployment confidence threshold set far too high.** The trained weights are already healthy—no retraining is needed at all!
- **Action:** Lower the deployment confidence threshold to the validation F1 peak (`~0.45`).

| Metric | Before (`conf=0.85`) | After Fix (`conf=0.45`) | Target |
| --- | :---: | :---: | :---: |
| Robot Recall | `0.48` | **`0.86`** | `≥ 0.75` |
| Robot Precision | `0.97` | **`0.90`** | `≥ 0.80` |

## Case 5 — Nadia: Fast FPS, Blind to Small Objects

### Scenario & Evidence

Nadia mounted her robot camera high above the conveyor, making waste items appear small in the frame. Chasing high throughput, she trained with `imgsz=320`. At `320 × 320`, aluminum cans shrank to roughly **12 pixels** wide.

- **Loss Curve:** Healthy, small train–val gap (converged, no overfitting).
- **AP by Object Size:** Large = `0.78`, Medium = `0.55`, **Small = `0.21`** (target `≥ 0.50`).
- **Jetson Speed:** **`90 FPS`** (massive headroom above the `30 FPS` target).

### Diagnosis & Controlled Fix

- **Root Cause:** **Input resolution too small (`imgsz=320`)**, destroying fine pixel detail before the backbone ever sees the object.
- **Why Not Bigger Backbone at `imgsz=320` or More Epochs?** Switching to YOLOv8s at `320` only raises small-object AP to `0.27` because lost pixels cannot be invented by deeper layers; more epochs yields `0.23`.
- **Action:** Increase `imgsz` to **`640`**, trading excess FPS headroom (`90 → 40 FPS`, still comfortably above `30 FPS`) for huge small-object recovery.

| Metric | Before (`imgsz=320`) | After Fix (`imgsz=640`) | Target |
| --- | :---: | :---: | :---: |
| Small-Object AP | `0.21` | **`0.58`** | `≥ 0.50` |
| Jetson FPS | `90` | **`40`** | `≥ 30` |

## Summary Cheat Sheet: Evidence → Diagnosis → Single Action

| Case | Primary Evidence Signal | Diagnosis | Single Best Fix |
| --- | --- | --- | --- |
| **1 (Wildan)** | No train/val gap; strong color-class swap in confusion matrix | Excessive color augmentation | Reduce `hsv_h` to a realistic value |
| **2 (Cris)** | High daylight test recall (`0.84`), dim robot recall (`0.41`), 0 dim photos | Data mismatch / domain shift | Add dim-light photos + `hsv_v` augmentation |
| **3 (Dika)** | Low precision (`0.58`), 23/40 FPs are unlabeled real objects | Incomplete ground-truth labels | Audit & fix annotations, then retrain |
| **4 (Jemima)** | High `mAP` (`0.70`) & precision (`0.97`), low recall (`0.48`); F1 peaks at `0.45` | Confidence threshold too high | Lower deployment `conf` to `~0.45` (no retrain!) |
| **5 (Nadia)** | Small-object AP `0.21` vs. large `0.78`; huge FPS margin (`90` vs. `30`) | Input resolution too small | Raise `imgsz` from `320` to `640` |

> **Core Engineering Lesson:** Always read the evidence first—loss curves, per-class/per-size AP, confusion matrix, raw sample predictions, and real deployment conditions—before choosing **one** surgical fix. Test your diagnostic instincts in the **Quiz** tab!
