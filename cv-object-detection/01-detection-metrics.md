# Object Detection Metrics: IoU, TP/FP/FN, Precision, Recall, F1, PR Curve & mAP

A trained YOLO detector might report an impressive overall mAP—yet a waste-sorting robot on a conveyor belt still lets aluminum cans slip past undetected. Evaluating object detection properly requires measuring localization accuracy, per-class performance, and failure modes before deciding whether a model is ready to deploy.

## The Measure → Diagnose → Improve Workflow

Every evaluation metric must lead to an engineering decision: **is the model ready for deployment, or what specific failure must be fixed first?**

```text
  1. MEASURE                       2. DIAGNOSE                      3. IMPROVE
  +---------------------------+    +---------------------------+    +---------------------------+
  | - IoU & TP / FP / FN      | -> | - Underfitting / Overfit  | -> | - Data & annotation audit |
  | - Precision, Recall, F1   |    | - Class imbalance         |    | - Targeted augmentation   |
  | - PR Curve, AP, mAP       |    | - Error analysis (FP/FN)  |    | - Hyperparameter tuning   |
  | - Confusion matrix        |    |                           |    | - Log as a new run        |
  | - Latency & FPS           |    |                           |    |   (1 change per run!)     |
  +---------------------------+    +---------------------------+    +---------------------------+
```

## Intersection over Union (IoU)

**IoU** measures how tightly a predicted bounding box aligns with the ground-truth box:

$$\text{IoU} = \frac{\text{Area of Intersection}}{\text{Area of Union}}$$

- $\text{IoU} = 0$: Boxes do not overlap at all.
- $\text{IoU} = 1$: Prediction matches ground truth pixel-for-pixel.
- A detection is counted as a spatial **match** if $\text{IoU} \ge \tau$ (commonly $\tau = 0.5$).

> **Why IoU Matters in Robotics:** Even if the class label (`bottle` or `nut`) is right, a low IoU means the box center is shifted—causing a robotic gripper to miss the grasp point entirely.

## TP, FP, FN — and Why True Negative (TN) Is Not Used

In object detection, predictions are paired with ground-truth boxes in descending order of confidence score:

| Outcome | Condition | Robotics Example |
| --- | --- | --- |
| **True Positive (TP)** | Matched to a ground-truth box: $\text{IoU} \ge \text{threshold}$ **and** correct class. | Gripper moves to the right plastic bottle or metal nut. |
| **False Positive (FP)** | Unmatched prediction: background hallucination, wrong class, IoU too low, or **duplicate box** on an already-matched object. | Robot halts because a shadow on the conveyor belt was detected as plastic. |
| **False Negative (FN)** | A real ground-truth object missed completely by the detector. | An aluminum can or small washer at the frame edge slips past undetected. |
| **True Negative (TN)** | **Not used** in object detection. | There are infinitely many empty background boxes in an image, so TN is undefined. |

> **Duplicate Rule:** One ground-truth object can match **at most one** prediction (the highest-confidence valid match). Any additional overlapping predictions on that same object are penalized as **FP**.

## Precision, Recall, F1 & Confidence Threshold Trade-offs

Once detections are classified into TP, FP, and FN:

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$

- **Precision:** *"Of everything the model detected, how many were actually right?"*
- **Recall:** *"Of all real objects present, how many did the model find?"*
- **F1 Score:** Harmonic mean of Precision and Recall—drops sharply if *either* metric is weak.

**Worked Example:** Suppose a validation run records `80 TP`, `20 FP`, and `10 FN`:
- $P = \frac{80}{80 + 20} = 0.80$
- $R = \frac{80}{80 + 10} = 0.89$
- $F_1 = \frac{2 \times 0.80 \times 0.89}{0.80 + 0.89} = 0.84$

### Choosing the Operational Confidence Threshold

Raising the confidence threshold increases **Precision** (fewer false alarms) while lowering **Recall** (more missed objects):
- **Defect inspection / safety screening:** Prioritize **Recall** (missing a real hazard is costly).
- **Expensive or irreversible robot actuation:** Prioritize **Precision** (false grabs waste cycle time or damage hardware).

## Precision–Recall Curve, AP & mAP

Because Precision and Recall depend on the chosen confidence threshold, **Average Precision (AP)** summarizes performance across *all* thresholds:

1. Sort all predictions for a given class from highest to lowest confidence.
2. Compute cumulative Precision and Recall at every ranked prediction.
3. Apply monotonic interpolation: set the precision at recall $r$ to the maximum precision achieved at any recall $\ge r$.
4. Compute **AP** as the area under the interpolated PR curve (COCO uses **101 recall points**).
5. Compute **mAP** (mean Average Precision) by averaging AP across all object classes.

### mAP@0.5 vs. mAP@0.5:0.95 & Per-Class AP

| Metric | IoU Threshold | When to Use It |
| --- | --- | --- |
| **mAP@0.5 (`mAP50`)** | Single lenient threshold at `0.50` | Sufficient when merely counting or confirming presence with loose boxes. |
| **mAP@0.5:0.95 (`mAP50-95`)** | Mean across 10 thresholds (`0.50, 0.55, ..., 0.95`) | Essential when tight bounding-box localization matters (e.g., robotic gripper pick coordinates). |
| **Per-Class AP** | Computed per category (`m.box.maps`) | Uncovers weak minority classes hidden inside a high overall average! |

> **Concept Check:** Suppose Model A achieves `mAP50 = 0.92`, `mAP50-95 = 0.55`, while Model B achieves `mAP50 = 0.88`, `mAP50-95 = 0.68`. **Model B** is better for robotic grasping because its higher `mAP50-95` proves its boxes fit objects far more tightly at strict IoU thresholds (`0.75–0.95`).

## Reading a Detection Confusion Matrix

A detection confusion matrix reveals *which* classes get mixed up (and where background FPs/FNs occur):

| Predicted \ Ground Truth | Plastic (or Nut) | Can (or Washer) |
| --- | :---: | :---: |
| **Plastic (or Nut)** | **85** (correct) | **9** (confused!) |
| **Can (or Washer)** | **7** (confused!) | **70** (correct) |

- **Rows:** Predicted class.
- **Columns:** Ground-truth class.
- **Diagonal cells:** Correctly classified detections (`85`, `70`).
- **Off-diagonal cells:** Class confusion (`9` cans predicted as plastic—often when a can is dented or covered by a label, or nuts and washers look similar from certain camera angles).

**Actionable Follow-up:** Inspect the misclassified validation images directly, verify annotation accuracy, and capture more camera viewpoints covering those ambiguous appearances.
