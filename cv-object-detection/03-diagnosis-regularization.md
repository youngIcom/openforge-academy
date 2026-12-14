# Diagnosing Model Failures: Underfitting, Overfitting, Dropout & Class Imbalance

Measuring mAP and FPS only tells you *how well* a detector performs—not *why* it fails. This chapter walks through diagnosing underfitting, overfitting, and class imbalance from training curves, understanding how early stopping and dropout actually work (and why YOLO skips dropout in conv layers), and executing disciplined error analysis.

## Underfitting vs. Good Fit vs. Overfitting

Think of a student preparing for an exam:

- **Underfitting (Didn't study enough):** Fails both practice problems and the real exam. The model is too simple or undertrained to capture the underlying pattern—**both training error and validation error stay high**.
- **Good Fit (Understands concepts):** Captures the true underlying pattern without fitting random noise—**both training and validation errors are low and close together**.
- **Overfitting (Memorized the answer key):** Aces practice problems (even memorizing noise) but stumbles on unseen exam questions—**training loss keeps falling while validation loss rises** and `mAP_train >> mAP_val`.

```text
  Loss
   ^
   | \  Underfitting      Good Fit         Overfitting
   |  \                                        / Val loss (rises!)
   |   \                 . . . . . . . . . . /
   |    \ _          _ /     :
   |        ' - __ - '       :  <-- Early Stopping checkpoint (best.pt)
   |                ' - _    :
   |                      ' -:_ _ _ _ _ _ _ _ _  Train loss (keeps dropping)
   +-------------------------+-----------------------------> Epoch
```

## Fixing Overfitting & How Early Stopping Works

When validation loss diverges upward while training loss drops, apply targeted remedies:

1. **Early Stopping (`patience`):** Stop training automatically if validation metrics stop improving.
2. **Stronger, Realistic Augmentation:** Flips, mild rotation, brightness/contrast jitter matching real camera variations.
3. **More Real Operating Data:** Capture images directly from the robot's working lighting, angles, and backgrounds.
4. **Reduce Model Capacity / Regularize:** Switch to a smaller variant (e.g., YOLOv8n or YOLOv8s), tune `weight_decay`, or freeze backbone layers during fine-tuning.

### Tracing Early Stopping Step by Step (`patience = 3`)

| Epoch | Validation Score | Counter (`patience = 3`) | Action |
| :---: | :---: | :---: | --- |
| E1 | `0.40` | `0` | Improved → save `best.pt` |
| E2 | `0.48` | `0` | Improved → save `best.pt` |
| E3 | `0.53` | `0` | Improved → save `best.pt` |
| **E4** | **`0.55`** | **`0`** | **Best score → save `best.pt`** |
| E5 | `0.54` | `1` | No improvement (+1) |
| E6 | `0.55` | `2` | Did not strictly beat `0.55` (+1) |
| E7 | `0.53` | `3` | Counter hits `patience` → **Stop! Deploy `best.pt` from E4.** |

In Ultralytics YOLO, enable this directly with `model.train(..., patience=20)`.

## Inverted Dropout — And Why YOLO Doesn't Use It in Conv Layers

**Dropout** is a classic regularizer for dense/fully-connected networks:
- During **training**, each hidden neuron is randomly zeroed with probability $p$ (a fresh random mask every mini-batch).
- Remaining active neurons are scaled by $\frac{1}{1 - p}$ (**inverted dropout**) so the expected signal magnitude stays unchanged. For example, with $p = 0.5$, activations `[0.8, 0.2, 0.5, 0.9]` masked by `[1, 0, 0, 1]` are multiplied by `2` to become `[1.6, 0.0, 0.0, 1.8]`.
- During **inference**, all neurons remain active with no rescaling needed.

### Why Standard YOLO Detection Heads Skip Dropout

1. **YOLO Is Almost Entirely Convolutional:** Conv layers already regularize heavily via spatial weight sharing (far fewer parameters per feature than dense layers).
2. **Spatial Correlation Defeats Pixel-Wise Dropout:** Neighboring pixels in a feature map are strongly correlated, so dropping one activation is trivially reconstructed from its adjacent neighbors.
3. **Variance Shift Clashes with Batch Normalization:** Standard Dropout introduces variance shifts between training and inference that degrade BatchNorm running statistics.
4. **Ultralytics Scope:** The `dropout` argument in Ultralytics applies to **classification** heads—for **object detection**, YOLO relies on **data augmentation (mosaic, HSV, geometric), weight decay, and early stopping** instead.

## Detecting & Fixing Class Imbalance

Suppose a waste-sorting dataset contains **950 plastic bottles** and only **180 aluminum cans**:

- **Symptoms:** Skewed instance counts (visible immediately in Ultralytics `labels.jpg`); **overall mAP looks deceptively high** because the majority class dominates, while **minority-class AP is low** and the minority class is frequently confused in the confusion matrix.
- **Remedies (ordered by effectiveness):**
  1. **Collect more minority-class images** (most effective).
  2. **Oversample** training images containing the minority class.
  3. **Copy-paste augmentation** to insert minority instances into diverse scenes.
  4. **Stratified train/val/test splits** preserving class proportions across splits.
  5. **Loss weighting / Focal Loss** to up-weight hard minority examples.

> **Diagnostic Rule:** If overall mAP is `0.85` yet your robot repeatedly fails to pick up washers or cans, check **per-class AP** and the **confusion matrix** first—never trust the overall average alone!

## Systematic 4-Step Error Analysis

Turn raw numbers into concrete engineering fixes using four disciplined steps:

1. **Collect:** Sample roughly **20 False Positives** and **20 False Negatives** from the validation set together with their images.
2. **Categorize:** Tag each failure by root cause—*small objects*, *occlusion*, *dim/harsh lighting*, *motion blur*, *class confusion*, or *wrong/missing ground-truth label*.
3. **Prioritize:** Rank failure categories by **frequency × operational impact** on the robot's mission.
4. **Fix — One Change Per Run:** Modify **only one variable** per training run, re-evaluate, and compare against the baseline. If you change dataset labels, augmentation, and input resolution simultaneously, you cannot tell which change helped and which hurt.
