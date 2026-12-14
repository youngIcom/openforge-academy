# Deep Learning for Computer Vision: Classification, Object Detection & Segmentation

Computer Vision enables machines to interpret images and video at increasing levels of spatial granularity—from assigning a single label to an entire image, to localizing bounding boxes around multiple objects, down to labeling every individual pixel.

## Comparing the Three Core Vision Tasks

| Task | Output Granularity | Typical Architectures | Example Applications |
| --- | --- | --- | --- |
| **Image Classification** | One class label per image | CNN, ResNet, EfficientNet, ViT | Quality sorting, medical triage, product categorization. |
| **Object Detection** | Bounding box $(x_1, y_1, x_2, y_2)$ + class + confidence per object | Faster R-CNN, YOLO, SSD, RT-DETR | Robotics grasping, traffic monitoring, retail checkout. |
| **Image Segmentation** | Class (or instance) mask for every pixel | U-Net, Mask R-CNN, DeepLab, SAM | Medical lesion delineation, lane drivable area, background removal. |

## Image Classification with CNNs

Image classification predicts a single category for an input image using stacked convolutional blocks (feature extraction) followed by pooling and dense layers (classification).

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras import datasets, layers, models

# Load and normalize CIFAR-10 (60,000 32x32 RGB images across 10 classes)
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()
train_images, test_images = train_images / 255.0, test_images / 255.0

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10),
])

model.compile(
    optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
history = model.fit(train_images, train_labels, epochs=10, validation_data=(test_images, test_labels))

# Single-image inference
cifar10_classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
sample_img = test_images[0]
pred_idx = int(np.argmax(model.predict(sample_img[np.newaxis, ...])[0]))
print("Predicted:", cifar10_classes[pred_idx], "| Actual:", cifar10_classes[test_labels[0][0]])
```

**Classification Best Practices:**
- Apply **Data Augmentation** (random horizontal flip, crop, mild rotation, color jitter) to improve generalization.
- Leverage **Transfer Learning** from ImageNet-pretrained backbones when you have fewer than a few thousand images per class.
- Consider **Model Ensembling** when maximum benchmark accuracy outweighs latency constraints.

## Object Detection Families: Two-Stage vs. Single-Shot

Object detection must answer two questions simultaneously: *what* objects are present and *where* each object sits.

1. **R-CNN (Regions with CNN):** Generates external region proposals, then runs a CNN independently on each proposal (accurate for its era, very slow).
2. **Fast R-CNN:** Runs the CNN once over the full image and extracts per-region features via **RoI Pooling**.
3. **Faster R-CNN:** Replaces slow heuristic proposals with a learnable **Region Proposal Network (RPN)**—a high-accuracy two-stage detector.
4. **YOLO (You Only Look Once):** Single-shot architecture predicting bounding boxes and class probabilities in one forward pass—ideal for real-time robotics and edge video.
5. **SSD (Single Shot MultiBox Detector):** Single-shot detector leveraging multi-scale feature maps to handle varied object sizes.

```python
import torch
import torchvision.transforms as T
from torchvision.datasets import VOCDetection
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.utils import draw_bounding_boxes

# Pretrained two-stage Faster R-CNN with ResNet-50 FPN backbone
weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
model = fasterrcnn_resnet50_fpn(weights=weights)
model.eval()

transform = T.Compose([T.Resize(800), T.ToTensor()])

def detect_objects(pil_image, score_thresh: float = 0.7):
    image_t = transform(pil_image).unsqueeze(0)
    with torch.no_grad():
        pred = model(image_t)[0]
    keep = pred["scores"] >= score_thresh
    boxes = pred["boxes"][keep]
    labels = pred["labels"][keep]
    return boxes, labels, image_t
```

**Detection Engineering Tips:**
- **Speed vs. Accuracy:** Choose single-shot models (YOLO, RT-DETR, SSD) for real-time edge streams (≥ 30 FPS); consider two-stage detectors when offline precision is paramount.
- **Diverse Training Data:** Capture real variations in lighting, scale, camera angle, occlusion, and background clutter.
- **Fine-Tuning:** Start from COCO-pretrained weights rather than training from scratch.

## Image Segmentation: Semantic vs. Instance

Image segmentation classifies **every pixel** in an image:

- **Semantic Segmentation:** Pixels belonging to the same category receive the same label (e.g., all cars are labeled `car`, without separating Car #1 from Car #2).
- **Instance Segmentation:** Separates individual object instances of the same class (e.g., `car_1`, `car_2`).

### U-Net Architecture Pattern

**U-Net** pairs a downsampling **encoder** (context extraction) with a symmetric upsampling **decoder** connected by **skip connections** that preserve fine spatial edges.

```python
import tensorflow as tf
from tensorflow.keras import layers

def build_mobile_unet(input_shape=(128, 128, 3), num_classes=3):
    base = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False)
    skip_names = [
        "block_1_expand_relu",   # 64x64
        "block_3_expand_relu",   # 32x32
        "block_6_expand_relu",   # 16x16
        "block_13_expand_relu",  # 8x8
        "block_16_project",      # 4x4
    ]
    encoder = tf.keras.Model(inputs=base.input, outputs=[base.get_layer(n).output for n in skip_names])
    encoder.trainable = False  # freeze pretrained backbone initially

    inputs = layers.Input(shape=input_shape)
    skips = encoder(inputs)
    x = skips[-1]
    for filters, skip in zip([512, 256, 128, 64], reversed(skips[:-1])):
        x = layers.Conv2DTranspose(filters, 3, strides=2, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Concatenate()([x, skip])

    outputs = layers.Conv2DTranspose(num_classes, 3, strides=2, padding="same")(x)
    return tf.keras.Model(inputs, outputs)
```

## Troubleshooting Poor Segmentation Predictions

When a segmentation model outputs blank or degraded masks (or `loss: nan`), diagnose systematically across five axes:

1. **Label Encoding & Range:** Ensure pixel masks are integer class indices in `[0, num_classes - 1]` (for example, Oxford-IIIT Pet masks start at `1, 2, 3`, so you must subtract `1` before `SparseCategoricalCrossentropy`—otherwise loss becomes `NaN`!).
2. **Preprocessing Resolution:** Resizing images too aggressively erases thin structures and small object boundaries.
3. **Loss Function Choice:** Standard pixel-wise cross-entropy struggles with severe foreground/background imbalance; switch to **Dice Loss**, **Tversky Loss**, or a **Cross-Entropy + Dice** hybrid.
4. **Data & Augmentation:** Apply identical geometric transforms (flips, crops, rotations) to both the input image *and* its segmentation mask.
5. **Backbone & Schedule:** Freeze the pretrained encoder for initial epochs, then unfreeze with a lower learning rate for fine-tuning.
