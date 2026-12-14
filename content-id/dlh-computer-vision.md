# Deep Learning untuk Computer Vision: Klasifikasi, Deteksi Objek & Segmentasi

Computer Vision memungkinkan mesin memahami gambar dan video dalam tingkat ketelitian spasial yang bertahap—mulai dari memberi satu label untuk seluruh gambar, melokalisasi kotak pembatas (*bounding box*) banyak objek, hingga melabeli setiap piksel secara individual.

## Perbandingan Tiga Tugas Utama Computer Vision

| Tugas | Granularitas Output | Arsitektur Umum | Contoh Aplikasi |
| --- | --- | --- | --- |
| **Image Classification** | Satu label kelas untuk seluruh gambar | CNN, ResNet, EfficientNet, ViT | Penyortiran kualitas, triase citra medis, kategorisasi produk. |
| **Object Detection** | *Bounding box* $(x_1, y_1, x_2, y_2)$ + kelas + *confidence* per objek | Faster R-CNN, YOLO, SSD, RT-DETR | Robot pemilah/grasping, pemantauan lalu lintas, kasir otomatis. |
| **Image Segmentation** | Masker kelas (atau instans) untuk setiap piksel | U-Net, Mask R-CNN, DeepLab, SAM | Segmentasi organ/lesi medis, area jalur kendaraan, hapus latar. |

## Image Classification dengan CNN

Klasifikasi citra memprediksi satu kategori bagi sebuah gambar menggunakan tumpukan blok konvolusi (ekstraksi fitur) diikuti *pooling* dan lapisan *fully connected* (klasifikasi).

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras import datasets, layers, models

# Muat & normalisasi CIFAR-10 (60.000 gambar RGB 32x32 dalam 10 kelas)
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

# Prediksi satu sampel uji
cifar10_classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
sample_img = test_images[0]
pred_idx = int(np.argmax(model.predict(sample_img[np.newaxis, ...])[0]))
print("Prediksi:", cifar10_classes[pred_idx], "| Aktual:", cifar10_classes[test_labels[0][0]])
```

**Praktik Terbaik Klasifikasi Gambar:**
- Terapkan **Data Augmentation** (flip horizontal, crop, rotasi wajar, variasi cahaya) untuk meningkatkan generalisasi.
- Gunakan **Transfer Learning** dari backbone *pretrained* ImageNet saat jumlah gambar per kelas masih terbatas.
- Pertimbangkan **Ensemble Models** jika akurasi maksimum lebih diprioritaskan daripada kecepatan inferensi.

## Keluarga Algoritma Object Detection: Two-Stage vs. Single-Shot

Deteksi objek menjawab dua hal sekaligus: *apa* objek yang muncul dan *di mana* lokasi persisnya.

1. **R-CNN (Regions with CNN):** Mencari kandidat wilayah (*region proposal*) secara eksternal lalu menjalankan CNN pada tiap wilayah (lambat).
2. **Fast R-CNN:** Menjalankan CNN sekali pada seluruh gambar dan mengekstrak fitur wilayah menggunakan **RoI Pooling**.
3. **Faster R-CNN:** Mengganti pencarian kandidat manual dengan jaringan **Region Proposal Network (RPN)**—detektor *two-stage* berakurasi tinggi.
4. **YOLO (You Only Look Once):** Pendekatan *single-shot* yang memprediksi kotak dan kelas dalam satu kali lintasan maju—sangat cepat dan ideal untuk robotika real-time.
5. **SSD (Single Shot MultiBox Detector):** Detektor *single-shot* yang memanfaatkan peta fitur multi-skala untuk menangani objek berbagai ukuran.

```python
import torch
import torchvision.transforms as T
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights

# Model two-stage Faster R-CNN pretrained dengan backbone ResNet-50 FPN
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

**Tips & Trik Deteksi Objek:**
- **Kecepatan vs. Akurasi:** Pilih detektor *single-shot* (YOLO, RT-DETR, SSD) untuk kebutuhan real-time (≥ 30 FPS); pilih *two-stage* jika akurasi offline menjadi prioritas utama.
- **Data Latih Variatif:** Pastikan dataset mencakup variasi pencahayaan, ukuran, sudut pandang kamera, dan oklusi nyata.
- **Fine-Tuning:** Mulai dari bobot *pretrained* COCO alih-alih melatih dari awal.

## Image Segmentation: Semantic vs. Instance

Segmentasi citra melabeli **setiap piksel** dalam gambar:

- **Semantic Segmentation:** Semua piksel dari kelas yang sama diberi label identik (misalnya semua kucing mendapat label `kucing` tanpa membedakan kucing #1 dan #2).
- **Instance Segmentation:** Memisahkan setiap objek individual meski kelasnya sama (`kucing_1`, `kucing_2`).

### Pola Arsitektur U-Net

**U-Net** memadukan **encoder** (downsampling untuk menangkap konteks) dengan **decoder** simetris (upsampling) yang dihubungkan lewat **skip connections** agar detail batas tepi tetap tajam.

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
    encoder.trainable = False  # bekukan backbone pretrained di tahap awal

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

## Troubleshooting Jika Prediksi Segmentasi Buruk

Jika model segmentasi menghasilkan masker kosong atau `loss: nan`, periksa lima hal secara sistematis:

1. **Rentang Label Masker:** Pastikan indeks kelas masker berada di `[0, num_classes - 1]` (contoh: dataset Oxford-IIIT Pet bernilai `1, 2, 3`, sehingga wajib dikurangi `1` sebelum memakai `SparseCategoricalCrossentropy` agar loss tidak menjadi `NaN`!).
2. **Resolusi Prapemrosesan:** Memperkecil resolusi gambar terlalu ekstrem menghilangkan detail tepi objek kecil.
3. **Pemilihan Fungsi Loss:** Cross-entropy per piksel sering kewalahan menghadapi ketimpangan foreground/background; gunakan **Dice Loss**, **Tversky Loss**, atau kombinasi **Cross-Entropy + Dice**.
4. **Augmentasi Serempak:** Terapkan transformasi geometris (flip, rotasi, crop) yang persis sama pada gambar input *maupun* maskernya.
5. **Tahapan Pelatihan:** Bekukan encoder *pretrained* pada beberapa epoch awal, lalu buka (*unfreeze*) dengan *learning rate* kecil untuk *fine-tuning*.
