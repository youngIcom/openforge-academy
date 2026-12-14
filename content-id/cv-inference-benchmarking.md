# Kecepatan Inferensi, Benchmark Latency & Evaluasi Ultralytics YOLO

Detektor yang akurat tetapi lambat tetap akan gagal bekerja pada konveyor berjalan atau robot otonom. Menilai kesiapan *deployment* menuntut pengukuran kecepatan *end-to-end* yang adil serta evaluasi terstandar menggunakan Ultralytics YOLO.

## Latency, FPS & Waktu End-to-End

Tiga angka kecepatan utama saat menguji model visi pada workstation maupun perangkat *edge* (seperti NVIDIA Jetson):

| Metrik | Definisi | Rumus / Komponen |
| --- | --- | --- |
| **Latency** | Waktu untuk memproses satu gambar (*frame*). | $\text{ms / frame}$ |
| **FPS (Frame per Detik)** | Jumlah *frame* per detik yang diturunkan dari latency. | $\text{FPS} = \frac{1000}{\text{latency (ms)}}$ |
| **End-to-End Latency** | Total waktu tunggu yang benar-benar dirasakan sistem robot. | $\text{Preprocess} + \text{Inference} + \text{Postprocess (NMS)}$ |

Sebagai contoh, latency *end-to-end* sebesar **25 ms/frame** menghasilkan:

$$\text{FPS} = \frac{1000}{25} = 40\text{ FPS}$$

> **Jangan Hanya Melaporkan Waktu Forward Pass:** Mengabaikan tahap *resize*/normalisasi (`preprocess`) dan Non-Maximum Suppression (`NMS`) menghasilkan angka FPS semu yang gagal saat dijalankan di kamera robot sungguhan.

## Aturan Benchmark Inferensi yang Adil

Agar perbandingan kecepatan antar model, resolusi, dan perangkat keras dapat dipertanggungjawabkan, ikuti empat aturan wajib:

1. **Warm-up 10–20 Iterasi:** Iterasi pertama GPU memuat kernel CUDA dan autotuner sehingga jauh lebih lambat—jangan masukkan ke hitungan.
2. **Gunakan `batch = 1`:** Kamera robot memproses gambar satu per satu secara real-time, bukan sekaligus 32 gambar.
3. **Rata-ratakan ≥ 100 Run & Laporkan `p95`:** Nilai rata-rata bisa menyembunyikan lonjakan latency sesaat. Melaporkan persentil ke-95 (**`p95`**) memastikan target real-time tetap terpenuhi secara konsisten.
4. **Catat Konteks Lengkap:** Selalu cantumkan **perangkat keras** (mis. Jetson Orin Nano vs. RTX 4060), **resolusi input** (`imgsz=640` vs. `320`), dan **presisi numerik** (`FP32`, `FP16`, atau `INT8`).

```python
import time
import numpy as np
import torch
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)

# 1. Warm-up (15 iterasi)
for _ in range(15):
    model.predict(dummy_frame, imgsz=640, verbose=False)

# 2. Ukur 100 iterasi single-frame end-to-end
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
print(f"Rata-rata: {mean_ms:.2f} ms ({1000.0 / mean_ms:.1f} FPS) | p95: {p95_ms:.2f} ms")
```

## Kode Evaluasi dengan Ultralytics YOLO

Ultralytics menyediakan metode `.val()` untuk menghitung `mAP50`, `mAP50-95`, AP per kelas, waktu tiap tahap, serta menyimpan grafik evaluasi secara otomatis:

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
print("mAP50-95 per kelas:", m.box.maps)
print("Kecepatan (ms/gambar):", m.speed)  # {'preprocess': ..., 'inference': ..., 'postprocess': ...}
```

### Mengapa `conf=0.001` Saat `.val()`?

- **Saat Evaluasi (`conf=0.001`):** Nilai *confidence* rendah dipakai agar kurva **Precision–Recall** terbentuk lengkap dari ujung ke ujung guna menghitung AP dan mAP secara akurat.
- **Saat Deployment di Robot (`conf ≈ puncak F1`):** Ambang *confidence* operasional dipilih *terpisah*—biasanya di sekitar puncak kurva **F1–Confidence** dari validation set (misalnya `0,40–0,50`).
- Parameter `plots=True` otomatis menyimpan kurva PR, kurva F1, dan confusion matrix di `runs/detect/val/` serta mencatat `metrics/mAP50(B)` dan `metrics/mAP50-95(B)` di `results.csv`.

## Alur Praktikum & Daftar Periksa Laporan Evaluasi

Siklus praktikum evaluasi deteksi objek terstruktur dalam lima tahap:

1. **Validasi pada Test Set (~25 menit):** Evaluasi `best.pt` untuk mendapatkan `mAP50`, `mAP50-95`, dan AP per kelas dibandingkan target proyek.
2. **Tafsir Kurva PR & Confusion Matrix (~25 menit):** Identifikasi kelas terlemah dan pasangan kelas yang paling sering tertukar.
3. **Benchmark Kecepatan (~30 menit):** Ukur latency rata-rata, `p95`, dan FPS *end-to-end* di workstation maupun perangkat *edge* (`batch=1`).
4. **Analisis Error Manual (~40 menit):** Kumpulkan ±20 FP dan ±20 FN dari validation set, kelompokkan penyebabnya, lalu urutkan prioritasnya.
5. **Eksperimen Diagnosis Terkendali (~50 menit):** Terapkan **satu** perbaikan terarah, latih ulang sebagai run baru, dan bandingkan hasilnya di *experiment tracker* (seperti MLflow atau Weights & Biases).

### Luaran Laporan Evaluasi

- Tabel perbandingan metrik terhadap target (`mAP50`, `mAP50-95`, `FPS`, `latency rata-rata & p95`).
- Grafik kurva PR dan confusion matrix beserta tafsirannya.
- Rekap analisis error FP/FN dan perbandingan run sebelum vs. sesudah perbaikan.
- **Tiga rekomendasi perbaikan terprioritas** untuk iterasi berikutnya.
