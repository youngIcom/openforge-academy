# Metrik Deteksi Objek: IoU, TP/FP/FN, Precision, Recall, F1, Kurva PR & mAP

Model YOLO yang sudah dilatih bisa saja mencatat nilai mAP keseluruhan yang tinggi—tetapi saat dipasang pada robot pemilah sampah di atas konveyor, kaleng aluminium justru sering lolos tanpa terdeteksi. Evaluasi deteksi objek menuntut pengukuran presisi lokalisasi, performa per kelas, dan pola kesalahan sebelum model diputuskan siap di-deploy.

## Alur Evaluasi: Ukur → Diagnosis → Perbaiki

Setiap angka evaluasi harus berujung pada keputusan teknik: **apakah model sudah siap di-deploy, atau perbaikan spesifik apa yang harus didahulukan?**

```text
  1. UKUR                          2. DIAGNOSIS                     3. PERBAIKI
  +---------------------------+    +---------------------------+    +---------------------------+
  | - IoU & TP / FP / FN      | -> | - Underfitting / Overfit  | -> | - Audit data & anotasi    |
  | - Precision, Recall, F1   |    | - Class imbalance         |    | - Augmentasi terarah      |
  | - Kurva PR, AP, mAP       |    | - Analisis error (FP/FN)  |    | - Penyetelan hyperparameter|
  | - Confusion matrix        |    |                           |    | - Catat sebagai run baru  |
  | - Latency & FPS           |    |                           |    |   (1 perubahan per run!)  |
  +---------------------------+    +---------------------------+    +---------------------------+
```

## Intersection over Union (IoU)

**IoU** mengukur seberapa pas kotak prediksi menutup kotak *ground truth*:

$$\text{IoU} = \frac{\text{Luas Irisan}}{\text{Luas Gabungan}}$$

- $\text{IoU} = 0$: Kedua kotak tidak bersentuhan sama sekali.
- $\text{IoU} = 1$: Kotak prediksi persis menutup *ground truth*.
- Prediksi dianggap **cocok** secara spasial bila $\text{IoU} \ge \tau$ (umumnya $\tau = 0{,}5$).

> **Dampak di Robotika:** Meski label kelasnya benar (`plastik` atau `mur`), IoU yang rendah berarti titik pusat kotak meleset—akibatnya titik *grasp* lengan robot ikut meleset.

## TP, FP, FN — dan Mengapa True Negative (TN) Tidak Dipakai

Dalam deteksi objek, prediksi dipasangkan dengan *ground truth* berurutan mulai dari *confidence* tertinggi:

| Hasil | Kondisi | Contoh di Robot |
| --- | --- | --- |
| **True Positive (TP)** | Berpasangan dengan *ground truth*: $\text{IoU} \ge \text{threshold}$ **dan** kelas benar. | Gripper diarahkan ke botol plastik atau mur yang benar. |
| **False Positive (FP)** | Prediksi tanpa pasangan: latar belakang, kelas salah, IoU terlalu rendah, atau **deteksi duplikat** pada objek yang sama. | Robot berhenti karena bayangan di konveyor dikira plastik. |
| **False Negative (FN)** | Objek nyata (*ground truth*) yang tidak terdeteksi sama sekali. | Kaleng atau ring kecil di tepi frame lewat begitu saja. |
| **True Negative (TN)** | **Tidak dipakai** dalam deteksi objek. | Jumlah kotak latar kosong di gambar tak terhingga sehingga TN tidak bermakna. |

> **Aturan Duplikat:** Satu *ground truth* hanya boleh dipasangkan dengan **satu** prediksi (*confidence* tertinggi yang valid). Prediksi lain pada objek yang sama dihitung sebagai **FP**.

## Precision, Recall, F1 & Trade-off Confidence Threshold

Setelah seluruh deteksi dikelompokkan menjadi TP, FP, dan FN:

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2 \cdot P \cdot R}{P + R}$$

- **Precision:** *"Dari semua yang dideteksi model, berapa yang benar?"*
- **Recall:** *"Dari semua objek nyata, berapa yang berhasil ditemukan?"*
- **Skor F1:** Rata-rata harmonik Precision dan Recall—turun tajam bila salah satunya rendah.

**Contoh Hitungan:** Misalkan hasil evaluasi menghasilkan `80 TP`, `20 FP`, dan `10 FN`:
- $P = \frac{80}{80 + 20} = 0{,}80$
- $R = \frac{80}{80 + 10} = 0{,}89$
- $F_1 = \frac{2 \times 0{,}80 \times 0{,}89}{0{,}80 + 0{,}89} = 0{,}84$

### Memilih Confidence Threshold Operasional

Menaikkan *confidence threshold* meningkatkan **Precision** (alarm palsu berkurang) tetapi menurunkan **Recall** (lebih banyak objek terlewat):
- **Inspeksi cacat / keselamatan:** Utamakan **Recall** (melewatkan cacat sangat berisiko).
- **Aksi robot yang mahal / berisiko:** Utamakan **Precision** (gerakan salah membuang waktu atau merusak komponen).

## Kurva Precision–Recall, AP & mAP

Karena Precision dan Recall berubah mengikuti threshold, **Average Precision (AP)** merangkum performa di seluruh rentang *confidence*:

1. Urutkan seluruh prediksi suatu kelas dari *confidence* tertinggi ke terendah.
2. Hitung Precision dan Recall kumulatif di setiap titik.
3. Lakukan interpolasi monoton: precision di recall $r$ = nilai precision maksimum pada seluruh recall $\ge r$.
4. Hitung **AP** sebagai luas area di bawah kurva PR (standar COCO memakai **101 titik recall**).
5. Hitung **mAP** (*mean Average Precision*) sebagai rata-rata AP dari semua kelas.

### mAP@0.5 vs. mAP@0.5:0.95 & AP per Kelas

| Metrik | Threshold IoU | Kapan Dipakai |
| --- | --- | --- |
| **mAP@0.5 (`mAP50`)** | Satu threshold longgar `0,50` | Cukup bila objek sekadar "ketemu", misalnya menghitung jumlah objek. |
| **mAP@0.5:0.95 (`mAP50-95`)** | Rata-rata 10 threshold (`0,50` s.d. `0,95`) | Wajib bila lokalisasi harus sangat presisi, misalnya menentukan titik *grasp* gripper robot. |
| **AP per Kelas** | Dihitung terpisah per kelas (`m.box.maps`) | Menyingkap kelas minoritas yang lemah namun tersembunyi di balik rata-rata mAP total. |

> **Uji Konsep:** Model A mencatat `mAP50 = 0,92`, `mAP50-95 = 0,55`, sedangkan Model B mencatat `mAP50 = 0,88`, `mAP50-95 = 0,68`. **Model B** lebih cocok untuk *grasping* robot karena `mAP50-95` yang jauh lebih tinggi menandakan kotak deteksinya jauh lebih pas pada threshold IoU ketat (`0,75–0,95`).

## Membaca Confusion Matrix Deteksi Objek

Confusion matrix memperlihatkan kelas mana saja yang saling tertukar (serta kebingungan dengan *background*):

| Prediksi \ Ground Truth | Plastik (atau Mur) | Kaleng (atau Ring) |
| --- | :---: | :---: |
| **Plastik (atau Mur)** | **85** (benar) | **9** (tertukar!) |
| **Kaleng (atau Ring)** | **7** (tertukar!) | **70** (benar) |

- **Baris:** Kelas yang diprediksi model.
- **Kolom:** Kelas sebenarnya (*ground truth*).
- **Diagonal:** Deteksi dengan kelas benar (`85`, `70`).
- **Di luar diagonal:** Salah kelas (`9` kaleng terdeteksi sebagai plastik—sering terjadi saat kaleng penyok atau tertutup label, atau mur dan ring tampak mirip dari sudut kamera tertentu).

**Tindak Lanjut:** Periksa langsung gambar-gambar yang salah kelas, audit kualitas anotasinya, dan tambahkan variasi sudut pandang kedua kelas tersebut.
