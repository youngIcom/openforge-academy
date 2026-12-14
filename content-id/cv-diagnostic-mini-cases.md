# Studi Kasus Diagnosis (Mini Case): Membedah 5 Kegagalan Nyata Robot Visi

Teori evaluasi benar-benar teruji saat Anda membaca gejala nyata, menimbang beberapa hipotesis, lalu memverifikasi dampak dari satu perbaikan terarah. Berikut lima studi kasus nyata pada **robot pemilah sampah plastik vs. kaleng** (target: `mAP50-95 ≥ 0,60`, `Recall ≥ 0,75`, `Precision ≥ 0,80`, `FPS Jetson ≥ 30`). Baca buktinya terlebih dahulu sebelum melihat diagnosisnya!

## Kasus 1 — Wildan: Augmentasi Warna yang Menghapus Petunjuk Utama

### Skenario & Bukti

Wildan ingin modelnya tahan terhadap perubahan cahaya, sehingga ia menaikkan augmentasi warna (`hsv_h`) setinggi-tingginya. Akibatnya pada gambar latih, botol plastik biru berubah menjadi oranye dan kaleng oranye berubah menjadi biru!

- **Kurva Loss:** Tidak ada celah besar antara *train loss* dan *val loss*.
- **Confusion Matrix:** `52` plastik benar, `47` kaleng benar, **41 kaleng terdeteksi sebagai plastik**, dan **38 plastik terdeteksi sebagai kaleng**.
- **`mAP50-95` Validasi:** Anjlok dari `0,64` → **`0,49`**.

### Diagnosis & Tindakan Tepat

- **Akar Masalah:** **Augmentasi warna berlebihan** (`hsv_h` terlalu ekstrem). Warna merupakan ciri penting untuk membedakan botol biru dan kaleng oranye; mengacak rona (*hue*) secara ekstrem menghapus petunjuk tersebut.
- **Mengapa Bukan Overfitting / Underfitting / Class Imbalance?** Tidak ada celah train–val (bukan overfitting), menambah epoch hanya menaikkan mAP ke `0,50` karena model belajar dari data yang warnanya rusak, dan jumlah kedua kelas seimbang.
- **Tindakan:** Kecilkan `hsv_h` kembali ke nilai wajar (misalnya `0,015`).

| Metrik | Sebelum | Sesudah Perbaikan | Target |
| --- | :---: | :---: | :---: |
| `mAP50-95` Validasi | `0,49` | **`0,68`** | `≥ 0,60` |
| Plastik tertukar Kaleng | `41` | **`8`** | Makin kecil makin baik |

## Kasus 2 — Cris: mAP Test Set Tinggi, Gagal Saat Lampu Sore Redup

### Skenario & Bukti

Model Cris lulus target pada test set (`mAP50-95 = 0,72`, `Recall = 0,84`). Seluruh 900 foto latih dan uji diambil di siang hari terang. Namun saat robot bekerja sore hari dengan lampu redup, lebih dari separuh sampah lolos begitu saja.

- **Test Set (Foto Siang):** `mAP50-95 = 0,72`, `Recall = 0,84`.
- **Di Robot (Lampu Redup):** `Recall = 0,41`, `Precision = 0,88`.
- **Audit Dataset:** **`0` dari `900`** foto latih diambil dalam kondisi redup.

### Diagnosis & Tindakan Tepat

- **Akar Masalah:** **Data tidak mewakili kondisi kerja nyata** (*domain shift*). Model belum pernah melihat kondisi pencahayaan redup.
- **Mengapa Tidak Cukup Menurunkan Confidence ke `0,15`?** Recall hanya naik sedikit ke `0,56`, sementara precision jatuh ke `0,52` karena bayangan ikut terdeteksi—ini sekadar menambal gejala, bukan menyelesaikan penyebabnya.
- **Tindakan:** Tambahkan foto dalam kondisi lampu redup serta augmentasi kecerahan realistis (`hsv_v`).

| Metrik | Sebelum | Sesudah Perbaikan | Target |
| --- | :---: | :---: | :---: |
| Recall di Robot (Redup) | `0,41` | **`0,79`** | `≥ 0,75` |
| `mAP50-95` Test Set (Siang) | `0,72` | **`0,73`** | `≥ 0,60` |

## Kasus 3 — Dika: Precision Rendah Akibat Anotasi Bolong

### Skenario & Bukti

Dika melabeli 1.000 foto dalam satu malam. Hasilnya Recall bagus (`0,82`), tetapi Precision sangat rendah (`0,58`) dan `mAP50-95` hanya `0,55`. Saat memeriksa contoh gambar validasi berisi tiga botol, model benar mendeteksi ketiga botol tersebut—namun kotak hijau *ground truth* hanya ada **dua**!

- **Audit 40 FP:** **`23` ternyata objek nyata yang lupa dilabeli**; hanya `17` yang benar-benar salah deteksi.

### Diagnosis & Tindakan Tepat

- **Akar Masalah:** **Anotasi tidak lengkap**. Metrik evaluasi hanya sebaik *ground truth*-nya; deteksi yang benar pada objek tanpa label dihitung sebagai FP sekaligus membingungkan model saat pelatihan.
- **Mengapa Bukan Naikkan Threshold atau Ganti ke YOLOv8s?** Menaikkan threshold menjatuhkan recall (`0,82 → 0,61`), sedangkan mengganti ke YOLOv8s hampir tidak mengubah precision (`0,58 → 0,60`) dan malah menurunkan FPS Jetson (`40 → 22`, di bawah target `30 FPS`).
- **Tindakan:** Audit dan perbaiki seluruh label yang terlewat, lalu latih ulang.

| Metrik | Sebelum | Sesudah Perbaikan | Target |
| --- | :---: | :---: | :---: |
| Precision | `0,58` | **`0,86`** | `≥ 0,80` |
| Recall | `0,82` | **`0,84`** | `≥ 0,75` |

## Kasus 4 — Jemima: Model Bagus Terhambat Threshold Terlalu Ketat

### Skenario & Bukti

Model Jemima sangat baik saat dievaluasi (`mAP50-95 = 0,70`). Karena takut robot salah ambil, ia memasang *confidence threshold* **`0,85`** pada robot. Akibatnya banyak sampah valid dibiarkan lewat begitu saja.

- **Di Robot (`conf = 0,85`):** `Precision = 0,97`, **`Recall = 0,48`** (target `≥ 0,75`).
- **Kurva F1–Confidence Validasi:** Mencapai puncaknya di sekitar **`conf = 0,45`**, jauh di bawah `0,85`.

### Diagnosis & Tindakan Tepat

- **Akar Masalah:** **Confidence threshold terlalu tinggi**. Bobot model sudah bekerja baik dan **tidak perlu dilatih ulang sama sekali!**
- **Tindakan:** Turunkan threshold operasional ke puncak kurva F1 (`~0,45`).

| Metrik | Sebelum (`conf=0,85`) | Sesudah Perbaikan (`conf=0,45`) | Target |
| --- | :---: | :---: | :---: |
| Recall di Robot | `0,48` | **`0,86`** | `≥ 0,75` |
| Precision di Robot | `0,97` | **`0,90`** | `≥ 0,80` |

## Kasus 5 — Nadia: FPS Tinggi, tetapi Buta Terhadap Objek Kecil

### Skenario & Bukti

Kamera robot Nadia dipasang tinggi sehingga sampah tampak kecil. Demi mengejar FPS tinggi, ia melatih dengan `imgsz=320`. Saat diperkecil ke `320 × 320`, ukuran kaleng tinggal sekitar **12 piksel**.

- **Kurva Loss:** Sehat dan celah train–val kecil (sudah konvergen, bukan overfitting).
- **AP per Ukuran Objek:** Besar = `0,78`, Sedang = `0,55`, **Kecil = `0,21`** (target `≥ 0,50`).
- **Kecepatan di Jetson:** **`90 FPS`** (jauh di atas target `30 FPS`).

### Diagnosis & Tindakan Tepat

- **Akar Masalah:** **Resolusi input terlalu kecil (`imgsz=320`)**, menghilangkan detail piksel objek kecil sebelum masuk ke jaringan.
- **Mengapa Bukan Ganti Model Lebih Besar (YOLOv8s) di `320` atau Tambah Epoch?** YOLOv8s di resolusi `320` hanya menaikkan AP objek kecil ke `0,27` karena piksel yang sudah hilang tidak bisa dikembalikan; menambah epoch hanya memberi `0,23`.
- **Tindakan:** Naikkan `imgsz` ke **`640`**. FPS turun ke `40`, tetapi masih nyaman di atas target `30 FPS` sementara AP objek kecil melonjak melewati target.

| Metrik | Sebelum (`imgsz=320`) | Sesudah Perbaikan (`imgsz=640`) | Target |
| --- | :---: | :---: | :---: |
| AP Objek Kecil | `0,21` | **`0,58`** | `≥ 0,50` |
| FPS di Jetson | `90` | **`40`** | `≥ 30` |

## Ringkasan Cepat: Bukti → Diagnosis → Satu Tindakan

| Kasus | Sinyal Bukti Utama | Diagnosis | Satu Perbaikan Terbaik |
| --- | --- | --- | --- |
| **1 (Wildan)** | Celah loss kecil; plastik & kaleng saling tertukar di confusion matrix | Augmentasi warna berlebihan | Kecilkan `hsv_h` ke nilai wajar |
| **2 (Cris)** | Recall siang tinggi (`0,84`), redup anjlok (`0,41`), 0 foto redup | Data tidak mewakili kondisi kerja | Tambah foto redup & augmentasi `hsv_v` |
| **3 (Dika)** | Precision rendah (`0,58`), 23 dari 40 FP adalah objek nyata tak berlabel | Anotasi tidak lengkap | Audit & perbaiki label, lalu latih ulang |
| **4 (Jemima)** | `mAP` (`0,70`) & precision (`0,97`) tinggi, recall rendah (`0,48`); puncak F1 di `0,45` | Threshold terlalu tinggi | Turunkan `conf` ke `~0,45` (tanpa latih ulang!) |
| **5 (Nadia)** | AP objek kecil `0,21` vs. besar `0,78`; cadangan FPS longgar (`90` vs. `30`) | Resolusi input terlalu kecil | Naikkan `imgsz` dari `320` ke `640` |

> **Pelajaran Inti:** Selalu baca buktinya terlebih dahulu—kurva loss, AP per kelas/ukuran, confusion matrix, gambar prediksi, dan kondisi kerja robot—sebelum memilih **satu** perbaikan yang tepat sasaran. Uji insting diagnosis Anda di tab **Kuis**!
