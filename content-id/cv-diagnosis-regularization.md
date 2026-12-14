# Diagnosis Kegagalan Model: Underfitting, Overfitting, Dropout & Class Imbalance

Mengukur mAP dan FPS hanya memberi tahu *seberapa bagus* performa detektor—bukan *mengapa* ia gagal. Bab ini membahas cara mendiagnosis underfitting, overfitting, dan class imbalance dari kurva pelatihan, mekanisme early stopping dan dropout (serta alasan YOLO tidak memakai dropout di layer konvolusi), hingga analisis error yang disiplin.

## Underfitting vs. Model yang Pas vs. Overfitting

Bayangkan analogi mahasiswa menghadapi ujian:

- **Underfitting (Kurang belajar):** Gagal saat latihan, gagal juga saat ujian. Model terlalu sederhana atau belum cukup dilatih untuk menangkap pola data—**error latih dan error validasi sama-sama tinggi**.
- **Model yang Pas (Memahami pola):** Mengikuti pola data tanpa menghafal *noise*, sehingga data baru tetap tertebak baik—**error latih dan validasi sama-sama rendah dan berdekatan**.
- **Overfitting (Menghafal kunci jawaban):** Sempurna pada data latih (termasuk *noise*-nya), namun meleset jauh saat soal ujian berbeda—**train loss terus turun sementara val loss justru naik** dan `mAP train >> mAP val`.

```text
  Loss
   ^
   | \  Underfitting      Model Pas        Overfitting
   |  \                                        / Val loss (naik!)
   |   \                 . . . . . . . . . . /
   |    \ _          _ /     :
   |        ' - __ - '       :  <-- Titik Early Stopping (best.pt)
   |                ' - _    :
   |                      ' -:_ _ _ _ _ _ _ _ _  Train loss (terus turun)
   +-------------------------+-----------------------------> Epoch
```

## Menangani Overfitting & Alur Early Stopping

Saat *val loss* mulai menanjak sementara *train loss* terus turun, terapkan penanganan terarah:

1. **Early Stopping (`patience`):** Hentikan pelatihan otomatis bila skor validasi tak kunjung membaik.
2. **Augmentasi Lebih Kuat & Realistis:** Flip, rotasi wajar, dan variasi cahaya yang mencerminkan kondisi kamera nyata.
3. **Tambah Data dari Kondisi Operasi Nyata:** Ambil foto langsung dari lingkungan kerja robot (pencahayaan, sudut, latar belakang).
4. **Perkecil Kapasitas / Regularisasi:** Pakai varian lebih kecil (YOLO `n` atau `s`), setel *weight decay*, atau bekukan (*freeze*) backbone saat *fine-tuning*.

### Simulasi Alur Early Stopping (`patience = 3`)

| Epoch | Skor Validasi | Penghitung (`patience = 3`) | Tindakan |
| :---: | :---: | :---: | --- |
| E1 | `0,40` | `0` | Membaik → simpan `best.pt` |
| E2 | `0,48` | `0` | Membaik → simpan `best.pt` |
| E3 | `0,53` | `0` | Membaik → simpan `best.pt` |
| **E4** | **`0,55`** | **`0`** | **Skor terbaik → simpan `best.pt`** |
| E5 | `0,54` | `1` | Tidak membaik (+1) |
| E6 | `0,55` | `2` | Tidak melampaui `0,55` (+1) |
| E7 | `0,53` | `3` | Mencapai batas `patience` → **Berhenti! Pakai `best.pt` dari E4.** |

Di Ultralytics YOLO, fitur ini diaktifkan lewat `model.train(..., patience=20)`.

## Inverted Dropout — dan Mengapa YOLO Tidak Memakai Dropout

**Dropout** adalah teknik regularisasi populer pada lapisan *fully connected*:
- Saat **training**, sejumlah neuron dimatikan secara acak dengan peluang $p$ (berbeda di setiap *batch*).
- Neuron yang tersisa dikalikan $\frac{1}{1 - p}$ (**inverted dropout**) agar magnitudo sinyal tetap seimbang. Contoh dengan $p = 0{,}5$: keluaran `[0.8, 0.2, 0.5, 0.9]` dengan topeng `[1, 0, 0, 1]` dikali `2` menjadi `[1.6, 0.0, 0.0, 1.8]`.
- Saat **inferensi**, seluruh neuron aktif tanpa penskalaan tambahan.

### Mengapa Detektor YOLO Tidak Memakai Dropout di Layer Konvolusi?

1. **YOLO Hampir Seluruhnya Konvolusi:** Lapisan konvolusi sudah memiliki regularisasi kuat berkat berbagi bobot (*weight sharing*).
2. **Piksel Tetangga Saling Menambal:** Fitur spasial yang bersebelahan sangat berkorelasi, sehingga aktivasi satu piksel yang dimatikan mudah ditebak dari tetangganya.
3. **Mengganggu Batch Normalization:** Perubahan varians sinyal antara fase *training* dan *inference* akibat Dropout mengganggu statistik *Batch Normalization*.
4. **Lingkup di Ultralytics:** Argumen `dropout` di Ultralytics ditujukan untuk tugas **klasifikasi**—untuk **deteksi objek**, YOLO mengandalkan **augmentasi data, weight decay, dan early stopping**.

## Mendeteksi & Menangani Class Imbalance

Misalkan dataset robot pemilah sampah memiliki **950 botol plastik** tetapi hanya **180 kaleng**:

- **Gejala:** Jumlah instans timpang (terlihat jelas di grafik `labels.jpg` Ultralytics); **mAP total tampak tinggi** karena tertutup kelas mayoritas, tetapi **AP kelas minoritas rendah** dan paling sering tertukar di confusion matrix.
- **Penanganan (urut dari yang paling efektif):**
  1. **Tambah data kelas minoritas** (paling efektif).
  2. **Oversampling** gambar yang memuat kelas minoritas.
  3. **Augmentasi copy-paste** untuk menempatkan objek minoritas di berbagai latar.
  4. **Split train/val/test proporsional** (*stratified*) per kelas.
  5. **Pengayaan:** *class weighting* atau *focal loss*.

> **Aturan Diagnosis:** Jika mAP total mencapai `0,85` tetapi robot sering gagal mengambil ring atau kaleng, periksa **AP per kelas** dan **confusion matrix** terlebih dahulu—jangan tertipu angka rata-rata!

## Analisis Error Sistematis 4 Langkah

Ubah angka evaluasi menjadi aksi perbaikan konkret lewat empat langkah disiplin:

1. **Kumpulkan:** Ambil sekitar **20 False Positive** dan **20 False Negative** dari validation set beserta gambar aslinya.
2. **Kelompokkan:** Kategorikan penyebab tiap kesalahan—*objek kecil*, *oklusi*, *pencahayaan*, *motion blur*, *salah kelas*, atau *anotasi keliru/hilang*.
3. **Prioritaskan:** Urutkan kategori error berdasarkan **frekuensi × dampaknya terhadap tugas robot**.
4. **Perbaiki — Satu Perubahan per Run:** Ubah **hanya satu hal** per eksperimen, latih ulang, dan bandingkan sebagai run baru. Jika tiga hal diubah sekaligus, Anda tidak pernah tahu mana yang benar-benar membantu.
