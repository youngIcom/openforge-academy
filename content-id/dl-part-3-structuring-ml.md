# Bagian 3: Menyusun Proyek Machine Learning

Ini adalah kursus ketiga dari Deep Learning Specialization di [Coursera](https://www.coursera.org/specializations/deep-learning) yang dimoderatori oleh [DeepLearning.ai](http://deeplearning.ai/). Kursus ini diajarkan oleh Andrew Ng.

# Koleksi Catatan Kursus Andrew NG
* [**Bagian-1: Neural Networks dan Deep Learning**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-1-neural-network-deep-learning.md)
* [**Bagian 2: Meningkatkan Deep Neural Networks: Hyperparameter Tuning, Regularisasi, dan Optimasi**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-2-improving-deep-learning-network.md)
* [**Bagian-3: Menyusun Proyek Machine Learning**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-3-structuring-ml-projects.md)
* [**Bagian-4: Convolutional Neural Networks**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-4-convolutional-neural-network.md)
* [**Bagian-5: Sequence Models**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-5-sequence-models.md)

## Daftar Isi

* [Bagian 3: Menyusun Proyek Machine Learning](#bagian-3-menyusun-proyek-machine-learning)
   * [Daftar Isi](#daftar-isi)
   * [Ringkasan Kursus](#ringkasan-kursus)
   * [Strategi ML 1](#strategi-ml-1)
      * [Mengapa Strategi ML](#mengapa-strategi-ml)
      * [Ortogonalisasi](#ortogonalisasi)
      * [Single Number Evaluation Metric](#single-number-evaluation-metric)
      * [Satisficing dan Optimizing Metric](#satisficing-dan-optimizing-metric)
      * [Distribusi Train/Dev/Test](#distribusi-traindevtest)
      * [Ukuran Dev Set dan Test Set](#ukuran-dev-set-dan-test-set)
      * [Kapan Mengubah Dev/Test Set dan Metrik](#kapan-mengubah-devtest-set-dan-metrik)
      * [Mengapa Human-Level Performance?](#mengapa-human-level-performance)
      * [Avoidable Bias](#avoidable-bias)
      * [Memahami Human-Level Performance](#memahami-human-level-performance)
      * [Melampaui Human-Level Performance](#melampaui-human-level-performance)
      * [Meningkatkan Performa Model Anda](#meningkatkan-performa-model-anda)
   * [Strategi ML 2](#strategi-ml-2)
      * [Melakukan Error Analysis](#melakukan-error-analysis)
      * [Membersihkan Data yang Salah Label](#membersihkan-data-yang-salah-label)
      * [Bangun Sistem Pertama Anda dengan Cepat, Lalu Iterasi](#bangun-sistem-pertama-anda-dengan-cepat-lalu-iterasi)
      * [Melatih dan Menguji pada Distribusi yang Berbeda](#melatih-dan-menguji-pada-distribusi-yang-berbeda)
      * [Bias dan Variance dengan Distribusi Data yang Tidak Cocok](#bias-dan-variance-dengan-distribusi-data-yang-tidak-cocok)
      * [Mengatasi Data Mismatch](#mengatasi-data-mismatch)
      * [Transfer Learning](#transfer-learning)
      * [Multi-Task Learning](#multi-task-learning)
      * [Apa Itu End-to-End Deep Learning?](#apa-itu-end-to-end-deep-learning)
      * [Apakah Perlu Menggunakan End-to-End Deep Learning](#apakah-perlu-menggunakan-end-to-end-deep-learning)

## Ringkasan Kursus

Berikut adalah ringkasan kursus sebagaimana tertera pada [tautan kursus](https://www.coursera.org/learn/machine-learning-projects):

> Anda akan belajar cara membangun proyek machine learning yang sukses. Jika Anda bercita-cita menjadi pemimpin teknis di bidang AI dan mengetahui cara menentukan arah kerja tim Anda, kursus ini akan menunjukkan caranya.
>
> Sebagian besar materi ini belum pernah diajarkan di tempat lain, dan diambil dari pengalaman saya membangun serta meluncurkan banyak produk deep learning. Kursus ini juga memiliki dua "simulator penerbangan" yang memungkinkan Anda berlatih mengambil keputusan sebagai pemimpin proyek machine learning. Ini memberikan "pengalaman industri" yang biasanya baru Anda dapatkan setelah bertahun-tahun bekerja di bidang ML.
>
> Setelah 2 minggu, Anda akan:
> - Memahami cara mendiagnosis error dalam sistem machine learning, dan
> - Mampu memprioritaskan arah yang paling menjanjikan untuk mengurangi error
> - Memahami skenario ML yang kompleks, seperti training set dan test set yang tidak cocok (mismatched), serta membandingkan dengan dan/atau melampaui human-level performance
> - Mengetahui cara menerapkan end-to-end learning, transfer learning, dan multi-task learning
>
> Saya pernah melihat tim membuang waktu berbulan-bulan atau bertahun-tahun karena tidak memahami prinsip-prinsip yang diajarkan dalam kursus ini. Saya berharap kursus dua minggu ini akan menghemat waktu Anda berbulan-bulan.
>
> Ini adalah kursus yang berdiri sendiri (standalone), dan Anda dapat mengikutinya selama Anda memiliki pengetahuan dasar machine learning. Ini adalah kursus ketiga dalam Deep Learning Specialization.

## Strategi ML 1

### Mengapa Strategi ML

- Anda memiliki banyak ide tentang cara meningkatkan akurasi sistem deep learning Anda:
  - Mengumpulkan lebih banyak data.
  - Mengumpulkan training set yang lebih beragam.
  - Melatih algoritma lebih lama dengan gradient descent.
  - Mencoba algoritma optimasi yang berbeda (misalnya Adam).
  - Mencoba jaringan yang lebih besar.
  - Mencoba jaringan yang lebih kecil.
  - Mencoba dropout.
  - Menambahkan regularisasi L2.
  - Mengubah arsitektur jaringan (fungsi aktivasi, jumlah hidden unit, dll.)
- Kursus ini akan memberi Anda beberapa strategi untuk membantu menganalisis masalah Anda agar dapat melangkah ke arah yang akan membantu Anda mendapatkan hasil yang lebih baik.

### Ortogonalisasi

- Beberapa pengembang deep learning tahu persis hyperparameter apa yang harus disetel untuk mencoba mencapai satu efek tertentu. Proses inilah yang kita sebut ortogonalisasi (orthogonalization).
- Dalam ortogonalisasi, Anda memiliki beberapa kendali, tetapi setiap kendali melakukan tugas yang spesifik dan tidak memengaruhi kendali lainnya.
- Agar sistem supervised learning berjalan dengan baik, Anda biasanya perlu menyetel tombol-tombol kendali sistem Anda untuk memastikan empat hal terpenuhi — rantai asumsi dalam machine learning:
  1. Anda harus memfit training set dengan baik pada cost function (mendekati human-level performance jika memungkinkan).
     - Jika tidak tercapai, Anda dapat mencoba jaringan yang lebih besar, algoritma optimasi lain (seperti Adam)...
  2. Memfit dev set dengan baik pada cost function.
     - Jika tidak tercapai, Anda dapat mencoba regularisasi, training set yang lebih besar...
  3. Memfit test set dengan baik pada cost function.
     - Jika tidak tercapai, Anda dapat mencoba dev set yang lebih besar...
  4. Berperforma baik di dunia nyata.
     - Jika tidak tercapai, Anda dapat mencoba mengubah dev set, mengubah cost function...

### Single Number Evaluation Metric

- Lebih baik dan lebih cepat menetapkan single-number evaluation metric untuk proyek Anda sebelum memulainya.
- Perbedaan antara precision dan recall (pada contoh klasifikasi kucing):
  - Misalkan kita menjalankan classifier pada 10 https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/3-%20Structuring%20Machine%20Learning%20Projects/Images/ yang terdiri dari 5 kucing dan 5 bukan kucing. Classifier mengidentifikasi ada 4 kucing, tetapi mengidentifikasi 1 kucing yang salah.
  - Confusion matrix:

      |                   | Prediksi kucing | Prediksi bukan kucing |
      | ----------------- | --------------- | --------------------- |
      | Aktual kucing     | 3               | 2                     |
      | Aktual bukan kucing | 1             | 4                     |
  - **Precision**: persentase kucing yang benar dari seluruh hasil yang dikenali sebagai kucing: P = 3/(3 + 1)
  - **Recall**: persentase pengenalan kucing yang benar dari seluruh data kucing aktual: R = 3/(3 + 2)
  - **Accuracy**: (3+4)/10
- Menggunakan precision/recall untuk evaluasi memang baik dalam banyak kasus, tetapi secara terpisah keduanya tidak memberi tahu Anda algoritma mana yang lebih baik. Contoh:

  | Classifier | Precision | Recall |
  | ---------- | --------- | ------ |
  | A          | 95%       | 90%    |
  | B          | 98%       | 85%    |
- Hal yang lebih baik adalah menggabungkan precision dan recall menjadi satu single (real) number evaluation metric. Terdapat metrik bernama skor `F1`, yang menggabungkan keduanya
  - Anda dapat menganggap skor `F1` sebagai rata-rata dari precision dan recall
    `F1 = 2 / ((1/P) + (1/R))`

### Satisficing dan Optimizing Metric

- Terkadang sulit untuk mendapatkan satu single-number evaluation metric. Contoh:

  | Classifier | F1   | Waktu eksekusi |
  | ---------- | ---- | -------------- |
  | A          | 90%  | 80 ms          |
  | B          | 92%  | 95 ms          |
  | C          | 92%  | 1.500 ms       |
- Jadi kita dapat menyelesaikannya dengan memilih satu optimizing metric dan menetapkan metrik lainnya sebagai satisficing metric. Contoh:
  ```
  Maximize F1                     # optimizing metric
  subject to running time < 100ms # satisficing metric
  ```
- Sehingga sebagai aturan umum:
  ```
  Maximize 1     # optimizing metric (one optimizing metric)
  subject to N-1 # satisficing metric (N-1 satisficing metrics)
  ```

### Distribusi Train/Dev/Test

- Dev set dan test set harus berasal dari distribusi yang sama.
- Pilih dev set dan test set agar mencerminkan data yang Anda perkirakan akan didapat di masa depan dan Anda anggap penting untuk mendapatkan performa yang baik.
- Menetapkan dev set serta metrik validasi pada dasarnya adalah mendefinisikan target yang ingin Anda capai.

### Ukuran Dev Set dan Test Set

- Cara lama dalam membagi data adalah 70% training, 30% test atau 60% training, 20% dev, 20% test.
- Cara lama tersebut berlaku untuk jumlah contoh sekitar ~ <100.000.
- Dalam deep learning modern, jika Anda memiliki satu juta contoh atau lebih, pembagian yang wajar adalah 98% training, 1% dev, 1% test.

### Kapan Mengubah Dev/Test Set dan Metrik

- Mari kita ambil sebuah contoh. Pada contoh klasifikasi kucing, kita memiliki hasil metrik berikut:

  | Metrik      | Classification error                                         |
  | ----------- | ------------------------------------------------------------ |
  | Algoritma A | 3% error (Tetapi banyak https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/3-%20Structuring%20Machine%20Learning%20Projects/Images/ pornografi yang dianggap sebagai kucing https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/3-%20Structuring%20Machine%20Learning%20Projects/Images/ di sini) |
  | Algoritma B | 5% error                                                     |
  - Pada contoh terakhir ini, jika kita memilih algoritma terbaik berdasarkan metrik, pilihannya adalah "A", tetapi jika pengguna yang memutuskan, pilihannya adalah "B".
  - Oleh karena itu dalam kasus ini, kita ingin dan perlu mengubah metrik kita.
  - `OldMetric = (1/m) * sum(y_pred[i] != y[i] ,m)`
    - Di mana m adalah jumlah item pada Dev set.
  - `NewMetric = (1/sum(w[i])) * sum(w[i] * (y_pred[i] != y[i]) ,m)`
    - di mana:
       - `w[i] = 1                   if x[i] is not porn`
       - `w[i] = 10                 if x[i] is porn`

- Ini sebenarnya adalah contoh ortogonalisasi di mana Anda harus mengambil masalah machine learning dan memecahnya menjadi langkah-langkah yang terpisah:

  1. Cari tahu cara mendefinisikan metrik yang menangkap apa yang ingin Anda lakukan — tentukan targetnya.
  2. Pikirkan cara untuk benar-benar unggul pada metrik ini — cara membidik/menembak target secara akurat.

- Kesimpulan: jika performa baik pada metrik + dev/test set Anda tidak sesuai dengan performa baik pada aplikasi Anda, ubahlah metrik dan/atau dev/test set Anda.

### Mengapa Human-Level Performance?

- Kita membandingkan dengan human-level performance karena dua alasan utama:
  1. Karena kemajuan dalam deep learning, algoritma machine learning tiba-tiba bekerja jauh lebih baik sehingga menjadi jauh lebih mungkin di banyak bidang aplikasi bagi algoritma machine learning untuk benar-benar kompetitif dengan human-level performance.
  2. Ternyata alur kerja dalam merancang dan membangun sistem machine learning jauh lebih efisien ketika Anda mencoba melakukan sesuatu yang juga dapat dilakukan oleh manusia.
- Setelah suatu algoritma mencapai human-level performance, kemajuan dan peningkatan akurasinya melambat.
    ![01- Why human-level performance](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/3-%20Structuring%20Machine%20Learning%20Projects/Images//01-_Why_human-level_performance.png)
- Anda tidak akan melampaui tingkat error yang disebut "Bayes optimal error".
- Tidak ada rentang error yang besar antara human-level error dan Bayes optimal error.
- Manusia cukup baik dalam banyak tugas. Jadi selama machine learning masih lebih buruk daripada manusia, Anda dapat:
  - Mendapatkan data berlabel dari manusia.
  - Memperoleh wawasan dari error analysis manual: mengapa seseorang dapat menjawab dengan benar?
  - Analisis bias/variance yang lebih baik.

### Avoidable Bias

- Misalkan algoritma klasifikasi kucing memberikan hasil berikut:

  | Manusia            | 1%   | 7.5% |
  | ------------------ | ---- | ---- |
  | **Training error** | 8%   | 8%   |
  | **Dev Error**      | 10%  | 10%  |
  - Pada contoh sebelah kiri, karena human-level error adalah 1%, maka kita harus berfokus pada **bias**.
  - Pada contoh sebelah kanan, karena human-level error adalah 7,5%, maka kita harus berfokus pada **variance**.
  - Human-level error digunakan sebagai proksi (estimasi) untuk Bayes optimal error. Bayes optimal error selalu lebih kecil (lebih baik), tetapi human-level dalam sebagian besar kasus tidak jauh darinya.
  - Anda tidak bisa berbuat lebih baik daripada Bayes error kecuali Anda mengalami overfitting.
  - `Avoidable bias = Training error - Human (Bayes) error`
  - `Variance = Dev error - Training error`

### Memahami Human-Level Performance

- Saat memilih human-level performance, nilainya harus dipilih berdasarkan apa yang ingin Anda capai dengan sistem tersebut.
- Anda mungkin memiliki beberapa tingkat human-level performance berdasarkan pengalaman manusia. Kemudian Anda memilih human-level performance (proksi untuk Bayes error) yang paling sesuai untuk sistem yang sedang Anda bangun.
- Meningkatkan algoritma deep learning menjadi lebih sulit setelah Anda mencapai human-level performance.
- Ringkasan bias/variance dengan human-level performance:
  1. human-level error (proksi untuk Bayes error)
     - Hitung `avoidable bias = training error - human-level error`
     - Jika selisih **avoidable bias** lebih besar, maka ini adalah masalah *bias* dan Anda harus menggunakan strategi untuk mengatasi **bias**.
  2. training error
     - Hitung `variance = dev error - training error`
     - Jika selisih **variance** lebih besar, maka Anda harus menggunakan strategi untuk mengatasi **variance**.
  3. Dev error
- Jadi memiliki estimasi human-level performance memberi Anda estimasi Bayes error. Dan ini memungkinkan Anda membuat keputusan lebih cepat mengenai apakah Anda harus fokus mengurangi bias atau mengurangi variance dari algoritma Anda.
- Teknik-teknik ini cenderung bekerja dengan baik sampai Anda melampaui human-level performance, di mana setelah itu Anda mungkin tidak lagi memiliki estimasi Bayes error yang baik untuk membantu Anda mengambil keputusan ini dengan sangat jelas.

### Melampaui Human-Level Performance

- Dalam beberapa masalah, deep learning telah melampaui human-level performance. Seperti:
  - Periklanan online (online advertising).
  - Rekomendasi produk (product recommendation).
  - Persetujuan pinjaman (loan approval).
- Contoh-contoh terakhir tersebut bukanlah tugas persepsi alami, melainkan pembelajaran pada data terstruktur. Manusia jauh lebih unggul dalam tugas persepsi alami seperti computer vision dan pengenalan suara (speech recognition).
- Lebih sulit bagi mesin untuk melampaui human-level performance dalam tugas persepsi alami. Namun sudah ada beberapa sistem yang berhasil mencapainya.

### Meningkatkan Performa Model Anda

- Dua asumsi mendasar dari supervised learning:
  1. Anda dapat memfit training set dengan cukup baik. Ini kurang lebih berarti Anda dapat mencapai **avoidable bias** yang rendah.
  2. Performa pada training set tergeneralisasi dengan cukup baik ke dev/test set. Ini kurang lebih berarti **variance** tidak terlalu buruk.
- Untuk meningkatkan sistem supervised deep learning Anda, ikuti panduan berikut:
  1. Lihat selisih antara human-level error dan training error — **avoidable bias**.
  2. Lihat selisih antara error dev/test set dan error training set — **Variance**.
  3. Jika **avoidable bias** besar, Anda memiliki opsi berikut:
     - Melatih model yang lebih besar.
     - Melatih lebih lama / menggunakan algoritma optimasi yang lebih baik (seperti Momentum, RMSprop, Adam).
     - Mencari arsitektur NN / pencarian hyperparameter yang lebih baik.
  4. Jika **variance** besar, Anda memiliki opsi berikut:
     - Mendapatkan lebih banyak data training.
     - Regularisasi (L2, Dropout, augmentasi data).
     - Mencari arsitektur NN / pencarian hyperparameter yang lebih baik.


## Strategi ML 2

### Melakukan Error Analysis

- Error analysis — proses memeriksa secara manual kesalahan yang dibuat oleh algoritma Anda. Hal ini dapat memberi Anda wawasan tentang apa yang harus dilakukan selanjutnya. Contoh:
  - Pada contoh klasifikasi kucing, jika Anda memiliki 10% error pada dev set dan Anda ingin menurunkan error tersebut.
  - Anda menemukan bahwa beberapa data yang salah klasifikasi adalah gambar anjing yang terlihat seperti kucing. Haruskah Anda mencoba membuat cat classifier Anda bekerja lebih baik pada gambar anjing (hal ini bisa memakan waktu beberapa minggu)?
  - Pendekatan error analysis:
    - Ambil 100 contoh dev set yang salah diklasifikasikan secara acak.
    - Hitung berapa banyak yang merupakan anjing.
    - Jika 5 dari 100 adalah anjing, maka melatih classifier Anda agar lebih baik pada anjing akan menurunkan error Anda hingga maksimal 9,5% (disebut ceiling), yang mungkin terlalu kecil.
    - Jika 50 dari 100 adalah anjing, maka Anda bisa menurunkan error Anda hingga 5%, yang cukup masuk akal dan sebaiknya Anda kerjakan.
- Berdasarkan contoh tersebut, error analysis membantu Anda menganalisis error sebelum mengambil tindakan yang bisa memakan banyak waktu tanpa diperlukan.
- Terkadang, Anda dapat mengevaluasi beberapa ide error analysis secara paralel dan memilih ide terbaik. Buatlah spreadsheet untuk melakukannya dan mengambil keputusan, misalnya:

  | Gambar       | Anjing | Kucing Besar (Great Cats) | Buram (Blurry) | Filter Instagram | Komentar             |
  | ------------ | ------ | ------------------------- | -------------- | ---------------- | -------------------- |
  | 1            | ✓      |                           |                | ✓                | Pitbul               |
  | 2            | ✓      |                           | ✓              | ✓                |                      |
  | 3            |        |                           |                |                  | Hari hujan di kebun binatang |
  | 4            |        | ✓                         |                |                  |                      |
  | ....         |        |                           |                |                  |                      |
  | **% total**  | **8%** | **43%**                   | **61%**        | **12%**          |                      |
- Pada contoh di atas, Anda akan memutuskan untuk mengerjakan kategori kucing besar (*great cats*) atau gambar buram (*blurry*) https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/3-%20Structuring%20Machine%20Learning%20Projects/Images/ untuk meningkatkan performa Anda.
- Prosedur penghitungan cepat ini, yang sering kali dapat Anda lakukan paling lama hanya dalam beberapa jam, benar-benar dapat membantu Anda mengambil keputusan prioritas yang jauh lebih baik, serta memahami seberapa menjanjikan berbagai pendekatan yang berbeda untuk dikerjakan.

### Membersihkan Data yang Salah Label

- Algoritma DL cukup tahan (robust) terhadap error acak pada training set, tetapi kurang tahan terhadap error sistematis. Namun tetap baik untuk memperbaiki label-label tersebut jika Anda mampu.
- Jika Anda ingin memeriksa data yang salah label pada dev/test set, Anda juga sebaiknya mencoba error analysis dengan menambahkan kolom salah label (Mislabeled). Contoh:

  | Gambar       | Anjing | Kucing Besar (Great Cats) | Buram (Blurry) | Salah Label | Komentar |
  | ------------ | ------ | ------------------------- | -------------- | ----------- | -------- |
  | 1            | ✓      |                           |                |             |          |
  | 2            | ✓      |                           | ✓              |             |          |
  | 3            |        |                           |                |             |          |
  | 4            |        | ✓                         |                |             |          |
  | ....         |        |                           |                |             |          |
  | **% total**  | **8%** | **43%**                   | **61%**        | **6%**      |          |
  - Maka:
    - Jika error keseluruhan dev set: 10%
      - Maka error akibat data yang salah label: 0,6%
      - Maka error akibat penyebab lain: 9,4%
    - Maka Anda sebaiknya berfokus pada error 9,4% daripada pada data yang salah label.
- Pertimbangkan panduan berikut saat memperbaiki contoh dev/test yang salah label:
  - Terapkan proses yang sama pada dev set dan test set Anda untuk memastikan keduanya tetap berasal dari distribusi yang sama.
  - Pertimbangkan untuk memeriksa contoh yang dijawab benar oleh algoritma Anda sekaligus yang dijawab salah. (Tidak selalu dilakukan jika Anda sudah mencapai akurasi yang baik)
  - Data train dan (dev/test) sekarang mungkin berasal dari distribusi yang sedikit berbeda.
  - Sangat penting agar dev set dan test set berasal dari distribusi yang sama. Namun tidak masalah jika train set berasal dari distribusi yang sedikit berbeda.

### Bangun Sistem Pertama Anda dengan Cepat, Lalu Iterasi

- Langkah-langkah yang Anda ambil untuk membuat proyek deep learning Anda:
  - Siapkan dev/test set dan metrik
  - Bangun sistem awal dengan cepat
  - Gunakan analisis Bias/Variance & Error analysis untuk memprioritaskan langkah selanjutnya.

### Melatih dan Menguji pada Distribusi yang Berbeda

- Banyak tim yang mengerjakan aplikasi deep learning memiliki training set yang berbeda dari dev/test set karena besarnya kebutuhan deep learning akan data.
- Ada beberapa strategi yang dapat diikuti ketika distribusi training set berbeda dari distribusi dev/test set.
  - Opsi satu (tidak disarankan): mengacak semua data menjadi satu lalu mengekstrak training set dan dev/test set secara acak.
    - Kelebihan: semua set sekarang berasal dari distribusi yang sama.
    - Kekurangan: distribusi lain (dunia nyata) yang tadinya berada di dev/test set akan muncul lebih sedikit di dev/test set yang baru, dan itu mungkin bukan hal yang ingin Anda capai.
  - Opsi dua: mengambil sebagian contoh dari dev/test set dan menambahkannya ke training set.
    - Kelebihan: distribusi yang Anda pedulikan kini menjadi target Anda.
    - Kekurangan: distribusi pada training set dan dev/test set sekarang berbeda. Namun Anda akan mendapatkan performa yang lebih baik dalam jangka panjang.

### Bias dan Variance dengan Distribusi Data yang Tidak Cocok

- Analisis Bias dan Variance berubah ketika training set dan dev/test set berasal dari distribusi yang berbeda.
- Contoh: contoh klasifikasi kucing. Misalkan Anda telah mengerjakannya dan mencapai hasil ini:
  - Human error: 0%
  - Train error: 1%
  - Dev error: 10%
  - Pada contoh ini, Anda mungkin mengira ini adalah masalah variance, tetapi karena distribusinya tidak sama, Anda tidak bisa memastikannya. Karena bisa saja train set mudah untuk dilatih, sedangkan dev set lebih sulit.
- Untuk mengatasi masalah ini, kita membuat set baru bernama train-dev set sebagai subset acak dari training set (sehingga memiliki distribusi yang sama) dan kita mendapatkan:
  - Human error: 0%
  - Train error: 1%
  - Train-dev error: 9%
  - Dev error: 10%
  - Sekarang kita yakin bahwa ini adalah masalah high variance.
- Misalkan kita memiliki situasi yang berbeda:
  - Human error: 0%
  - Train error: 1%
  - Train-dev error: 1,5%
  - Dev error: 10%
  - Dalam kasus ini kita memiliki sesuatu yang disebut masalah *Data mismatch*.
- Kesimpulan:
  1. Human-level error (proksi untuk Bayes error)
  2. Train error
     - Hitung `avoidable bias = training error - human level error`
     - Jika selisihnya besar, maka itu adalah masalah **Avoidable bias** dan Anda harus menggunakan strategi untuk high **bias**.
  3. Train-dev error
     - Hitung `variance = training-dev error - training error`
     - Jika selisihnya besar, maka itu adalah masalah high **variance** dan Anda harus menggunakan strategi untuk mengatasinya.
  4. Dev error
     - Hitung `data mismatch = dev error - train-dev error`
     - Jika selisihnya jauh lebih besar dibandingkan train-dev error, itu adalah masalah **Data mismatch**.
  5. Test error
     - Hitung `degree of overfitting to dev set = test error - dev error`
     - Jika selisihnya besar (positif), maka mungkin Anda perlu mencari dev set yang lebih besar (dev set dan test set berasal dari distribusi yang sama, jadi satu-satunya cara munculnya selisih besar di sini — yakni performa jauh lebih baik pada dev set daripada test set — adalah jika entah bagaimana Anda mengalami overfitting terhadap dev set).
- Sayangnya, tidak banyak cara sistematis untuk menangani data mismatch. Ada beberapa hal yang dapat dicoba terkait hal ini pada bagian berikutnya.

### Mengatasi Data Mismatch

- Tidak ada solusi yang sepenuhnya sistematis untuk masalah ini, tetapi ada beberapa hal yang dapat Anda coba.
1. Lakukan error analysis manual untuk mencoba memahami perbedaan antara training set dan dev/test set.
2. Buat data training lebih mirip, atau kumpulkan lebih banyak data yang mirip dengan dev/test set.
- Jika tujuan Anda adalah membuat data training lebih mirip dengan dev set, salah satu teknik yang dapat Anda gunakan adalah **Artificial data synthesis** (sintesis data buatan) yang dapat membantu Anda membuat lebih banyak data training.
    - Gabungkan sebagian data training Anda dengan sesuatu yang dapat mengubahnya menjadi distribusi dev/test set.
      - Contoh:
        1. Menggabungkan audio normal dengan suara bising mobil untuk mendapatkan contoh audio dengan kebisingan mobil.
        2. Menghasilkan gambar mobil menggunakan grafis 3D dalam contoh klasifikasi mobil.
    - Berhati-hatilah dan ingatlah apakah Anda mungkin secara tidak sengaja menyimulasikan data hanya dari subset kecil ruang semua contoh yang mungkin terjadi, karena NN Anda dapat mengalami overfitting pada data buatan ini (seperti suara bising mobil tertentu atau desain tertentu dari mobil grafis 3D).

### Transfer Learning

- Menerapkan pengetahuan yang Anda pelajari pada tugas A dan menerapkannya pada tugas B.
- Sebagai contoh, Anda telah melatih cat classifier dengan banyak data, lalu Anda dapat menggunakan sebagian dari NN yang telah dilatih tersebut untuk menyelesaikan masalah klasifikasi sinar-X (x-ray).
- Untuk melakukan transfer learning, hapus layer terakhir dari NN beserta bobotnya, lalu:
  1. Opsi 1: jika Anda memiliki dataset yang kecil — pertahankan semua bobot lainnya sebagai bobot tetap (fixed weights). Tambahkan layer terakhir yang baru, inisialisasi bobot layer baru tersebut, dan masukkan data baru ke NN untuk mempelajari bobot baru tersebut.
  2. Opsi 2: jika Anda memiliki cukup banyak data, Anda dapat melatih ulang semua bobot.
- Opsi 1 dan 2 disebut **fine-tuning**, sedangkan pelatihan pada tugas A disebut **pretraining**.
- Kapan transfer learning masuk akal digunakan:
  - Tugas A dan B memiliki input X yang sama (misalnya gambar, audio).
  - Anda memiliki banyak data untuk tugas A sebagai sumber transfer dan relatif lebih sedikit data untuk tugas B sebagai tujuan transfer.
  - Fitur tingkat rendah (low-level features) dari tugas A dapat bermanfaat untuk mempelajari tugas B.

### Multi-Task Learning

- Berbeda dengan transfer learning yang merupakan proses berurutan di mana Anda belajar dari tugas A lalu mentransfernya ke tugas B, dalam multi-task learning Anda memulai secara bersamaan, mencoba membuat satu neural network melakukan beberapa hal sekaligus. Dan kemudian masing-masing tugas ini diharapkan membantu semua tugas lainnya.
- Contoh:
  - Anda ingin membangun sistem pengenalan objek yang mendeteksi pejalan kaki, mobil, rambu berhenti (stop sign), dan lampu lalu lintas (satu gambar memiliki banyak label).
  - Maka bentuk Y adalah `(4,m)` karena kita memiliki 4 kelas dan masing-masing bersifat biner.
  - Maka   
  `Cost = (1/m) * sum(sum(L(y_hat(i)_j, y(i)_j))), i = 1..m, j = 1..4`, di mana   
  `L = - y(i)_j * log(y_hat(i)_j) - (1 - y(i)_j) * log(1 - y_hat(i)_j)`
- Pada contoh tersebut Anda bisa saja melatih 4 neural network secara terpisah, tetapi jika sebagian fitur awal pada neural network dapat dibagikan di antara berbagai jenis objek tersebut, maka Anda akan mendapati bahwa melatih satu neural network untuk melakukan empat hal menghasilkan performa yang lebih baik dibandingkan melatih 4 neural network yang sepenuhnya terpisah untuk melakukan keempat tugas tersebut secara terpisah.
- Multi-task learning juga tetap bekerja jika y tidak lengkap untuk beberapa label. Contoh:
  ```
  Y = [1 ? 1 ...]
      [0 0 1 ...]
      [? 1 ? ...]
  ```
  - Dan dalam kasus ini ia akan bekerja dengan baik meskipun ada data yang hilang, hanya saja loss function-nya akan berbeda:   
    `Loss = (1/m) * sum(sum(L(y_hat(i)_j, y(i)_j) for all j which y(i)_j != ?))`
- Multi-task learning masuk akal digunakan ketika:
  1. Melatih pada sekumpulan tugas yang dapat memperoleh manfaat dari fitur tingkat rendah (lower-level features) yang sama.
  2. Biasanya, jumlah data yang Anda miliki untuk setiap tugas cukup mirip.
  3. Dapat melatih jaringan yang cukup besar untuk bekerja dengan baik pada semua tugas.
- Jika Anda dapat melatih NN yang cukup besar, performa multi-task learning dibandingkan memisah-misahkan tugas menjadi lebih baik.
- Saat ini transfer learning lebih sering digunakan daripada multi-task learning.

### Apa Itu End-to-End Deep Learning?

- Beberapa sistem memiliki beberapa tahapan untuk diimplementasikan. Sistem end-to-end deep learning mengimplementasikan seluruh tahapan tersebut dengan satu NN tunggal.
- Contoh 1:
  - Sistem pengenalan suara (speech recognition):
    ```
    Audio ---> Features --> Phonemes --> Words --> Transcript    # non-end-to-end system
    Audio ---------------------------------------> Transcript    # end-to-end deep learning system
    ```
  - End-to-end deep learning memberi data lebih banyak kebebasan, ia mungkin tidak menggunakan fonem saat pelatihan!
- Untuk membangun sistem end-to-end deep learning yang bekerja dengan baik, kita memerlukan dataset yang besar (lebih banyak data dibandingkan sistem non-end-to-end). Jika kita memiliki dataset kecil, implementasi biasa sudah bisa bekerja dengan baik.
- Contoh 2:
  - Sistem pengenalan wajah (face recognition):
    ```
    Image ---------------------> Face recognition    # end-to-end deep learning system
    Image --> Face detection --> Face recognition    # deep learning system - best approach for now
    ```
  - Dalam praktiknya, pendekatan terbaik adalah yang kedua untuk saat ini.
  - Pada implementasi kedua, ini adalah pendekatan dua langkah di mana kedua bagian diimplementasikan menggunakan deep learning.
  - Pendekatan ini bekerja dengan baik karena lebih sulit mendapatkan banyak gambar orang di depan kamera dibandingkan mendapatkan gambar wajah orang dan membandingkannya.
  - Pada implementasi kedua di langkah terakhir, NN menerima dua wajah sebagai input dan menghasilkan output apakah kedua wajah tersebut adalah orang yang sama atau bukan.
- Contoh 3:
  - Sistem terjemahan mesin (machine translation):
    ```
    English --> Text analysis --> ... --> French    # non-end-to-end system
    English ----------------------------> French    # end-to-end deep learning system - best approach
    ```
  - Di sini sistem end-to-end deep learning bekerja lebih baik karena kita memiliki cukup data untuk membangunnya.
- Contoh 4:
  - Memperkirakan usia anak dari gambar sinar-X tangan:
  ```
  Image --> Bones --> Age    # non-end-to-end system - best approach for now
  Image ------------> Age    # end-to-end system
  ```
  - Pada contoh ini sistem non-end-to-end bekerja lebih baik karena kita tidak memiliki cukup data untuk melatih sistem end-to-end.

### Apakah Perlu Menggunakan End-to-End Deep Learning

- Kelebihan end-to-end deep learning:
  - Biarkan data yang berbicara. Dengan pendekatan machine learning murni, NN Anda yang mempelajari input dari X ke Y mungkin lebih mampu menangkap statistik apa pun yang ada di dalam data, daripada dipaksa mencerminkan praanggapan manusia.
  - Lebih sedikit perancangan komponen secara manual yang dibutuhkan.
- Kekurangan end-to-end deep learning:
  - Mungkin membutuhkan jumlah data yang sangat besar.
  - Mengabaikan komponen rancangan manual yang berpotensi berguna (yang lebih membantu pada dataset yang lebih kecil).
- Menerapkan end-to-end deep learning:
  - Pertanyaan kunci: Apakah Anda memiliki data yang cukup untuk mempelajari fungsi dengan **kompleksitas** yang dibutuhkan untuk memetakan x ke y?
  - Gunakan ML/DL untuk mempelajari beberapa komponen individual.
  - Saat menerapkan supervised learning, Anda harus memilih dengan cermat jenis pemetaan X ke Y apa yang ingin Anda pelajari bergantung pada tugas apa yang datanya bisa Anda peroleh.
