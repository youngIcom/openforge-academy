# Bagian 4: Convolutional Neural Networks (CNN)

Ini adalah kursus keempat dari Spesialisasi Deep Learning di [Coursera](https://www.coursera.org/specializations/deep-learning) yang dimoderatori oleh [DeepLearning.ai](http://deeplearning.ai/). Kursus ini diajarkan oleh Andrew Ng.

# Koleksi Catatan Kursus Andrew NG
* [**Bagian 1: Neural Networks and Deep Learning**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-1-neural-network-deep-learning.md)
* [**Bagian 2: Improving Deep Neural Networks: Hyperparameter tuning, Regularization and Optimization**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-2-improving-deep-learning-network.md)
* [**Bagian 3: Structuring Machine Learning Projects**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-3-structuring-ml-projects.md)
* [**Bagian 4: Convolutional Neural Networks**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-4-convolutional-neural-network.md)
* [**Bagian 5: Sequence Models**](https://www.kaggle.com/ashishpatel26/andrewng-p-5-sequence-models)

## Daftar Isi

* [Bagian 4: Convolutional Neural Networks (CNN)](#bagian-4-convolutional-neural-networks-cnn)
   * [Daftar Isi](#daftar-isi)
   * [Ringkasan Kursus](#ringkasan-kursus)
   * [Dasar-Dasar CNN](#dasar-dasar-cnn)
      * [Computer Vision](#computer-vision)
      * [Contoh Deteksi Tepi (Edge Detection)](#contoh-deteksi-tepi-edge-detection)
      * [Padding](#padding)
      * [Strided Convolution](#strided-convolution)
      * [Convolution pada Volume (Convolutions over Volumes)](#convolution-pada-volume-convolutions-over-volumes)
      * [Satu Layer pada Convolutional Network](#satu-layer-pada-convolutional-network)
      * [Contoh Sederhana Convolutional Network](#contoh-sederhana-convolutional-network)
      * [Pooling Layers](#pooling-layers)
      * [Contoh Convolutional Neural Network](#contoh-convolutional-neural-network)
      * [Mengapa Menggunakan Convolution?](#mengapa-menggunakan-convolution)
   * [Model Deep Convolutional: Studi Kasus](#model-deep-convolutional-studi-kasus)
      * [Mengapa Mempelajari Studi Kasus?](#mengapa-mempelajari-studi-kasus)
      * [Jaringan Klasik (Classic Networks)](#jaringan-klasik-classic-networks)
      * [Residual Networks (ResNets)](#residual-networks-resnets)
      * [Mengapa ResNet Bekerja dengan Baik](#mengapa-resnet-bekerja-dengan-baik)
      * [Network in Network dan 1×1 Convolution](#network-in-network-dan-11-convolution)
      * [Motivasi Jaringan Inception](#motivasi-jaringan-inception)
      * [Jaringan Inception (GoogLeNet)](#jaringan-inception-googlenet)
      * [Menggunakan Implementasi Open-Source](#menggunakan-implementasi-open-source)
      * [Transfer Learning](#transfer-learning)
      * [Data Augmentation](#data-augmentation)
      * [Kondisi Computer Vision Saat Ini](#kondisi-computer-vision-saat-ini)
   * [Deteksi Objek (Object Detection)](#deteksi-objek-object-detection)
      * [Lokalisasi Objek (Object Localization)](#lokalisasi-objek-object-localization)
      * [Deteksi Landmark (Landmark Detection)](#deteksi-landmark-landmark-detection)
      * [Deteksi Objek (Object Detection)](#deteksi-objek-object-detection-1)
      * [Implementasi Convolutional untuk Sliding Windows](#implementasi-convolutional-untuk-sliding-windows)
      * [Prediksi Bounding Box](#prediksi-bounding-box)
      * [Intersection Over Union (IoU)](#intersection-over-union-iou)
      * [Non-max Suppression](#non-max-suppression)
      * [Anchor Boxes](#anchor-boxes)
      * [Algoritma YOLO](#algoritma-yolo)
      * [Region Proposals (R-CNN)](#region-proposals-r-cnn)
   * [Aplikasi Khusus: Pengenalan Wajah & Neural Style Transfer](#aplikasi-khusus-pengenalan-wajah--neural-style-transfer)
      * [Pengenalan Wajah (Face Recognition)](#pengenalan-wajah-face-recognition)
         * [Apa itu pengenalan wajah?](#apa-itu-pengenalan-wajah)
         * [One-Shot Learning](#one-shot-learning)
         * [Siamese Network](#siamese-network)
         * [Triplet Loss](#triplet-loss)
         * [Verifikasi Wajah dan Klasifikasi Biner](#verifikasi-wajah-dan-klasifikasi-biner)
      * [Neural Style Transfer](#neural-style-transfer)
         * [Apa itu neural style transfer?](#apa-itu-neural-style-transfer)
         * [Apa yang dipelajari oleh Deep ConvNet?](#apa-yang-dipelajari-oleh-deep-convnet)
         * [Cost Function](#cost-function)
         * [Content Cost Function](#content-cost-function)
         * [Style Cost Function](#style-cost-function)
         * [Generalisasi 1D dan 3D](#generalisasi-1d-dan-3d)
   * [Tambahan](#tambahan)
      * [Keras](#keras)

## Ringkasan Kursus

Berikut adalah ringkasan kursus sebagaimana tertera pada [tautan kursus](https://www.coursera.org/learn/convolutional-neural-networks):

> Kursus ini akan mengajarkan Anda cara membangun convolutional neural network dan menerapkannya pada data gambar. Berkat deep learning, computer vision bekerja jauh lebih baik dibandingkan dua tahun lalu, dan hal ini memungkinkan berbagai aplikasi menarik mulai dari mengemudi otonom yang aman, pengenalan wajah yang akurat, hingga pembacaan gambar radiologi secara otomatis.
>
> Anda akan:
> - Memahami cara membangun convolutional neural network, termasuk variasi terkini seperti residual networks.
> - Mengetahui cara menerapkan convolutional network pada tugas deteksi dan pengenalan visual.
> - Mengetahui cara menggunakan neural style transfer untuk menghasilkan karya seni.
> - Mampu menerapkan algoritma-algoritma ini pada berbagai data gambar, video, dan data 2D atau 3D lainnya.
>
> Ini adalah kursus keempat dari Spesialisasi Deep Learning.

## Dasar-Dasar CNN

> Pelajari cara mengimplementasikan layer-layer dasar CNN (pooling, convolution) dan menumpuknya dengan tepat dalam jaringan yang dalam (deep network) untuk menyelesaikan masalah klasifikasi gambar multi-kelas.

### Computer Vision

- Computer vision adalah salah satu bidang aplikasi yang berkembang sangat pesat berkat deep learning.
- Beberapa aplikasi computer vision yang menggunakan deep learning meliputi:
  - Mobil otonom (self-driving cars).
  - Pengenalan wajah (face recognition).
- Deep learning juga memungkinkan terciptanya jenis karya seni baru.
- Perubahan pesat di bidang computer vision memungkinkan aplikasi-aplikasi baru yang beberapa tahun lalu belum bisa dilakukan.
- Teknik deep learning di computer vision selalu berevolusi dan melahirkan arsitektur baru yang juga dapat membantu kita di bidang lain selain computer vision.
  - Sebagai contoh, Andrew Ng mengambil beberapa ide dari computer vision dan menerapkannya pada pengenalan suara (speech recognition).
- Contoh masalah computer vision meliputi:
  - Klasifikasi gambar (image classification).
  - Deteksi objek (object detection).
    - Mendeteksi objek sekaligus menentukan lokasinya.
  - Neural style transfer.
    - Mengubah gaya sebuah gambar menggunakan gambar lain.
- Salah satu tantangan dalam masalah computer vision adalah gambar bisa berukuran sangat besar, sementara kita menginginkan algoritma yang cepat dan akurat untuk mengolahnya.
  - Sebagai contoh, gambar berukuran `1000x1000` merepresentasikan 3 juta fitur/input bagi fully connected neural network. Jika hidden layer berikutnya berisi 1000 unit, maka kita harus mempelajari bobot (weights) berukuran `[1000, 3 juta]`, yaitu 3 miliar parameter hanya pada layer pertama—dan itu sangat mahal secara komputasi!
- Salah satu solusinya adalah membangun jaringan menggunakan **convolution layer** alih-alih **fully connected layer**.

### Contoh Deteksi Tepi (Edge Detection)

- Operasi convolution merupakan salah satu blok dasar utama dari CNN. Salah satu contoh penggunaan convolution adalah operasi deteksi tepi (edge detection) pada gambar.
- Layer-layer awal pada CNN dapat mendeteksi tepi, kemudian layer-layer tengah mendeteksi bagian-bagian objek, dan layer-layer akhir menyatukan bagian-bagian tersebut untuk menghasilkan output.
- Pada sebuah gambar, kita dapat mendeteksi tepi vertikal, tepi horizontal, atau deteksi tepi secara menyeluruh.
- Deteksi tepi vertikal:
  - Contoh operasi convolution untuk mendeteksi tepi vertikal:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//01.png)
  - Pada contoh terakhir, matriks `6x6` yang dikonvolusi dengan filter/kernel `3x3` menghasilkan matriks `4x4`.
  - Jika Anda melakukan operasi convolution di TensorFlow, Anda akan menemukan fungsi `tf.nn.conv2d`. Di Keras, Anda akan menemukan fungsi `Conv2d`.
  - Filter deteksi tepi vertikal akan mencari area `3x3` pada gambar di mana terdapat wilayah terang yang diikuti oleh wilayah gelap.
  - Jika kita menerapkan filter ini pada wilayah putih yang diikuti wilayah gelap, filter tersebut akan menemukan tepi di antara kedua warna sebagai nilai positif. Namun jika kita menerapkan filter yang sama pada wilayah gelap yang diikuti wilayah putih, hasilnya akan bernilai negatif. Untuk mengatasinya, kita dapat menggunakan fungsi nilai mutlak (`abs`) agar hasilnya positif.
- Deteksi tepi horizontal:
  - Filternya akan berbentuk seperti ini:

    ```
    1	1	1
    0	0	0
    -1	-1	-1
    ```

- Ada banyak cara untuk mengisi angka di dalam filter deteksi tepi horizontal maupun vertikal. Sebagai contoh, berikut adalah filter **Sobel** vertikal (idenya adalah memberi bobot lebih pada baris tengah):

  ```
  1	0	-1
  2	0	-2
  1	0	-1
  ```

- Ada juga yang disebut filter **Scharr** (idenya adalah memberi perhatian sangat besar pada baris tengah):

  ```
  3	0	-3
  10	0	-10
  3	0	-3
  ```

- Pelajaran penting dalam deep learning adalah kita tidak perlu merancang angka-angka ini secara manual; kita dapat memperlakukannya sebagai bobot (weights) lalu mempelajarinya. Jaringan dapat mempelajari tepi horizontal, vertikal, bersudut, atau jenis tepi apa pun secara otomatis alih-alih menentukannya secara manual.

### Padding

- Untuk menggunakan deep neural network, kita sangat membutuhkan **padding**.
- Pada bagian sebelumnya, kita melihat bahwa matriks `6x6` yang dikonvolusi dengan filter/kernel `3x3` menghasilkan matriks `4x4`.
- Secara umum, jika matriks `nxn` dikonvolusi dengan filter/kernel `fxf`, maka hasilnya adalah matriks berukuran `n-f+1, n-f+1`.
- Operasi convolution mengecilkan ukuran matriks jika `f > 1`.
- Kita ingin menerapkan operasi convolution berkali-kali, tetapi jika gambar terus menyusut, kita akan kehilangan banyak data dalam proses ini. Selain itu, piksel-piksel di bagian tepi gambar jauh lebih jarang digunakan dibandingkan piksel lainnya.
- Jadi, masalah pada convolution tanpa padding adalah:
  - Mengecilkan ukuran output.
  - Membuang banyak informasi yang berada di bagian tepi gambar.
- Untuk mengatasi masalah ini, kita dapat menambahkan padding pada gambar input sebelum convolution dengan menyisipkan sejumlah baris dan kolom di sekelilingnya. Kita menyebut jumlah padding sebagai `P`, yaitu jumlah baris/kolom yang disisipkan di bagian atas, bawah, kiri, dan kanan gambar.
- Pada hampir semua kasus, nilai padding diisi dengan nol (zero padding).
- Aturan umumnya sekarang: jika matriks `nxn` dikonvolusi dengan filter/kernel `fxf` dan padding `p`, maka hasilnya adalah matriks berukuran `n+2p-f+1, n+2p-f+1`.
- Jika `n = 6`, `f = 3`, dan `p = 1`, maka ukuran gambar output adalah `n+2p-f+1 = 6+2-3+1 = 6`. Ukuran gambar tetap terjaga.
- *Same convolution* adalah convolution dengan padding sedemikian rupa sehingga ukuran output sama dengan ukuran input. Nilainya diberikan oleh persamaan:

  ```
  P = (f-1) / 2
  ```

- Dalam computer vision, `f` biasanya bernilai ganjil. Salah satu alasannya adalah agar filter memiliki nilai pusat (center value).

### Strided Convolution

- Strided convolution adalah komponen lain yang digunakan dalam CNN.
- Kita menyebut stride sebagai `S`.
- Saat melakukan operasi convolution, kita menggunakan `S` untuk menentukan berapa piksel lompatan yang dilakukan saat menggeser filter/kernel. Pada contoh-contoh sebelumnya, nilai `S` adalah 1.
- Sekarang aturan umumnya adalah:
- Jika matriks `nxn` dikonvolusi dengan filter/kernel `fxf`, padding `p`, dan stride `s`, maka hasilnya adalah matriks berukuran `(n+2p-f)/s + 1, (n+2p-f)/s + 1`.
- Jika `(n+2p-f)/s + 1` menghasilkan pecahan, kita mengambil nilai **floor** (pembulatan ke bawah) dari nilai tersebut.
- Dalam buku teks matematika, operasi convolution membalik (flipping) filter terlebih dahulu sebelum menggunakannya. Apa yang kita lakukan sebenarnya disebut operasi *cross-correlation*, tetapi dalam praktik deep learning modern, operasi inilah yang disebut sebagai operasi convolution.
- *Same convolution* adalah convolution dengan padding sehingga ukuran output sama dengan ukuran input. Nilainya diberikan oleh persamaan:

  ```
  p = (n*s - n + f - s) / 2
  Ketika s = 1 ==> P = (f-1) / 2
  ```

### Convolution pada Volume (Convolutions over Volumes)

- Kita telah melihat cara kerja convolution pada gambar 2D; sekarang mari kita lihat bagaimana jika kita ingin melakukan convolution pada gambar 3D (gambar RGB).
- Kita akan mengonvolusi gambar dengan tinggi, lebar, dan jumlah channel tertentu menggunakan filter dengan tinggi, lebar, dan jumlah channel yang sama. Perhatikan bahwa jumlah channel pada gambar dan jumlah channel pada filter harus sama.
- Kita dapat menyebutnya sebagai filter bertumpuk (stacked filters) untuk setiap channel!
- Contoh:
  - Gambar input: `6x6x3`
  - Filter: `3x3x3`
  - Gambar hasil: `4x4x1`
  - Pada hasil di atas, `p = 0`, `s = 1`.
- Perhatikan bahwa output di sini hanya berupa 2D.
- Kita dapat menggunakan beberapa filter sekaligus untuk mendeteksi berbagai fitur atau tepi. Contoh:
  - Gambar input: `6x6x3`
  - 10 Filter: `3x3x3`
  - Gambar hasil: `4x4x10`
  - Pada hasil di atas, `p = 0`, `s = 1`.

### Satu Layer pada Convolutional Network

- Pertama, kita mengonvolusi sejumlah filter terhadap input yang diberikan, lalu menambahkan bias ke setiap output filter, dan kemudian menerapkan ReLU pada hasilnya. Contoh:
  - Gambar input: `6x6x3` `# a0`
  - 10 Filter: `3x3x3` `# W1`
  - Gambar hasil: `4x4x10` `# W1a0`
  - Tambahkan `b` (bias) berukuran `10x1`, menghasilkan gambar `4x4x10` `# W1a0 + b`
  - Terapkan ReLU, menghasilkan gambar `4x4x10` `# A1 = RELU(W1a0 + b)`
  - Pada hasil di atas, `p = 0`, `s = 1`.
  - Petunjuk: jumlah parameter di sini adalah `(3x3x3x10) + 10 = 280`.
- Contoh di atas membentuk satu layer dalam CNN.

- Petunjuk: berapa pun ukuran inputnya, jumlah parameternya tetap sama selama ukuran filternya sama. Hal ini membuatnya tidak mudah mengalami overfitting.
- Berikut adalah beberapa notasi yang akan kita gunakan. Jika layer $l$ adalah conv layer:

  ```
  Hyperparameters
  f[l] = filter size
  p[l] = padding	# Default is zero
  s[l] = stride
  nc[l] = number of filters

  Input:  n[l-1] x n[l-1] x nc[l-1]	Or	 nH[l-1] x nW[l-1] x nc[l-1]
  Output: n[l] x n[l] x nc[l]	Or	 nH[l] x nW[l] x nc[l]
  Where n[l] = (n[l-1] + 2p[l] - f[l] / s[l]) + 1

  Each filter is: f[l] x f[l] x nc[l-1]

  Activations: a[l] is nH[l] x nW[l] x nc[l]
  		     A[l] is m x nH[l] x nW[l] x nc[l]   # In batch or minbatch training
  		     
  Weights: f[l] * f[l] * nc[l-1] * nc[l]
  bias:  (1, 1, 1, nc[l])
  ```

### Contoh Sederhana Convolutional Network

- Mari kita bangun sebuah contoh besar.
  - Gambar Input adalah: `a0 = 39x39x3`
    - `n0 = 39` dan `nc0 = 3`
  - Layer pertama (Conv layer):
    - `f1 = 3`, `s1 = 1`, dan `p1 = 0`
    - `number of filters = 10` (jumlah filter = 10)
    - Maka outputnya adalah `a1 = 37x37x10`
      - `n1 = 37` dan `nc1 = 10`
  - Layer kedua (Conv layer):
    - `f2 = 5`, `s2 = 2`, `p2 = 0`
    - `number of filters = 20` (jumlah filter = 20)
    - Outputnya adalah `a2 = 17x17x20`
      - `n2 = 17`, `nc2 = 20`
    - Petunjuk: penyusutan ukuran terjadi jauh lebih cepat karena stride bernilai 2.
  - Layer ketiga (Conv layer):
    - `f3 = 5`, `s3 = 2`, `p3 = 0`
    - `number of filters = 40` (jumlah filter = 40)
    - Outputnya adalah `a3 = 7x7x40`
      - `n3 = 7`, `nc3 = 40`
  - Layer keempat (Fully connected Softmax):
    - `a3 = 7x7x40 = 1960` sebagai sebuah vektor.
- Pada contoh di atas, Anda melihat bahwa ukuran gambar semakin mengecil setelah setiap layer dan itulah tren yang umum saat ini.
- Jenis-jenis layer dalam convolutional network:
  - Convolution. `#Conv`
  - Pooling `#Pool`
  - Fully connected `#FC`

### Pooling Layers

- Selain conv layer, CNN sering menggunakan pooling layer untuk memperkecil ukuran input, mempercepat komputasi, dan membuat beberapa fitur yang dideteksi menjadi lebih robust.
- Contoh Max pooling:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//02.png)
  - Contoh ini memiliki hyperparameter `f = 2`, `s = 2`, dan `p = 0`.
- Prinsip max pooling adalah: jika sebuah fitur terdeteksi di mana saja dalam filter ini, pertahankan angka yang besar tersebut. Namun alasan utama orang menggunakan pooling adalah karena teknik ini bekerja dengan baik dalam praktik dan mengurangi beban komputasi.
- Max pooling tidak memiliki parameter yang perlu dipelajari.
- Contoh Max pooling pada input 3D:
  - Input: `4x4x10`
  - `Max pooling size = 2` dan `stride = 2`
  - Output: `2x2x10`
- Average pooling mengambil nilai rata-rata alih-alih mengambil nilai maksimum.
- Max pooling jauh lebih sering digunakan daripada average pooling dalam praktik.
- Jika stride pada pooling sama dengan ukuran filternya, maka pooling tersebut akan memberikan efek penyusutan ukuran.
- Ringkasan hyperparameter:
  - `f` : ukuran filter.
  - `s` : stride.
  - Padding jarang digunakan di sini.
  - Max atau average pooling.

### Contoh Convolutional Neural Network

- Sekarang kita akan membahas contoh CNN lengkap. Contoh ini mirip dengan ***LeNet-5*** yang diciptakan oleh Yann LeCun.
  - Gambar Input adalah: `a0 = 32x32x3`
    - `n0 = 32` dan `nc0 = 3`
  - Layer pertama (Conv layer): `#Conv1`
    - `f1 = 5`, `s1 = 1`, dan `p1 = 0`
    - `number of filters = 6`
    - Maka outputnya adalah `a1 = 28x28x6`
      - `n1 = 28` dan `nc1 = 6`
    - Lalu terapkan (Max pooling): `#Pool1`
      - `f1p = 2`, dan `s1p = 2`
      - Outputnya adalah `a1 = 14x14x6`
  - Layer kedua (Conv layer): `#Conv2`
    - `f2 = 5`, `s2 = 1`, `p2 = 0`
    - `number of filters = 16`
    - Outputnya adalah `a2 = 10x10x16`
      - `n2 = 10`, `nc2 = 16`
    - Lalu terapkan (Max pooling): `#Pool2`
      - `f2p = 2`, dan `s2p = 2`
      - Outputnya adalah `a2 = 5x5x16`
  - Layer ketiga (Fully connected): `#FC3`
    - Jumlah neuron adalah 120.
    - Output `a3 = 120 x 1`. Nilai 400 berasal dari `5x5x16`.
  - Layer keempat (Fully connected): `#FC4`
    - Jumlah neuron adalah 84.
    - Output `a4 = 84 x 1`.
  - Layer kelima (Softmax):
    - Jumlah neuron adalah 10 jika kita ingin mengidentifikasi misalnya 10 digit angka.
- Petunjuk: Conv1 dan Pool1 biasanya dihitung sebagai satu layer.
- Beberapa statistik mengenai contoh di atas:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//03.png)
- Jumlah hyperparameter sangat banyak. Untuk memilih nilainya masing-masing, Anda sebaiknya mengikuti panduan yang akan kita bahas nanti atau melihat literatur dan mengambil ide serta angka-angka dari sana.
- Biasanya ukuran input mengecil seiring bertambahnya layer, sementara jumlah filternya meningkat.
- Sebuah CNN biasanya terdiri dari satu atau lebih convolution (bukan hanya satu seperti contoh di atas) yang diikuti oleh pooling.
- Fully connected layer memiliki jumlah parameter terbanyak dalam jaringan.
- Untuk merangkai blok-blok ini bersama, sebaiknya lihat dulu contoh-contoh yang sudah terbukti berhasil untuk mendapatkan intuisi.

### Mengapa Menggunakan Convolution?

- Dua keunggulan utama Convolution adalah:
  - Berbagi parameter (*Parameter sharing*).
    - Detektor fitur (seperti detektor tepi vertikal) yang berguna di satu bagian gambar kemungkinan besar juga berguna di bagian lain gambar tersebut.
  - Koneksi yang jarang (*Sparsity of connections*).
    - Pada setiap layer, setiap nilai output hanya bergantung pada sejumlah kecil input, sehingga membuatnya memiliki sifat *translation invariance* (invarian terhadap pergeseran).
- Menggabungkan semuanya:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//04.png)

## Model Deep Convolutional: Studi Kasus

> Pelajari trik dan metode praktis yang digunakan dalam deep CNN langsung dari makalah-makalah penelitian.

### Mengapa Mempelajari Studi Kasus?

- Kita telah mempelajari Conv layer, pooling layer, dan fully connected layer. Ternyata para peneliti computer vision menghabiskan beberapa tahun terakhir untuk mencari tahu cara merangkai layer-layer tersebut.
- Untuk mendapatkan intuisi, Anda harus melihat contoh-contoh yang telah dibuat.
- Beberapa arsitektur neural network yang bekerja dengan baik pada satu tugas sering kali juga bekerja dengan baik pada tugas lainnya.
- Berikut beberapa jaringan CNN klasik:
  - **LeNet-5**
  - **AlexNet**
  - **VGG**
- Arsitektur CNN terbaik yang memenangkan kompetisi ImageNet tersebut adalah **ResNet** dan memiliki 152 layer!
- Ada juga arsitektur bernama **Inception** yang dibuat oleh Google yang sangat berguna untuk dipelajari dan diterapkan pada tugas Anda.
- Membaca dan mencoba model-model yang disebutkan dapat meningkatkan kemampuan Anda dan memberi banyak ide untuk menyelesaikan tugas Anda.

### Jaringan Klasik (Classic Networks)

- Pada bagian ini kita akan membahas jaringan klasik yaitu **LeNet-5**, **AlexNet**, dan **VGG**.

- **LeNet-5**

  - Tujuan model ini adalah mengidentifikasi digit tulisan tangan pada gambar grayscale `32x32x1`. Berikut adalah ilustrasinya:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//05.png)
  - Model ini dipublikasikan pada tahun 1998. Layer terakhirnya saat itu belum menggunakan softmax.
  - Memiliki 60 ribu parameter.
  - Dimensi gambar mengecil sementara jumlah channel meningkat.
  - `Conv ==> Pool ==> Conv ==> Pool ==> FC ==> FC ==> softmax` — susunan semacam ini cukup umum.
  - Fungsi aktivasi yang digunakan dalam makalahnya adalah Sigmoid dan Tanh. Implementasi modern menggunakan ReLU pada sebagian besar kasus.
  - [[LeCun et al., 1998. Gradient-based learning applied to document recognition]](http://ieeexplore.ieee.org/document/726791/?reload=true)

- **AlexNet**

  - Dinamai berdasarkan Alex Krizhevsky yang merupakan penulis pertama makalah ini. Penulis lainnya termasuk Geoffrey Hinton.

  - Tujuan model ini adalah tantangan ImageNet yang mengklasifikasikan gambar ke dalam 1000 kelas. Berikut adalah ilustrasi modelnya:

  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//06.png)

  - Ringkasan:

    - ```
      Conv => Max-pool => Conv => Max-pool => Conv => Conv => Conv => Max-pool ==> Flatten ==> FC ==> FC ==> Softmax
      ```

  - Mirip dengan LeNet-5 tetapi lebih besar.

  - Memiliki 60 juta parameter dibandingkan 60 ribu parameter pada LeNet-5.

  - Menggunakan fungsi aktivasi ReLU.

  - Makalah aslinya menggunakan Multiple GPU dan Local Response Normalization (LRN).

    - Multiple GPU digunakan karena GPU saat itu belum terlalu cepat.
    - Para peneliti membuktikan bahwa Local Response Normalization tidak terlalu membantu, jadi untuk saat ini Anda tidak perlu repot memahami atau mengimplementasikannya.

  - Makalah ini meyakinkan para peneliti computer vision bahwa deep learning sangat penting.

  - [[Krizhevsky et al., 2012. ImageNet classification with deep convolutional neural networks]](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks.pdf)

- **VGG-16**

  - Merupakan modifikasi dari AlexNet.
  - Alih-alih memiliki banyak hyperparameter, mari buat jaringan yang lebih sederhana.
  - Berfokus hanya pada blok-blok berikut:
    - CONV = filter 3 X 3, s = 1, same
    - MAX-POOL = 2 X 2, s = 2
  - Berikut adalah arsitekturnya:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//07.png)
  - Jaringan ini tergolong besar bahkan menurut standar modern. Memiliki sekitar 138 juta parameter.
    - Sebagian besar parameternya berada di fully connected layer.
  - Membutuhkan total memori sebesar 96 MB per gambar hanya untuk forward propagation!
    - Sebagian besar memori berada di layer-layer awal.
  - Jumlah filter meningkat dari 64 menjadi 128, lalu 256, hingga 512. Filter 512 dibuat dua kali.
  - Pooling menjadi satu-satunya komponen yang bertanggung jawab mengecilkan dimensi.
  - Ada versi lain bernama **VGG-19** yang merupakan versi lebih besar. Namun sebagian besar orang menggunakan VGG-16 daripada VGG-19 karena performanya hampir sama.
  - Makalah VGG menarik karena mencoba membuat aturan-aturan tertentu dalam penggunaan CNN.
  - [[Simonyan & Zisserman 2015. Very deep convolutional networks for large-scale image recognition]](https://arxiv.org/abs/1409.1556)

### Residual Networks (ResNets)

- Neural network yang sangat dalam sulit dilatih karena masalah *vanishing gradient* dan *exploding gradient*.
- Pada bagian ini kita akan mempelajari *skip connection* yang memungkinkan Anda mengambil aktivasi dari suatu layer dan langsung mengirimkannya ke layer lain yang jauh lebih dalam di dalam NN, sehingga memungkinkan Anda melatih NN besar bahkan dengan lebih dari 100 layer.
- **Residual block**
  - ResNet dibangun dari kumpulan Residual block.
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//08.png)
  - Mereka menambahkan shortcut/skip connection sebelum aktivasi kedua.
  - Penulis blok ini menemukan bahwa Anda dapat melatih NN yang lebih dalam dengan menumpuk blok ini.
  - [[He et al., 2015. Deep residual networks for image recognition]](https://arxiv.org/abs/1512.03385)
- **Residual Network**
  - Adalah NN yang terdiri dari beberapa Residual block.
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//09.png)
  - Jaringan ini dapat dibuat lebih dalam tanpa menurunkan performanya. Pada NN biasa (*Plain networks*), secara teori semakin dalam jaringan seharusnya memberikan solusi yang lebih baik, tetapi karena masalah vanishing dan exploding gradient, performa jaringan justru memburuk seiring bertambahnya kedalaman. Berkat Residual Network, kini kita bisa membuatnya sedalam yang kita inginkan.
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//10.png)
  - Di sebelah kiri adalah NN biasa dan di sebelah kanan adalah ResNet. Seperti yang terlihat, performa ResNet meningkat seiring bertambahnya kedalaman jaringan.
  - Dalam beberapa kasus, menambah kedalaman tidak memengaruhi performa dan itu bergantung pada masalah yang Anda tangani.
  - Beberapa orang mencoba melatih hingga 1000 layer saat ini, meskipun belum umum digunakan dalam praktik.
  - [He et al., 2015. Deep residual networks for image recognition]

### Mengapa ResNet Bekerja dengan Baik

- Mari kita lihat beberapa contoh yang menjelaskan mengapa ResNet bekerja dengan baik.

  - Misalkan kita memiliki sebuah NN besar sebagai berikut:

    - `X --> Big NN --> a[l]`

  - Mari kita tambahkan dua layer ke jaringan ini sebagai residual block:

    - `X --> Big NN --> a[l] --> Layer1 --> Layer2 --> a[l+2]`
    - Dan `a[l]` memiliki koneksi langsung ke `a[l+2]`.

  - Misalkan kita menggunakan aktivasi ReLU.

  - Maka:

    - ```
      a[l+2] = g( z[l+2] + a[l] )
      	   = g( W[l+2] a[l+1] + b[l+2] + a[l] )
      ```

  - Lalu jika kita menggunakan regularisasi L2 misalnya, `W[l+2]` akan bernilai nol. Katakanlah `b[l+2]` juga bernilai nol.

  - Maka `a[l+2] = g( a[l] ) = a[l]` tanpa nilai negatif.

  - Ini menunjukkan bahwa fungsi identitas sangat mudah dipelajari oleh sebuah residual block. Itulah sebabnya ia dapat melatih NN yang lebih dalam.

  - Selain itu, dua layer yang kita tambahkan tidak merusak performa NN besar yang sudah kita buat.

  - Petunjuk: dimensi `z[l+2]` dan `a[l]` harus sama pada ResNet. Jika dimensinya berbeda, kita menambahkan matriks parameter (yang dapat dipelajari atau bernilai tetap):

    - `a[l+2] = g( z[l+2] + ws * a[l] ) # Ws yang ditambahkan harus membuat dimensinya sama`
    - `ws` juga dapat berupa zero padding.

- Menggunakan skip-connection membantu gradien melakukan backpropagation sehingga memudahkan Anda melatih jaringan yang lebih dalam.

- Mari kita lihat ResNet pada gambar berikut.

  - Berikut adalah arsitektur dari **ResNet-34**:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//resNet.jpg)
  - Semua Conv 3x3 adalah *same convolution*.
  - Desain jaringan dibuat tetap sederhana.
  - Ukuran spasial / 2 => jumlah filter x 2.
  - Tidak menggunakan FC layer dan tidak menggunakan dropout.
  - Dua jenis blok utama digunakan dalam ResNet, terutama bergantung pada apakah dimensi input/output sama atau berbeda. Anda akan mengimplementasikan keduanya.
  - Garis putus-putus adalah kasus ketika dimensinya berbeda. Untuk mengatasinya, mereka melakukan down-sampling input sebesar 2 lalu menambahkan zero padding untuk menyamakan kedua dimensi. Ada trik lain yang disebut *bottleneck* yang akan kita bahas nanti.

- Konsep yang berguna (**Spectrum of Depth**):

  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//12.png)
  - Diambil dari [icml.cc/2016/tutorials/icml2016_tutorial_deep_residual_networks_kaiminghe.pdf](icml.cc/2016/tutorials/icml2016_tutorial_deep_residual_networks_kaiminghe.pdf)

- Jenis-jenis residual block:

  - Identity block:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//16.png)
    - Petunjuk: conv diikuti oleh batch norm `BN` sebelum `RELU`. Dimensi di sini sama.
    - Skip ini melompati 2 layer. Skip connection dapat melompati `n` koneksi dengan `n > 2`.
    - Gambar ini merepresentasikan layer-layer [Keras](https://keras.io/).
  - Convolutional block:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//17.png)
    - Conv dapat berupa bottleneck 1 x 1 conv.

### Network in Network dan 1×1 Convolution

- 1 x 1 convolution — yang juga kita sebut *Network in Network* — sangat berguna dalam banyak model CNN.

- Apa yang dilakukan 1 x 1 convolution? Bukankah itu hanya mengalikan dengan sebuah angka?

  - Mari kita lihat contoh pertama:
    - Input: `6x6x1`
    - Conv: `1x1x1` satu filter. `# 1 x 1 Conv`
    - Output: `6x6x1`
  - Contoh lain:
    - Input: `6x6x32`
    - Conv: `1x1x32` 5 filter. `# 1 x 1 Conv`
    - Output: `6x6x5`

- *Network in Network* diajukan dalam [Lin et al., 2013. Network in network]

- Teknik ini telah digunakan di banyak implementasi CNN modern seperti model ResNet dan Inception.

- 1 x 1 convolution berguna ketika:

  - Kita ingin mengecilkan jumlah channel. Kita juga menyebutnya transformasi fitur (*feature transformation*).
    - Pada contoh kedua yang dibahas di atas, kita mengecilkan input dari 32 menjadi 5 channel.
  - Nanti kita akan melihat bahwa dengan mengecilkannya, kita dapat menghemat banyak komputasi.
  - Jika kita menentukan jumlah filter 1 x 1 Conv sama dengan jumlah channel input, maka outputnya akan memiliki jumlah channel yang sama. Dalam hal ini, 1 x 1 Conv akan bertindak seperti non-linearitas dan mempelajari operator non-linear.

- Menggantikan fully connected layer dengan 1 x 1 convolution karena Yann LeCun meyakini keduanya adalah hal yang sama.

  - > Dalam Convolutional Nets, tidak ada yang namanya "fully-connected layers". Yang ada hanyalah convolution layer dengan kernel 1x1 convolution dan tabel koneksi penuh. [Yann LeCun](https://www.facebook.com/yann.lecun/posts/10152820758292143)

- [[Lin et al., 2013. Network in network]](https://arxiv.org/abs/1312.4400)

### Motivasi Jaringan Inception

- Saat merancang sebuah CNN, Anda harus menentukan sendiri semua layernya. Apakah Anda akan memilih 3 x 3 Conv, atau 5 x 5 Conv, atau mungkin max pooling layer. Anda punya banyak sekali pilihan.
- Apa yang dikatakan oleh **Inception** adalah: mengapa tidak menggunakan semuanya sekaligus?
- **Inception module**, versi naif:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//13.png)
  - Petunjuk: max-pool di sini menggunakan padding `same`.
  - Input ke inception module berukuran `28 x 28 x 192` dan outputnya berukuran `28 x 28 x 256`.
  - Kita menjalankan semua Conv dan pool yang mungkin diinginkan, lalu membiarkan NN belajar dan menentukan mana yang paling ingin digunakannya.
  - [[Szegedy et al. 2014. Going deeper with convolutions]](https://arxiv.org/abs/1409.4842)
- Masalah biaya komputasi pada model Inception:
  - Jika kita hanya fokus pada 5 x 5 Conv seperti pada contoh terakhir:
  - Ada 32 filter *same* berukuran 5 x 5, dan inputnya berukuran `28 x 28 x 192`.
  - Outputnya harus berukuran `28 x 28 x 32`.
  - Jumlah total perkalian yang dibutuhkan di sini adalah:
    - Jumlah output * Ukuran filter * Ukuran filter * Dimensi input
    - Yang sama dengan: `28 * 28 * 32 * 5 * 5 * 192 = 120 Juta`
    - 120 juta operasi perkalian masih menjadi masalah di komputer modern saat ini.
  - Dengan menggunakan 1 x 1 convolution, kita dapat mengurangi 120 juta menjadi hanya 12 juta. Mari kita lihat caranya.
- Menggunakan 1 x 1 convolution untuk mengurangi biaya komputasi:
  - Arsitektur barunya adalah:
    - Bentuk X0 adalah `(28, 28, 192)`
    - Lalu kita terapkan 16 `(1 x 1 Convolution)`
    - Itu menghasilkan X1 berbentuk `(28, 28, 16)`
      - Petunjuk: kita telah mengurangi dimensinya di sini.
    - Lalu terapkan 32 `(5 x 5 Convolution)`
    - Itu menghasilkan X2 berbentuk `(28, 28, 32)`
  - Sekarang mari hitung jumlah perkaliannya:
    - Untuk Conv pertama: `28 * 28 * 16 * 1 * 1 * 192 = 2.5 Juta`
    - Untuk Conv kedua: `28 * 28 * 32 * 5 * 5 * 16 = 10 Juta`
    - Jadi jumlah totalnya sekitar 12.5 Juta, yang jauh lebih baik dibandingkan 120 Juta.
- 1 x 1 Conv di sini disebut Bottleneck `BN`.
- Ternyata 1 x 1 Conv tidak menurunkan performa model.
- **Inception module**, versi pengurangan dimensi (*dimensions reduction*):
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//14.png)
- Contoh model inception di Keras:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//inception_block1a.png)

### Jaringan Inception (GoogLeNet)

- Jaringan Inception terdiri dari blok-blok Inception module yang dirangkai secara berurutan.
- Nama Inception diambil dari sebuah gambar *meme* yang berasal dari **film Inception**.
- Berikut adalah model lengkapnya:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//15.png)
- Terkadang blok Max-Pool digunakan sebelum inception module untuk mengurangi dimensi input.
- Terdapat 3 cabang Softmax pada posisi berbeda untuk mendorong jaringan mencapai tujuannya, serta membantu memastikan fitur-fitur perantara cukup baik untuk dipelajari jaringan; ternyata softmax0 dan softmax1 juga memberikan efek regularisasi.
- Sejak pengembangan Inception module, para penulis dan peneliti lain telah membangun versi-versi lain dari jaringan ini, seperti Inception v2, v3, dan v4. Ada pula jaringan yang menggabungkan Inception module dan ResNet secara bersamaan.
- [[Szegedy et al., 2014, Going Deeper with Convolutions]](https://arxiv.org/abs/1409.4842)

### Menggunakan Implementasi Open-Source

- Kita telah mempelajari banyak arsitektur NN dan ConvNet.
- Ternyata banyak dari NN ini sulit direplikasi karena ada beberapa detail yang mungkin tidak dijelaskan dalam makalahnya. Alasan lainnya antara lain:
  - Learning rate decay.
  - Penyetelan parameter (*parameter tuning*).
- Banyak peneliti deep learning merilis kode mereka secara open-source di internet pada situs seperti [Github](Github.com).
- Jika Anda melihat sebuah makalah penelitian dan ingin membangun sesuatu di atasnya, hal pertama yang harus Anda lakukan adalah mencari implementasi open-source dari makalah tersebut.
- Salah satu keuntungannya adalah Anda bisa mengunduh implementasi jaringan beserta parameter/bobotnya (*weights*). Penulisnya mungkin telah menggunakan banyak GPU dan menghabiskan berminggu-minggu untuk mencapai hasil tersebut, dan hasilnya langsung tersedia di hadapan Anda setelah Anda mengunduhnya.

### Transfer Learning

- Jika Anda menggunakan arsitektur NN tertentu yang pernah dilatih sebelumnya, Anda dapat menggunakan parameter/bobot terlatih (*pretrained*) tersebut alih-alih inisialisasi acak untuk menyelesaikan masalah Anda.
- Hal ini dapat membantu meningkatkan performa NN Anda.
- Model pretrained tersebut mungkin telah dilatih pada dataset besar seperti ImageNet, MS COCO, atau Pascal, dan menghabiskan banyak waktu untuk mempelajari parameter/bobot tersebut dengan hyperparameter yang teroptimasi. Ini bisa menghemat banyak waktu Anda.
- Mari kita lihat sebuah contoh:
  - Katakanlah Anda memiliki masalah klasifikasi kucing yang terdiri dari 3 kelas: Tigger, Misty, dan bukan keduanya (*neither*).
  - Anda tidak memiliki banyak data untuk melatih NN pada gambar-gambar tersebut.
  - Andrew merekomendasikan untuk mencari dan mengunduh NN yang bagus beserta bobotnya secara online, menghapus layer aktivasi softmax terakhir dan menggantinya dengan layer milik Anda sendiri, lalu membuat jaringan hanya mempelajari layer baru tersebut sementara bobot layer lainnya dibekukan (*fixed/frozen*).
  - Berbagai framework memiliki opsi untuk membekukan parameter pada layer tertentu menggunakan `trainable = 0` atau `freeze = 0`.
  - Salah satu trik yang dapat mempercepat pelatihan Anda adalah menjalankan NN pretrained tanpa layer softmax terakhir, mengambil representasi perantara dari gambar-gambar Anda, lalu menyimpannya ke disk. Setelah itu, gunakan representasi tersebut sebagai input ke NN yang dangkal (*shallow NN*). Cara ini dapat menghemat waktu yang dibutuhkan untuk melewatkan gambar melalui seluruh layer berulang kali.
    - Ini seperti mengubah gambar-gambar Anda menjadi vektor.
- Contoh lain:
  - Bagaimana jika pada contoh di atas Anda memiliki banyak foto kucing?
  - Salah satu hal yang dapat Anda lakukan adalah membekukan beberapa layer dari bagian awal jaringan pretrained dan melatih ulang bobot lainnya di dalam jaringan.
  - Ide lainnya adalah membuang layer-layer yang tidak dibekukan dan menggantinya dengan layer Anda sendiri.
- Contoh lain:
  - Jika Anda memiliki cukup banyak data, Anda dapat melakukan *fine-tuning* pada seluruh layer di jaringan pretrained Anda, tetapi jangan menginisialisasi parameter secara acak; biarkan parameter yang sudah terlatih tetap seperti adanya dan lanjutkan pelatihan dari sana.

### Data Augmentation

- Jika jumlah data bertambah, deep NN Anda akan bekerja lebih baik. *Data augmentation* adalah salah satu teknik yang digunakan deep learning untuk meningkatkan performa deep NN.
- Sebagian besar aplikasi computer vision saat ini membutuhkan lebih banyak data.
- Beberapa metode data augmentation yang digunakan untuk tugas computer vision meliputi:
  - Pencerminan (*Mirroring*).
  - Pemotongan acak (*Random cropping*).
    - Masalah pada teknik ini adalah Anda mungkin mengambil potongan (*crop*) yang salah.
    - Solusinya adalah membuat ukuran potongan cukup besar.
  - Rotasi (*Rotation*).
  - Pergeseran miring (*Shearing*).
  - Pelengkungan lokal (*Local warping*).
  - Pergeseran warna (*Color shifting*).
    - Sebagai contoh, kita menambahkan distorsi pada R, G, dan B sehingga gambar tetap dikenali sama oleh manusia, tetapi berbeda bagi komputer.
    - Dalam praktiknya, nilai yang ditambahkan diambil dari suatu distribusi probabilitas dan pergeseran ini berukuran kecil.
    - Membuat algoritma Anda lebih robust terhadap perubahan warna pada gambar.
    - Ada algoritma yang disebut ***PCA color augmentation*** yang menentukan pergeseran yang dibutuhkan secara otomatis.
- Mengimplementasikan distorsi selama pelatihan:
  - Anda dapat menggunakan thread CPU terpisah untuk membuatkan *mini-batch* yang terdistorsi sementara Anda melatih NN Anda.
- Data Augmentation juga memiliki beberapa hyperparameter. Titik awal yang baik adalah mencari implementasi data augmentation open-source, lalu menggunakannya atau menyetel hyperparameter tersebut.

### Kondisi Computer Vision Saat Ini

- Untuk masalah tertentu, kita mungkin memiliki sedikit data atau sangat banyak data.
- Masalah pengenalan suara (*speech recognition*) misalnya memiliki jumlah data yang besar, sementara pengenalan gambar memiliki jumlah data menengah, dan deteksi objek memiliki jumlah data yang relatif sedikit saat ini.
- Jika masalah Anda memiliki jumlah data yang besar, peneliti cenderung menggunakan:
  - Algoritma yang lebih sederhana.
  - Lebih sedikit rekayasa fitur manual (*hand engineering*).
- Jika Anda tidak memiliki banyak data, orang cenderung mencoba lebih banyak *hand engineering* ("Hacks") untuk masalah tersebut, seperti memilih arsitektur NN yang lebih kompleks.
- Karena kita belum memiliki terlalu banyak data pada banyak masalah computer vision, bidang ini masih sangat bergantung pada *hand engineering*.
- Kita akan melihat pada bab berikutnya bahwa karena deteksi objek memiliki lebih sedikit data, arsitektur NN yang lebih kompleks akan diperkenalkan.
- Tips untuk meraih hasil bagus pada benchmark / memenangkan kompetisi:
  - Ensembling.
    - Melatih beberapa jaringan secara independen dan merata-ratakan outputnya. Menggabungkan beberapa classifier.
    - Setelah Anda menentukan arsitektur terbaik untuk masalah Anda, inisialisasi beberapa model secara acak dan latih secara independen.
    - Cara ini bisa memberi peningkatan sekitar 2%.
    - Namun ini akan memperlambat sistem produksi Anda sebesar jumlah model dalam ensemble tersebut. Selain itu, memakan lebih banyak memori karena menyimpan semua model di memori.
    - Orang menggunakan ini di kompetisi, tetapi jarang digunakan dalam sistem produksi nyata.
  - Multi-crop saat waktu pengujian (*test time*).
    - Menjalankan classifier pada beberapa versi potongan gambar uji dan merata-ratakan hasilnya.
    - Ada teknik bernama *10 crops* yang menggunakan cara ini.
    - Cara ini bisa memberi hasil yang lebih baik di produksi.
- Gunakan kode open-source:
  - Gunakan arsitektur jaringan yang dipublikasikan di literatur.
  - Gunakan implementasi open-source jika memungkinkan.

  - Gunakan model pretrained dan lakukan *fine-tuning* pada dataset Anda.

## Deteksi Objek (Object Detection)

> Pelajari cara menerapkan pengetahuan Anda tentang CNN ke salah satu bidang computer vision yang paling menantang sekaligus paling populer: Deteksi Objek (*Object Detection*).

### Lokalisasi Objek (Object Localization)

- Deteksi objek adalah salah satu bidang di mana deep learning meraih hasil luar biasa dalam dua tahun terakhir.

- Apa itu lokalisasi dan deteksi?

  - **Image Classification (Klasifikasi Gambar)**:
    - Mengklasifikasikan gambar ke dalam satu kelas tertentu. Seluruh gambar merepresentasikan satu kelas. Kita tidak perlu mengetahui di mana persisnya lokasi objek. Biasanya hanya ada satu objek yang ditampilkan.
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//Classification.jpg)
  - **Classification with localization (Klasifikasi dengan lokalisasi)**:
    - Diberikan sebuah gambar, kita ingin mempelajari kelas dari gambar tersebut sekaligus di mana lokasi kelas tersebut di dalam gambar. Kita perlu mendeteksi kelas dan sebuah kotak persegi panjang yang menunjukkan letak objek tersebut. Biasanya hanya ada satu objek yang ditampilkan.
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//ClassificationLoc.jpg)
  - **Object detection (Deteksi Objek)**:
    - Diberikan sebuah gambar, kita ingin mendeteksi semua objek di dalam gambar yang termasuk dalam kelas-kelas tertentu beserta lokasinya masing-masing. Satu gambar dapat berisi lebih dari satu objek dengan kelas yang berbeda.
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//ObjectDetection.png)
  - **Semantic Segmentation (Segmentasi Semantik)**:
    - Kita ingin memberi label pada setiap piksel dalam gambar dengan label kategori. Semantic Segmentation tidak membedakan antar-instance (objek individu), melainkan hanya peduli pada piksel. Metode ini tidak mendeteksi objek secara terpisah, hanya piksel.
    - Jika ada dua objek dari kelas yang sama saling bersinggungan, kita tidak akan bisa memisahkannya.
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//SemanticSegmentation.png)
  - **Instance Segmentation (Segmentasi Instance)**:
    - Ini seperti versi masalah yang paling lengkap. Alih-alih hanya memprediksi bounding box, kita ingin mengetahui label pikselnya sekaligus membedakan setiap objek individu (*instance*).
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//InstanceSegmentation.png)

- Untuk melakukan klasifikasi gambar, kita menggunakan ConvNet dengan Softmax di bagian akhirnya.

- Untuk melakukan klasifikasi dengan lokalisasi, kita menggunakan ConvNet dengan softmax di bagian akhirnya ditambah empat angka `bx`, `by`, `bh`, dan `bw` untuk menunjukkan lokasi objek di dalam gambar. Dataset juga harus menyertakan keempat angka ini bersama label kelasnya.

- Mendefinisikan label target `Y` dalam masalah klasifikasi dengan lokalisasi:

  - ```
    Y = [
      		Pc				# Probability of an object is presented
      		bx				# Bounding box
      		by				# Bounding box
      		bh				# Bounding box
      		bw				# Bounding box
      		c1				# The classes
      		c2
      		...
    ]
    ```

  - Contoh (Objek ada):

    - ```
      Y = [
        		1		# Object is present
        		0
        		0
        		100
        		100
        		0
        		1
        		0
      ]
      ```

  - Contoh (Ketika objek tidak ada):

    - ```
      Y = [
        		0		# Object isn't presented
        		?		# ? means we dont care with other values
        		?
        		?
        		?
        		?
        		?
        		?
      ]
      ```

- Loss function untuk `Y` yang telah kita buat (contoh menggunakan squared error):

  - ```
    L(y',y) = {
      			(y1'-y1)^2 + (y2'-y2)^2 + ...           if y1 = 1
      			(y1'-y1)^2						if y1 = 0
    		}
    ```

  - Dalam praktiknya, kita menggunakan logistic regression loss untuk `pc`, log-likelihood loss untuk kelas-kelas, dan squared error untuk bounding box.

### Deteksi Landmark (Landmark Detection)

- Pada beberapa masalah computer vision, Anda perlu menghasilkan beberapa titik koordinat sebagai output. Hal itu disebut **deteksi landmark** (*landmark detection*).

- Sebagai contoh, jika Anda mengerjakan masalah pengenalan wajah, Anda mungkin menginginkan titik-titik pada wajah seperti sudut mata, sudut mulut, sudut hidung, dan sebagainya. Ini dapat membantu dalam banyak aplikasi seperti mendeteksi pose wajah.

- Bentuk `Y` untuk masalah pengenalan wajah yang perlu menghasilkan 64 landmark:

  - ```
    Y = [
      		THereIsAface				# Probability of face is presented 0 or 1
      		l1x,
      		l1y,
      		....,
      		l64x,
      		l64y
    ]
    ```

- Aplikasi lainnya adalah ketika Anda perlu mendapatkan kerangka (*skeleton*) seseorang menggunakan berbagai landmark/titik pada tubuh orang tersebut, yang sangat berguna di berbagai aplikasi.

- Petunjuk: pada data berlabel Anda, jika `l1x,l1y` adalah sudut kiri mata kiri, maka semua `l1x,l1y` pada contoh data lainnya juga harus konsisten menunjuk ke titik yang sama.

### Deteksi Objek (Object Detection)

- Kita akan menggunakan ConvNet untuk menyelesaikan masalah deteksi objek dengan teknik yang disebut algoritma deteksi *sliding windows*.
- Sebagai contoh, misalkan kita sedang mengerjakan deteksi objek Mobil.
- Langkah pertama, kita melatih ConvNet pada gambar mobil yang sudah dipotong (*cropped*) dan gambar bukan mobil.
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//18.png)
- Setelah selesai melatih ConvNet ini, kita menggunakannya dengan teknik sliding windows.
- Algoritma deteksi sliding windows:
  1. Tentukan ukuran kotak persegi panjang (*window*).
  2. Bagi gambar Anda ke dalam kotak-kotak berukuran yang telah dipilih. Setiap wilayah harus tercakup. Anda dapat menggunakan nilai stride tertentu.
  3. Untuk setiap kotak, masukkan potongan gambar tersebut ke dalam ConvNet dan tentukan apakah itu mobil atau bukan.
  4. Pilih ukuran kotak yang lebih besar/lebih kecil dan ulangi proses dari langkah 2 hingga 3.
  5. Simpan kotak-kotak yang terdeteksi berisi mobil.
  6. Jika dua kotak atau lebih saling berpotongan, pilih kotak dengan tingkat akurasi terbaik.
- Kelemahan sliding window adalah waktu komputasinya.
- Pada era machine learning sebelum deep learning, orang menggunakan linear classifier buatan tangan untuk mengklasifikasikan objek lalu memakai teknik sliding window. Linear classifier membuat komputasinya murah. Namun pada era deep learning, cara ini sangat mahal secara komputasi karena kompleksitas model deep learning.
- Untuk mengatasi masalah ini, kita dapat mengimplementasikan sliding windows dengan ***pendekatan Convolutional***.
- Ide lainnya adalah mengompresi model deep learning Anda.

### Implementasi Convolutional untuk Sliding Windows

- Mengubah FC layer menjadi convolutional layer (memprediksi kelas gambar dari empat kelas):
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//19.png)
  - Seperti yang terlihat pada gambar di atas, kita mengubah FC layer menjadi Conv layer menggunakan convolution dengan lebar dan tinggi filter yang sama dengan lebar dan tinggi inputnya.
- **Implementasi convolution untuk sliding windows**:
  - Pertama, misalkan ConvNet yang Anda latih berbentuk seperti ini (tanpa FC, semuanya conv layer):
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//20.png)
  - Katakanlah sekarang kita memiliki gambar `16 x 16 x 3` yang ingin diterapkan sliding windows. Dengan implementasi biasa seperti pada bagian sebelumnya, kita harus menjalankan ConvNet ini empat kali, masing-masing pada area `14 x 14` (pada gambar `16 x 16`).
  - Implementasi convolution-nya adalah sebagai berikut:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//21.png)
  - Sederhananya, kita langsung memasukkan seluruh gambar ke dalam ConvNet yang sama yang telah kita latih.
  - Sel kiri pada hasil ("yang berwarna biru") merepresentasikan sliding window pertama pada implementasi biasa. Sel-sel lainnya merepresentasikan jendela-jendela sisanya.
  - Cara ini jauh lebih efisien karena kini berbagi komputasi untuk keempat posisi tersebut sekaligus.
  - Contoh lainnya adalah sebagai berikut:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//22.png)
  - Contoh ini memiliki total 16 sliding windows yang berbagi komputasi secara bersamaan.
  - [[Sermanet et al., 2014, OverFeat: Integrated recognition, localization and detection using convolutional networks]](https://arxiv.org/abs/1312.6229)
- Kelemahan algoritma ini adalah posisi kotak persegi panjangnya tidak akan terlalu akurat. Bisa jadi tidak ada satu pun kotak yang pas tepat pada objek yang ingin dikenali.
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//23.png)
  - Kotak berwarna merah adalah kotak yang kita inginkan dan kotak berwarna biru adalah kotak mobil yang diperlukan.

### Prediksi Bounding Box

- Algoritma yang lebih baik dibandingkan yang dijelaskan pada bagian sebelumnya adalah [algoritma YOLO](https://arxiv.org/abs/1506.02640).

- YOLO adalah singkatan dari *You Only Look Once* dan dikembangkan pada tahun 2015.

- Algoritma YOLO:

  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//24.png)

  1. Misalkan kita memiliki gambar berukuran `100 x 100`.
  2. Tempatkan grid `3 x 3` di atas gambar. Untuk hasil yang lebih halus, Anda sebaiknya menggunakan grid `19 x 19` untuk gambar `100 x 100`.
  3. Terapkan algoritma klasifikasi dan lokalisasi yang telah kita bahas sebelumnya pada setiap sel grid. `bx` dan `by` merepresentasikan titik tengah objek di dalam masing-masing sel grid dan bersifat relatif terhadap sel tersebut sehingga rentangnya antara 0 dan 1, sementara `bh` dan `bw` merepresentasikan tinggi dan lebar objek yang bisa lebih besar dari 1.0 tetapi tetap berupa nilai floating point.
  4. Lakukan semuanya sekaligus dengan convolution sliding window. Jika bentuk `Y` adalah `1 x 8` seperti yang dibahas sebelumnya, maka output untuk gambar `100 x 100` akan berbentuk `3 x 3 x 8` yang berkorespondensi dengan hasil 9 sel grid.
  5. Menggabungkan hasil menggunakan titik tengah lokalisasi yang diprediksi.

- Kita akan menghadapi masalah jika ditemukan lebih dari satu objek di dalam satu kotak grid.

- Salah satu keunggulan utama yang membuat algoritma YOLO populer adalah kecepatannya yang sangat tinggi dan implementasinya berbasis ConvNet.

- Apa perbedaan YOLO dengan detektor objek lainnya? YOLO menggunakan satu jaringan CNN tunggal sekaligus untuk klasifikasi maupun lokalisasi objek menggunakan bounding box.

- Pada bagian selanjutnya kita akan melihat beberapa ide yang dapat membuat algoritma YOLO menjadi lebih baik.

### Intersection Over Union (IoU)

- Intersection Over Union adalah fungsi yang digunakan untuk mengevaluasi algoritma deteksi objek.
- Fungsi ini menghitung luas irisan (*intersection*) dan membaginya dengan luas gabungan (*union*). Secara lebih umum, *IoU adalah ukuran seberapa besar tumpang tindih antara dua bounding box*.
- Sebagai contoh:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//25.png)
  - Kotak merah adalah output berlabel (ground truth) dan kotak ungu adalah output hasil prediksi.
  - Untuk menghitung Intersection Over Union, pertama kita hitung luas gabungan kedua persegi panjang (yaitu gabungan area kotak pertama dan kedua), lalu hitung luas irisan di antara kedua persegi panjang tersebut.
  - Terakhir, `IOU = luas irisan / luas gabungan` (`intersection area / Union area`).
- Jika `IOU >= 0.5` maka hasilnya sudah dianggap baik. Jawaban terbaiknya adalah 1.
- Semakin tinggi nilai IoU, semakin baik akurasinya.

### Non-max Suppression

- Salah satu masalah yang muncul pada YOLO adalah algoritma ini dapat mendeteksi satu objek yang sama berkali-kali.
- Non-max Suppression adalah cara untuk memastikan YOLO hanya mendeteksi setiap objek satu kali.
- Sebagai contoh:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//26.png)
  - Setiap mobil memiliki dua atau lebih deteksi dengan probabilitas berbeda. Hal ini terjadi karena beberapa sel grid mengira sel merekalah yang memuat titik tengah objek tersebut.
- Algoritma Non-max Suppression:
  1. Misalkan kita menargetkan satu kelas sebagai kelas output.
  2. Bentuk `Y` adalah `[Pc, bx, by, bh, hw]` di mana `Pc` adalah probabilitas keberadaan objek tersebut.
  3. Buang semua kotak dengan `Pc < 0.6`.
  4. Selama masih ada kotak yang tersisa:
     1. Pilih kotak dengan `Pc` terbesar dan keluarkan sebagai prediksi.
     2. Buang kotak tersisa mana pun yang memiliki `IoU > 0.5` terhadap kotak yang baru dikeluarkan pada langkah sebelumnya (yaitu kotak dengan tumpang tindih tinggi, lebih besar dari ambang batas 0.5).
- Jika ada beberapa kelas/jenis objek `c` yang ingin dideteksi, Anda harus menjalankan Non-max Suppression sebanyak `c` kali, satu kali untuk setiap kelas output.

### Anchor Boxes

- Pada YOLO, satu sel grid hanya mendeteksi satu objek. Bagaimana jika satu sel grid ingin mendeteksi beberapa objek sekaligus?
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//27.png)
  - Mobil dan orang berada pada sel grid yang sama di sini.
  - Dalam praktiknya hal ini jarang terjadi.
- Ide *Anchor boxes* membantu kita menyelesaikan masalah ini.
- Jika `Y = [Pc, bx, by, bh, bw, c1, c2, c3]`, maka untuk menggunakan dua anchor box menjadi seperti ini:
  - `Y = [Pc, bx, by, bh, bw, c1, c2, c3, Pc, bx, by, bh, bw, c1, c2, c3]` — kita cukup mengulang vektor `Y` untuk satu anchor.
  - Dua anchor box yang Anda pilih harus memiliki bentuk yang telah ditentukan sebelumnya:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//28.png)
- Sebelumnya, setiap objek pada gambar pelatihan ditetapkan ke sel grid yang memuat titik tengah objek tersebut.
- Dengan dua anchor box, setiap objek pada gambar pelatihan ditetapkan ke sel grid yang memuat titik tengah objek tersebut **dan** ke anchor box pada sel grid tersebut yang memiliki <u>IoU tertinggi</u>. Anda harus memeriksa kotak objek Anda paling mirip dengan bentuk anchor box yang mana.
- Contoh data:

  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//29.png)
  - Di mana mobil lebih dekat bentuknya dengan anchor 2 daripada anchor 1.
- Anda bisa memiliki dua atau lebih anchor box, tetapi Anda harus menentukan bentuknya terlebih dahulu.
  - Bagaimana cara memilih anchor box? Orang biasanya memilihnya secara manual, mungkin lima atau sepuluh bentuk anchor box yang mencakup berbagai variasi rasio bentuk untuk jenis objek yang sering Anda deteksi.
  - Anda juga dapat menggunakan algoritma k-means pada dataset Anda untuk menentukannya.
- Anchor box memungkinkan algoritma Anda untuk berspesialisasi, yang dalam kasus kita berarti lebih mudah mendeteksi objek/gambar yang lebih lebar atau yang lebih tinggi.

### Algoritma YOLO

- YOLO adalah model deteksi objek *state-of-the-art* yang cepat dan akurat.

- Mari kita rangkum dan perkenalkan keseluruhan algoritma YOLO menggunakan sebuah contoh.

- Misalkan kita perlu melakukan deteksi objek untuk sistem kemudi otonom kita. Sistem ini perlu mengidentifikasi tiga kelas:

  1. Pejalan kaki / *Pedestrian* (berjalan di permukaan jalan).
  2. Mobil (*Car*).
  3. Sepeda motor (*Motorcycle*).

- Kita memutuskan untuk memilih dua anchor box: satu yang lebih tinggi (*tall*) dan satu yang lebih lebar (*wide*).

  - Seperti yang telah disebutkan, dalam praktiknya digunakan lima atau lebih anchor box yang dibuat manual atau dihasilkan menggunakan k-means.

- Bentuk `Y` berlabel kita akan menjadi `[Ny, HeightOfGrid, WidthOfGrid, 16]`, di mana `Ny` adalah jumlah instance/contoh dan setiap baris (berukuran 16) adalah sebagai berikut:

  - `[Pc, bx, by, bh, bw, c1, c2, c3, Pc, bx, by, bh, bw, c1, c2, c3]`

- Dataset Anda bisa berupa gambar dengan beberapa label dan kotak persegi panjang untuk masing-masing label; kita harus mengolah dataset tersebut dan menyusun bentuk serta nilai `Y` seperti yang telah kita sepakati.

  - Sebuah contoh:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//30.png)
  - Pertama kita menginisialisasi semuanya dengan nol dan `?`, lalu untuk setiap label dan kotak persegi panjangnya, pilih sel grid terdekat, kemudian isi bentuk kotaknya dan pilih anchor terbaik berdasarkan IoU. Dengan demikian, bentuk `Y` untuk satu gambar adalah `[HeightOfGrid, WidthOfGrid, 16]`.

- Latih gambar-gambar berlabel tersebut pada sebuah ConvNet. Anda akan menerima output berbentuk `[HeightOfGrid, WidthOfGrid, 16]` untuk kasus kita.

- Untuk membuat prediksi, jalankan ConvNet pada sebuah gambar dan jalankan algoritma Non-max Suppression untuk setiap kelas yang Anda miliki—dalam kasus kita ada 3 kelas.

  - Anda akan mendapatkan sesuatu seperti ini:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//31.png)
    - Jumlah total kotak yang dihasilkan adalah `grid_width * grid_height * no_of_anchors = 3 x 3 x 2`.
  - Dengan membuang prediksi berprobabilitas rendah, Anda akan mendapatkan:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//32.png)
  - Lalu ambil probabilitas terbaik diikuti penyaringan IoU:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//33.png)

- YOLO kurang baik dalam mendeteksi objek yang berukuran sangat kecil.

- [YOLO9000 Better, faster, stronger](https://arxiv.org/abs/1612.08242)

  - Ringkasan arsitektur:

  - ```
    ________________________________________________________________________________________
    Layer (type)                     Output Shape          Param #     Connected to                
    ========================================================================================
    input_1 (InputLayer)             (None, 608, 608, 3)   0                                 
    ________________________________________________________________________________________
    conv2d_1 (Conv2D)                (None, 608, 608, 32)  864         input_1[0][0]         
    ________________________________________________________________________________________
    batch_normalization_1 (BatchNorm (None, 608, 608, 32)  128         conv2d_1[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_1 (LeakyReLU)        (None, 608, 608, 32)  0     batch_normalization_1[0][0] 
    ________________________________________________________________________________________
    max_pooling2d_1 (MaxPooling2D)   (None, 304, 304, 32)  0           leaky_re_lu_1[0][0]   
    ________________________________________________________________________________________
    conv2d_2 (Conv2D)                (None, 304, 304, 64)  18432       max_pooling2d_1[0][0] 
    ________________________________________________________________________________________
    batch_normalization_2 (BatchNorm (None, 304, 304, 64)  256         conv2d_2[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_2 (LeakyReLU)        (None, 304, 304, 64)  0     batch_normalization_2[0][0] 
    _______________________________________________________________________________________
    max_pooling2d_2 (MaxPooling2D)   (None, 152, 152, 64)  0           leaky_re_lu_2[0][0]   
    ________________________________________________________________________________________
    conv2d_3 (Conv2D)                (None, 152, 152, 128) 73728       max_pooling2d_2[0][0] 
    ________________________________________________________________________________________
    batch_normalization_3 (BatchNorm (None, 152, 152, 128) 512         conv2d_3[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_3 (LeakyReLU)        (None, 152, 152, 128) 0     batch_normalization_3[0][0] 
    ________________________________________________________________________________________
    conv2d_4 (Conv2D)                (None, 152, 152, 64)  8192        leaky_re_lu_3[0][0]   
    ________________________________________________________________________________________
    batch_normalization_4 (BatchNorm (None, 152, 152, 64)  256         conv2d_4[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_4 (LeakyReLU)        (None, 152, 152, 64)  0     batch_normalization_4[0][0] 
    ________________________________________________________________________________________
    conv2d_5 (Conv2D)                (None, 152, 152, 128) 73728       leaky_re_lu_4[0][0]   
    ________________________________________________________________________________________
    batch_normalization_5 (BatchNorm (None, 152, 152, 128) 512         conv2d_5[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_5 (LeakyReLU)        (None, 152, 152, 128) 0     batch_normalization_5[0][0] 
    ________________________________________________________________________________________
    max_pooling2d_3 (MaxPooling2D)   (None, 76, 76, 128)   0           leaky_re_lu_5[0][0]   
    ________________________________________________________________________________________
    conv2d_6 (Conv2D)                (None, 76, 76, 256)   294912      max_pooling2d_3[0][0] 
    _______________________________________________________________________________________
    batch_normalization_6 (BatchNorm (None, 76, 76, 256)   1024        conv2d_6[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_6 (LeakyReLU)        (None, 76, 76, 256)   0     batch_normalization_6[0][0] 
    _______________________________________________________________________________________
    conv2d_7 (Conv2D)                (None, 76, 76, 128)   32768       leaky_re_lu_6[0][0]   
    ________________________________________________________________________________________
    batch_normalization_7 (BatchNorm (None, 76, 76, 128)   512         conv2d_7[0][0]       
    _______________________________________________________________________________________
    leaky_re_lu_7 (LeakyReLU)        (None, 76, 76, 128)   0     batch_normalization_7[0][0] 
    ________________________________________________________________________________________
    conv2d_8 (Conv2D)                (None, 76, 76, 256)   294912      leaky_re_lu_7[0][0]   
    ________________________________________________________________________________________
    batch_normalization_8 (BatchNorm (None, 76, 76, 256)   1024        conv2d_8[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_8 (LeakyReLU)        (None, 76, 76, 256)   0     batch_normalization_8[0][0] 
    ________________________________________________________________________________________
    max_pooling2d_4 (MaxPooling2D)   (None, 38, 38, 256)   0           leaky_re_lu_8[0][0]   
    ________________________________________________________________________________________
    conv2d_9 (Conv2D)                (None, 38, 38, 512)   1179648     max_pooling2d_4[0][0] 
    ________________________________________________________________________________________
    batch_normalization_9 (BatchNorm (None, 38, 38, 512)   2048        conv2d_9[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_9 (LeakyReLU)        (None, 38, 38, 512)   0     batch_normalization_9[0][0] 
    ________________________________________________________________________________________
    conv2d_10 (Conv2D)               (None, 38, 38, 256)   131072      leaky_re_lu_9[0][0]   
    ________________________________________________________________________________________
    batch_normalization_10 (BatchNor (None, 38, 38, 256)   1024        conv2d_10[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_10 (LeakyReLU)       (None, 38, 38, 256)   0    batch_normalization_10[0][0]
    ________________________________________________________________________________________
    conv2d_11 (Conv2D)               (None, 38, 38, 512)   1179648    leaky_re_lu_10[0][0]   
    ________________________________________________________________________________________
    batch_normalization_11 (BatchNor (None, 38, 38, 512)   2048        conv2d_11[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_11 (LeakyReLU)       (None, 38, 38, 512)   0    batch_normalization_11[0][0]
    _______________________________________________________________________________________
    conv2d_12 (Conv2D)               (None, 38, 38, 256)   131072      leaky_re_lu_11[0][0] 
    ________________________________________________________________________________________
    batch_normalization_12 (BatchNor (None, 38, 38, 256)   1024        conv2d_12[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_12 (LeakyReLU)       (None, 38, 38, 256)   0   batch_normalization_12[0][0]
    ________________________________________________________________________________________
    conv2d_13 (Conv2D)               (None, 38, 38, 512)   1179648     leaky_re_lu_12[0][0] 
    ________________________________________________________________________________________
    batch_normalization_13 (BatchNor (None, 38, 38, 512)   2048        conv2d_13[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_13 (LeakyReLU)       (None, 38, 38, 512)   0    batch_normalization_13[0][0]
    ________________________________________________________________________________________
    max_pooling2d_5 (MaxPooling2D)   (None, 19, 19, 512)   0           leaky_re_lu_13[0][0] 
    _______________________________________________________________________________________
    conv2d_14 (Conv2D)               (None, 19, 19, 1024)  4718592     max_pooling2d_5[0][0] 
    ________________________________________________________________________________________
    batch_normalization_14 (BatchNor (None, 19, 19, 1024)  4096        conv2d_14[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_14 (LeakyReLU)       (None, 19, 19, 1024)  0    batch_normalization_14[0][0]
    ________________________________________________________________________________________
    conv2d_15 (Conv2D)               (None, 19, 19, 512)   524288      leaky_re_lu_14[0][0] 
    ________________________________________________________________________________________
    batch_normalization_15 (BatchNor (None, 19, 19, 512)   2048        conv2d_15[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_15 (LeakyReLU)       (None, 19, 19, 512)   0    batch_normalization_15[0][0]
    ________________________________________________________________________________________
    conv2d_16 (Conv2D)               (None, 19, 19, 1024)  4718592     leaky_re_lu_15[0][0] 
    ________________________________________________________________________________________
    batch_normalization_16 (BatchNor (None, 19, 19, 1024)  4096        conv2d_16[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_16 (LeakyReLU)       (None, 19, 19, 1024)  0    batch_normalization_16[0][0]
    ________________________________________________________________________________________
    conv2d_17 (Conv2D)               (None, 19, 19, 512)   524288      leaky_re_lu_16[0][0] 
    ________________________________________________________________________________________
    batch_normalization_17 (BatchNor (None, 19, 19, 512)   2048        conv2d_17[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_17 (LeakyReLU)       (None, 19, 19, 512)   0    batch_normalization_17[0][0]
    _______________________________________________________________________________________
    conv2d_18 (Conv2D)               (None, 19, 19, 1024)  4718592     leaky_re_lu_17[0][0] 
    ________________________________________________________________________________________
    batch_normalization_18 (BatchNor (None, 19, 19, 1024)  4096        conv2d_18[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_18 (LeakyReLU)       (None, 19, 19, 1024)  0    batch_normalization_18[0][0]
    ________________________________________________________________________________________
    conv2d_19 (Conv2D)               (None, 19, 19, 1024)  9437184     leaky_re_lu_18[0][0] 
    ________________________________________________________________________________________
    batch_normalization_19 (BatchNor (None, 19, 19, 1024)  4096        conv2d_19[0][0]       
    ________________________________________________________________________________________
    conv2d_21 (Conv2D)               (None, 38, 38, 64)    32768       leaky_re_lu_13[0][0]
    ________________________________________________________________________________________
    leaky_re_lu_19 (LeakyReLU)       (None, 19, 19, 1024)  0    batch_normalization_19[0][0]
    ________________________________________________________________________________________
    batch_normalization_21 (BatchNor (None, 38, 38, 64)    256         conv2d_21[0][0]       
    ________________________________________________________________________________________
    conv2d_20 (Conv2D)               (None, 19, 19, 1024)  9437184     leaky_re_lu_19[0][0]
    ________________________________________________________________________________________
    leaky_re_lu_21 (LeakyReLU)       (None, 38, 38, 64)    0    batch_normalization_21[0][0]
    ________________________________________________________________________________________
    batch_normalization_20 (BatchNor (None, 19, 19, 1024)  4096        conv2d_20[0][0]       
    ________________________________________________________________________________________
    space_to_depth_x2 (Lambda)       (None, 19, 19, 256)   0           leaky_re_lu_21[0][0] 
    ________________________________________________________________________________________
    leaky_re_lu_20 (LeakyReLU)       (None, 19, 19, 1024)  0    batch_normalization_20[0][0]
    ________________________________________________________________________________________
    concatenate_1 (Concatenate)      (None, 19, 19, 1280)  0         space_to_depth_x2[0][0] 
                                                                      leaky_re_lu_20[0][0] 
    ________________________________________________________________________________________
    conv2d_22 (Conv2D)               (None, 19, 19, 1024)  11796480    concatenate_1[0][0]   
    ________________________________________________________________________________________
    batch_normalization_22 (BatchNor (None, 19, 19, 1024)  4096        conv2d_22[0][0]       
    ________________________________________________________________________________________
    leaky_re_lu_22 (LeakyReLU)       (None, 19, 19, 1024)  0    batch_normalization_22[0][0]
    ________________________________________________________________________________________
    conv2d_23 (Conv2D)               (None, 19, 19, 425)   435625      leaky_re_lu_22[0][0] 
    ===============================================================================================
    Total params: 50,983,561
    Trainable params: 50,962,889
    Non-trainable params: 20,672
    _______________________________________________________________________________________________
    ```

- Anda dapat menemukan implementasi YOLO di sini:

  - https://github.com/allanzelener/YAD2K
  - https://github.com/thtrieu/darkflow
  - https://pjreddie.com/darknet/yolo/

### Region Proposals (R-CNN)

- R-CNN adalah algoritma lain yang juga melakukan deteksi objek.

- YOLO menyatakan bahwa dirinya lebih cepat:

  - > Model kami memiliki beberapa keunggulan dibandingkan sistem berbasis classifier. Model melihat keseluruhan gambar pada saat pengujian sehingga prediksinya didasarkan pada konteks global dalam gambar. Model juga membuat prediksi dengan satu kali evaluasi jaringan, tidak seperti sistem seperti R-CNN yang membutuhkan ribuan evaluasi untuk satu gambar. Hal ini membuatnya sangat cepat, lebih dari 1000x lebih cepat dari R-CNN dan 100x lebih cepat dari Fast R-CNN. Lihat makalah kami untuk detail lebih lanjut mengenai keseluruhan sistem.

- Namun salah satu kekurangan YOLO adalah ia memproses banyak area di mana tidak ada objek yang hadir.

- **R-CNN** adalah singkatan dari *Regions with ConvNets*.

- R-CNN mencoba memilih beberapa jendela (*windows*) terlebih dahulu dan menjalankan ConvNet (classifier Anda) pada jendela-jendela tersebut.

- Algoritma yang digunakan R-CNN untuk memilih jendela disebut algoritma segmentasi (*segmentation algorithm*). Outputnya tampak seperti ini:

  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//34.png)

- Jika misalnya algoritma segmentasi menghasilkan 2000 *blob* (wilayah kandidat), maka kita menjalankan classifier/CNN kita pada ke-2000 blob tersebut.

- Ada banyak penelitian terkait R-CNN yang berusaha membuatnya lebih cepat:

  - R-CNN:
    - Mengusulkan wilayah (*propose regions*). Mengklasifikasikan wilayah yang diusulkan satu per satu. Menghasilkan label + bounding box.
    - Kelemahannya adalah prosesnya lambat.
    - [[Girshik et. al, 2013. Rich feature hierarchies for accurate object detection and semantic segmentation]](https://arxiv.org/abs/1311.2524)
  - Fast R-CNN:
    - Mengusulkan wilayah. Menggunakan implementasi convolution dari sliding windows untuk mengklasifikasikan semua wilayah yang diusulkan sekaligus.
    - [[Girshik, 2015. Fast R-CNN]](https://arxiv.org/abs/1504.08083)
  - Faster R-CNN:
    - Menggunakan convolutional network untuk mengusulkan wilayah (*Region Proposal Network*).
    - [[Ren et. al, 2016. Faster R-CNN: Towards real-time object detection with region proposal networks]](https://arxiv.org/abs/1506.01497)
  - Mask R-CNN:
    - https://arxiv.org/abs/1703.06870

- Sebagian besar implementasi Faster R-CNN masih lebih lambat daripada YOLO.

- Andrew Ng berpendapat bahwa ide di balik YOLO lebih baik daripada R-CNN karena Anda dapat melakukan semuanya dalam satu langkah sekaligus, alih-alih dua tahap terpisah.

- Algoritma lain yang menggunakan pendekatan *one-shot* untuk menghasilkan output meliputi **SSD** dan **MultiBox**.

  - [[Wei Liu, et. al 2015 SSD: Single Shot MultiBox Detector]](https://arxiv.org/abs/1512.02325)

- **R-FCN** mirip dengan Faster R-CNN tetapi lebih efisien.

  - [[Jifeng Dai, et. al 2016 R-FCN: Object Detection via Region-based Fully Convolutional Networks ]](https://arxiv.org/abs/1605.06409)

## Aplikasi Khusus: Pengenalan Wajah & Neural Style Transfer

> Temukan bagaimana CNN dapat diterapkan ke berbagai bidang, termasuk pembuatan karya seni dan pengenalan wajah. Implementasikan algoritma Anda sendiri untuk menghasilkan karya seni dan mengenali wajah!

### Pengenalan Wajah (Face Recognition)

#### Apa itu pengenalan wajah?

- Sistem pengenalan wajah mengidentifikasi wajah seseorang. Sistem ini dapat bekerja baik pada gambar maupun video.
- **<u>Liveness detection</u>** dalam sistem pengenalan wajah berbasis video mencegah jaringan mengenali wajah dari sebuah foto/gambar statis. Hal ini dapat dipelajari menggunakan *supervised deep learning* dengan dataset manusia hidup vs. non-manusia hidup serta *sequence learning*.
- Verifikasi wajah vs. pengenalan wajah (*Face verification vs. face recognition*):
  - Verifikasi (*Verification*):
    - Input: gambar, nama/ID. (1 : 1)
    - Output: apakah gambar input merupakan orang yang diklaim tersebut.
    - "Apakah ini orang yang diklaim?"
  - Pengenalan (*Recognition*):
    - Memiliki database berisi `K` orang.
    - Menerima sebuah gambar input.
    - Menghasilkan ID jika gambar tersebut cocok dengan salah satu dari `K` orang (atau tidak dikenali).
    - "Siapa orang ini?"
- Kita dapat menggunakan sistem verifikasi wajah untuk membangun sistem pengenalan wajah. Akurasi sistem verifikasi harus sangat tinggi (sekitar 99.9% atau lebih) agar dapat digunakan secara akurat di dalam sistem pengenalan, karena akurasi sistem pengenalan akan lebih rendah daripada sistem verifikasi jika diberikan `K` orang dalam database.

#### One-Shot Learning

- Salah satu tantangan dalam pengenalan wajah adalah menyelesaikan masalah *one-shot learning*.
- One-Shot Learning: Sebuah sistem pengenalan mampu mengenali seseorang hanya dengan belajar dari satu gambar saja.
- Secara historis, deep learning tidak bekerja dengan baik jika jumlah data sedikit.
- Sebagai gantinya, agar ini berhasil, kita mempelajari sebuah **similarity function** (fungsi kemiripan):
  - `d( img1, img2 )` = tingkat perbedaan antara dua gambar.
  - Kita menginginkan hasil `d` bernilai kecil jika kedua wajah berasal dari orang yang sama.
  - Kita menggunakan `tau` (`T`) sebagai ambang batas (*threshold*) untuk `d`:
    - Jika `d( img1, img2 ) <= T`, maka wajah tersebut adalah orang yang sama.
- Similarity function membantu kita menyelesaikan masalah one-shot learning, sekaligus membuat sistem robust terhadap input orang baru.

#### Siamese Network

- Kita akan mengimplementasikan similarity function menggunakan jenis NN yang disebut *Siamese Network*, di mana kita memasukkan beberapa input ke dua atau lebih jaringan yang memiliki arsitektur dan parameter yang sama persis.
- Arsitektur Siamese network adalah sebagai berikut:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//35.png)
  - Kita membuat 2 ConvNet identik yang menyandikan (*encode*) gambar input menjadi sebuah vektor. Pada gambar di atas, dimensi vektornya adalah `(128, )`.
  - Loss function-nya adalah `d(x1, x2) = || f(x1) - f(x2) ||^2`.
  - Jika `X1` dan `X2` adalah orang yang sama, kita ingin `d` bernilai kecil. Jika mereka adalah orang yang berbeda, kita ingin `d` bernilai besar.
  - [[Taigman et. al., 2014. DeepFace closing the gap to human level performance]](https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Taigman_DeepFace_Closing_the_2014_CVPR_paper.html)

#### Triplet Loss

- Triplet Loss adalah salah satu loss function yang dapat kita gunakan untuk melatih jarak kemiripan dalam Siamese network.
- Tujuan pembelajaran kita pada fungsi triplet loss adalah membandingkan jarak antara gambar **Anchor** dengan gambar **Positive** dan gambar **Negative**.
  - *Positive* berarti orang yang sama, sedangkan *negative* berarti orang yang berbeda.
- Nama *triplet* berasal dari fakta bahwa kita membandingkan tiga gambar sekaligus: anchor `A`, positive `P`, dan negative `N`.
- Secara formal kita menginginkan:
  - Jarak positive lebih kecil daripada jarak negative:
  - `||f(A) - f(P)||^2  <= ||f(A) - f(N)||^2`
  - Kemudian:
  - `||f(A) - f(P)||^2  - ||f(A) - f(N)||^2 <= 0`
  - Untuk memastikan NN tidak dengan mudah menghasilkan output nol semua:
  - `||f(A) - f(P)||^2  - ||f(A) - f(N)||^2 <= -alpha`
    - `alpha` adalah angka kecil, terkadang disebut *margin*.
  - Lalu:
  - `||f(A) - f(P)||^2  - ||f(A) - f(N)||^2 + alpha <= 0`
- Loss function final:
  - Diberikan 3 gambar `(A, P, N)`:
  - `L(A, P, N) = max (||f(A) - f(P)||^2  - ||f(A) - f(N)||^2 + alpha , 0)`
  - `J = Sum(L(A[i], P[i], N[i]) , i)` untuk semua triplet gambar.
- Anda membutuhkan beberapa gambar dari orang yang sama di dalam dataset Anda, lalu membentuk triplet dari dataset tersebut. Dataset harus cukup besar.
- Memilih triplet `A, P, N`:
  - Selama pelatihan, jika `A, P, N` dipilih secara acak (dengan syarat `A` dan `P` adalah orang yang sama serta `A` dan `N` berbeda), salah satu masalahnya adalah batasan ini terlalu mudah terpenuhi:
    - `d(A, P) + alpha <= d (A, N)`
    - Sehingga NN tidak banyak belajar.
  - Yang ingin kita lakukan adalah memilih triplet yang **sulit** (*hard*) untuk dilatih.
    - Jadi kita ingin memilih triplet di mana `d(A, P)` mendekati `d(A, N)` sehingga NN dipaksa belajar membedakannya agar `d(A, P) + alpha <= d(A, N)` terpenuhi.
    - Hal ini bisa dicapai misalnya dengan memilih pose yang mirip!
    - Baca detail selengkapnya di makalahnya.
- Detail lengkapnya ada di makalah [[Schroff et al.,2015, FaceNet: A unified embedding for face recognition and clustering]](https://arxiv.org/abs/1503.03832).
- Sistem pengenalan komersial dilatih pada dataset sangat besar seperti 10 hingga 100 juta gambar.
- Ada banyak model pretrained dan parameter yang tersedia secara online untuk pengenalan wajah.

#### Verifikasi Wajah dan Klasifikasi Biner

- Triplet loss adalah salah satu cara untuk mempelajari parameter ConvNet bagi pengenalan wajah; ada cara lain untuk mempelajari parameter ini sebagai masalah klasifikasi biner langsung.
- Mempelajari similarity function dengan cara lain:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//36.png)
  - Layer terakhirnya adalah layer sigmoid.
  - `Y' = wi * Sigmoid ( f(x(i)) - f(x(j)) ) + b` di mana pengurangannya menggunakan jarak Manhattan antara `f(x(i))` dan `f(x(j))`.
  - Ukuran kemiripan lainnya dapat berupa jarak Euclidean dan kemiripan Chi-square (*Ki square*).
  - NN di sini bersifat Siamese, artinya ConvNet atas dan bawah memiliki parameter yang sama.
- Makalah untuk metode ini: [[Taigman et. al., 2014. DeepFace closing the gap to human level performance]](https://www.cv-foundation.org/openaccess/content_cvpr_2014/html/Taigman_DeepFace_Closing_the_2014_CVPR_paper.html)
- Trik performa/deployment yang bagus:
  - Hitung terlebih dahulu (*pre-compute*) semua vektor embedding `f(x(j))` dari gambar-gambar yang digunakan sebagai pembanding di database.
  - Ketika ada gambar baru yang perlu dibandingkan, hitung vektor `f(x(i))`-nya lalu pasangkan dengan semua vektor yang sudah dihitung sebelumnya dan teruskan ke fungsi sigmoid.
- Versi ini bekerja sama baiknya dengan triplet loss function.
- Implementasi yang tersedia untuk pengenalan wajah menggunakan deep learning meliputi:
  - [Openface](https://cmusatyalab.github.io/openface/)
  - [FaceNet](https://github.com/davidsandberg/facenet)
  - [DeepFace](https://github.com/RiweiChen/DeepFace)

### Neural Style Transfer

#### Apa itu neural style transfer?

- Neural style transfer adalah salah satu aplikasi dari ConvNet.
- Neural style transfer mengambil sebuah gambar konten `C` (*content image*) dan sebuah gambar gaya `S` (*style image*), lalu menghasilkan gambar konten `G` (*generated image*) dengan gaya dari gambar gaya tersebut.
- ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//37.png)
- Untuk mengimplementasikannya, Anda perlu melihat fitur-fitur yang diekstrak oleh ConvNet pada layer-layer yang dangkal maupun yang dalam.
- Metode ini menggunakan convolutional network yang sudah dilatih sebelumnya seperti VGG, dan membangun di atasnya. Ide menggunakan jaringan yang dilatih pada tugas lain untuk diterapkan ke tugas baru disebut *transfer learning*.

#### Apa yang dipelajari oleh Deep ConvNet?

- Memvisualisasikan apa yang dipelajari oleh sebuah deep network:
  - Diberikan ConvNet mirip AlexNet seperti berikut:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//38.png)
  - Pilih satu unit pada layer `l`. Temukan sembilan potongan gambar (*image patches*) yang memaksimalkan aktivasi unit tersebut.
    - Perhatikan bahwa hidden unit pada layer pertama hanya melihat sebagian kecil dari input jaringan, sehingga jika diplot akan cocok dengan potongan gambar kecil pada layer-layer dangkal, sementara pada layer yang lebih dalam akan menangkap bagian gambar yang lebih besar.
  - Ulangi untuk unit dan layer lainnya.
  - Ternyata layer 1 mempelajari representasi tingkat rendah seperti warna dan tepi.
- Anda akan menemukan bahwa setiap layer mempelajari representasi yang semakin kompleks.
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//39.png)
- Layer pertama dibuat menggunakan bobot dari layer pertama. Gambar-gambar lainnya dihasilkan menggunakan *receptive field* pada gambar yang memicu aktivasi neuron menjadi maksimal.
- [[Zeiler and Fergus., 2013, Visualizing and understanding convolutional networks]](https://arxiv.org/abs/1311.2901)
- Penjelasan yang bagus tentang cara menghitung **receptive field** pada suatu layer:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//receptiveField.png)
  - Dari [A guide to receptive field arithmetic for Convolutional Neural Networks](https://medium.com/@nikasa1889/a-guide-to-receptive-field-arithmetic-for-convolutional-neural-networks-e0f514068807)

#### Cost Function

- Kita akan mendefinisikan sebuah cost function untuk gambar yang dihasilkan guna mengukur seberapa bagus hasilnya.
- Diberikan gambar konten `C`, gambar gaya `S`, dan gambar hasil generasi `G`:
  - `J(G) = alpha * J(C,G) + beta * J(S,G)`
  - `J(C, G)` mengukur seberapa mirip gambar yang dihasilkan dengan gambar Konten.
  - `J(S, G)` mengukur seberapa mirip gambar yang dihasilkan dengan gambar Gaya.
  - `alpha` dan `beta` adalah bobot relatif untuk masing-masing kemiripan dan keduanya merupakan hyperparameter.
- Menemukan gambar hasil generasi `G`:
  1. Inisialisasi `G` secara acak.
     - Misalnya `G`: `100 X 100 X 3`.
  2. Gunakan gradient descent untuk meminimalkan `J(G)`:
     - `G = G - dG` — Kita menghitung gradien gambar dan menggunakan gradient descent untuk meminimalkan cost function.
- Iterasinya tampak seperti gambar berikut:
  - Untuk menghasilkan gambar ini:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//40.png)
  - Anda akan melalui proses seperti ini:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//41.png)

#### Content Cost Function

- Pada bagian sebelumnya kita menunjukkan bahwa kita memerlukan cost function untuk gambar konten dan gambar gaya guna mengukur kemiripannya satu sama lain.
- Misalkan Anda menggunakan hidden layer `l` untuk menghitung content cost.
  - Jika kita memilih `l` yang terlalu kecil (seperti layer 1), kita akan memaksa jaringan menghasilkan output yang hampir identik piksel demi piksel dengan gambar konten asli.
  - Dalam praktiknya, `l` dipilih tidak terlalu dangkal dan tidak terlalu dalam, melainkan di bagian tengah jaringan.
- Gunakan ConvNet yang sudah dilatih sebelumnya (misalnya, jaringan VGG).
- Misalkan `a(c)[l]` dan `a(G)[l]` adalah aktivasi layer `l` pada masing-masing gambar.
- Jika `a(c)[l]` dan `a(G)[l]` mirip, maka keduanya akan memiliki konten yang sama:
  - `J(C, G) pada layer l = 1/2 || a(c)[l] - a(G)[l] ||^2`

#### Style Cost Function

- Makna dari ***style*** (gaya) sebuah gambar:
  - Misalkan Anda menggunakan aktivasi layer `l` untuk mengukur ***style***.
  - Definisikan style sebagai korelasi antara **aktivasi** di berbagai **channel**.
    - Artinya, diberikan aktivasi seperti ini:
      - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//42.png)
    - Seberapa besar korelasi antara channel oranye dengan channel kuning?
    - Berkorelasi berarti jika suatu nilai muncul pada channel tertentu, nilai tertentu akan muncul pula pada channel lainnya (saling bergantung).
    - Tidak berkorelasi berarti kemunculan nilai pada channel tertentu tidak menentukan munculnya nilai pada channel lainnya (tidak saling bergantung).
  - Korelasi tersebut memberi tahu Anda bagaimana komponen-komponen cenderung muncul bersamaan atau tidak muncul bersamaan dalam gambar yang sama.
- Korelasi antar-channel pada gambar gaya harus muncul juga pada channel gambar yang dihasilkan.
- Matriks Gaya (*Style matrix / Gram matrix*):
  - Misalkan `a(l)[i, j, k]` adalah aktivasi pada layer `l` dengan `(i=H, j=W, k=C)`.
  - Selain itu, `G(l)(s)` adalah matriks berukuran `nc(l) x nc(l)`.
    - Kita menyebut matriks ini sebagai *style matrix* atau *Gram matrix*.
    - Di dalam matriks ini, setiap sel memberi tahu seberapa besar korelasi antara satu channel dengan channel lainnya.
  - Untuk mengisi matriks ini, kita menggunakan persamaan berikut guna menghitung style matrix dari gambar gaya dan gambar hasil generasi:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//43.png)
    - Seperti yang terlihat, nilainya adalah penjumlahan dari perkalian setiap elemen dalam matriks tersebut.
- Untuk menghitung Gram matrix secara efisien:
  - Ubah bentuk (*reshape*) aktivasi dari `H X W X C` menjadi `HW X C`.
  - Namai aktivasi yang sudah diubah bentuknya sebagai `F`.
  - `G[l] = F * F.T`
- Akhirnya, cost function-nya menjadi sebagai berikut:
  - `J(S, G) pada layer l = (1 / (2 * H * W * C)) || G(l)(s) - G(l)(G) ||`
- Dan jika Anda menggunakannya dari beberapa layer sekaligus:
  - `J(S, G) = Sum (lambda[l] * J(S, G)[l], untuk semua layer)`
- Langkah-langkah yang perlu dilakukan jika Anda ingin membuat model TensorFlow untuk neural style transfer:
  1. Buat sebuah Interactive Session.
  2. Muat gambar konten (*content image*).
  3. Muat gambar gaya (*style image*).
  4. Inisialisasi secara acak gambar yang akan dihasilkan (`G`).
  5. Muat model VGG16.
  6. Bangun graf TensorFlow:
     - Jalankan gambar konten melalui model VGG16 dan hitung content cost.
     - Jalankan gambar gaya melalui model VGG16 dan hitung style cost.
     - Hitung total cost.
     - Definisikan optimizer dan learning rate.
  7. Inisialisasi graf TensorFlow dan jalankan untuk sejumlah besar iterasi, sambil memperbarui gambar yang dihasilkan pada setiap langkah.

#### Generalisasi 1D dan 3D

- Sejauh ini kita telah menggunakan ConvNet untuk gambar yang merupakan data 2D.
- ConvNet juga dapat bekerja pada data 1D dan 3D.
- Contoh convolution 1D:
  - Bentuk input `(14, 1)`
  - Menerapkan 16 filter dengan `F = 5`, `S = 1`
  - Bentuk output akan menjadi `10 X 16`
  - Menerapkan 32 filter dengan `F = 5`, `S = 1`
  - Bentuk output akan menjadi `6 X 32`
- Persamaan umum `(N - F)/S + 1` dapat diterapkan di sini, tetapi menghasilkan vektor alih-alih matriks 2D.
- Data 1D berasal dari banyak sumber seperti gelombang, suara, dan sinyal detak jantung (EKG).
- Pada sebagian besar aplikasi yang menggunakan data 1D, kita biasanya menggunakan Recurrent Neural Network (RNN).
- Data 3D juga tersedia di beberapa aplikasi seperti pemindaian CT scan:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/4-%20Convolutional%20Neural%20Networks/Images//44.png)
- Contoh convolution 3D:
  - Bentuk input `(14, 14, 14, 1)`
  - Menerapkan 16 filter dengan `F = 5`, `S = 1`
  - Bentuk output `(10, 10, 10, 16)`
  - Menerapkan 32 filter dengan `F = 5`, `S = 1`
  - Bentuk output akan menjadi `(6, 6, 6, 32)`

## Tambahan

### Keras

- Keras adalah API neural network tingkat tinggi (framework pemrograman) yang ditulis dalam bahasa Python dan mampu berjalan di atas beberapa framework tingkat lebih rendah termasuk TensorFlow, Theano, dan CNTK.
- Keras dikembangkan untuk memungkinkan para engineer deep learning membangun dan bereksperimen dengan berbagai model secara sangat cepat.
- Sebagaimana TensorFlow adalah framework tingkat lebih tinggi daripada Python, Keras adalah framework tingkat yang lebih tinggi lagi dan menyediakan abstraksi tambahan.
- Keras bekerja sangat baik untuk banyak model umum.
- Layer-layer di Keras:
  - Dense (Fully connected layers).
    - Fungsi linear diikuti oleh fungsi non-linear.
  - Convolutional layer.
  - Pooling layer.
  - Normalisation layer.
    - Layer batch normalization.
  - Flatten layer.
    - Meratakan matriks menjadi vektor.
  - Activation layer.
    - Berbagai aktivasi meliputi: `relu`, `tanh`, `sigmoid`, dan `softmax`.
- Untuk melatih dan menguji model di Keras, ada empat langkah:
  1. Membuat model (*Create*).
  2. Mengompilasi model (*Compile*) dengan memanggil `model.compile(optimizer = "...", loss = "...", metrics = ["accuracy"])`.
  3. Melatih model (*Fit/Train*) pada data latih dengan memanggil `model.fit(x = ..., y = ..., epochs = ..., batch_size = ...)`.
     - Anda juga dapat menambahkan validation set selama pelatihan.
  4. Menguji model (*Evaluate*) pada data uji dengan memanggil `model.evaluate(x = ..., y = ...)`.
- Ringkasan langkah di Keras: `Create -> Compile -> Fit/Train -> Evaluate/Test`.
- `Model.summary()` memberikan banyak informasi berguna mengenai model Anda, termasuk input, output, dan jumlah parameter di setiap layer.
- Untuk memilih backend Keras, Anda dapat membuka `$HOME/.keras/keras.json` dan mengubah file tersebut ke backend yang diinginkan seperti Theano atau TensorFlow atau backend lain yang Anda inginkan.
- Setelah membuat model, Anda dapat menjalankannya di dalam sesi TensorFlow tanpa kapabilitas kompilasi, pelatihan, dan pengujian Keras.
- Anda dapat menyimpan model Anda dengan `model_save` dan memuatnya kembali dengan `model_load`. Ini akan menyimpan seluruh model terlatih Anda ke disk beserta bobot-bobotnya yang sudah dilatih.
