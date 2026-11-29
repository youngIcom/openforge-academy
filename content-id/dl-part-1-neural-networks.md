# Bagian 1: Neural Networks dan Deep Learning

Ini adalah kursus pertama dari spesialisasi deep learning di [Coursera](https://www.coursera.org/specializations/deep-learning) yang diselenggarakan oleh [DeepLearning.ai](http://deeplearning.ai/). Kursus ini diajarkan oleh Andrew Ng.

# Koleksi Catatan Kursus Andrew NG
* [**Bagian 1: Neural Networks dan Deep Learning**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-1-neural-network-deep-learning.md)
* [**Bagian 2: Meningkatkan Deep Neural Networks: Hyperparameter Tuning, Regularization, dan Optimization**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-2-improving-deep-learning-network.md)
* [**Bagian 3: Menyusun Proyek Machine Learning**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-3-structuring-ml-projects.md)
* [**Bagian 4: Convolutional Neural Networks**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-4-convolutional-neural-network.md)
* **[Bagian 5: Sequence Models](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-5-sequence-models.md)**

## Daftar Isi

* [Bagian 1: Neural Networks dan Deep Learning](#bagian-1-neural-networks-dan-deep-learning)
   * [Daftar Isi](#daftar-isi)
   * [Ringkasan Kursus](#ringkasan-kursus)
   * [Pengenalan Deep Learning](#pengenalan-deep-learning)
      * [Apa itu Neural Network (NN)?](#apa-itu-neural-network-nn)
      * [Supervised Learning dengan Neural Networks](#supervised-learning-dengan-neural-networks)
      * [Mengapa Deep Learning Berkembang Pesat?](#mengapa-deep-learning-berkembang-pesat)
   * [Dasar-Dasar Neural Networks](#dasar-dasar-neural-networks)
      * [Binary Classification](#binary-classification)
      * [Logistic Regression](#logistic-regression)
      * [Cost Function pada Logistic Regression](#cost-function-pada-logistic-regression)
      * [Gradient Descent](#gradient-descent)
      * [Turunan (Derivatives)](#turunan-derivatives)
      * [Contoh Turunan Lainnya](#contoh-turunan-lainnya)
      * [Computation Graph](#computation-graph)
      * [Turunan dengan Computation Graph](#turunan-dengan-computation-graph)
      * [Logistic Regression Gradient Descent](#logistic-regression-gradient-descent)
      * [Gradient Descent pada m Contoh](#gradient-descent-pada-m-contoh)
      * [Vectorization](#vectorization)
      * [Memvektorkan Logistic Regression](#memvektorkan-logistic-regression)
      * [Catatan tentang Python dan NumPy](#catatan-tentang-python-dan-numpy)
      * [Catatan Umum](#catatan-umum)
   * [Shallow Neural Networks](#shallow-neural-networks)
      * [Ringkasan Neural Networks](#ringkasan-neural-networks)
      * [Representasi Neural Network](#representasi-neural-network)
      * [Menghitung Output Neural Network](#menghitung-output-neural-network)
      * [Vectorization pada Banyak Contoh](#vectorization-pada-banyak-contoh)
      * [Activation Functions](#activation-functions)
      * [Mengapa Membutuhkan Non-Linear Activation Functions?](#mengapa-membutuhkan-non-linear-activation-functions)
      * [Turunan dari Activation Functions](#turunan-dari-activation-functions)
      * [Gradient Descent untuk Neural Networks](#gradient-descent-untuk-neural-networks)
      * [Inisialisasi Acak (Random Initialization)](#inisialisasi-acak-random-initialization)
   * [Deep Neural Networks](#deep-neural-networks)
      * [Deep L-Layer Neural Network](#deep-l-layer-neural-network)
      * [Forward Propagation pada Deep Network](#forward-propagation-pada-deep-network)
      * [Memastikan Dimensi Matriks Tepat](#memastikan-dimensi-matriks-tepat)
      * [Mengapa Menggunakan Representasi Mendalam (Deep Representations)?](#mengapa-menggunakan-representasi-mendalam-deep-representations)
      * [Blok Penyusun Deep Neural Networks](#blok-penyusun-deep-neural-networks)
      * [Forward dan Backward Propagation](#forward-dan-backward-propagation)
      * [Parameters vs Hyperparameters](#parameters-vs-hyperparameters)
      * [Apa Hubungannya dengan Otak?](#apa-hubungannya-dengan-otak)
   * [Tambahan: Wawancara Ian Goodfellow](#tambahan-wawancara-ian-goodfellow)

## Ringkasan Kursus

Berikut adalah ringkasan kursus sebagaimana tercantum di [tautan kursus](https://www.coursera.org/learn/neural-networks-deep-learning):

> Jika Anda ingin menembus bidang AI mutakhir, kursus ini akan membantu Anda melakukannya. Insinyur deep learning sangat dibutuhkan, dan menguasai deep learning akan membuka berbagai peluang karier baru bagi Anda. Deep learning juga merupakan "kekuatan super" baru yang memungkinkan Anda membangun sistem AI yang beberapa tahun lalu belum mungkin dibuat.
>
> Dalam kursus ini, Anda akan mempelajari dasar-dasar deep learning. Setelah menyelesaikan kelas ini, Anda akan:
> - Memahami tren teknologi utama yang mendorong Deep Learning
> - Mampu membangun, melatih, dan menerapkan fully connected deep neural networks
> - Mengetahui cara mengimplementasikan neural networks yang efisien (tervektorisasi / vectorized)
> - Memahami parameter-parameter kunci dalam arsitektur sebuah neural network
>
> Kursus ini juga mengajarkan cara kerja Deep Learning yang sebenarnya, bukan sekadar penjelasan sekilas atau di permukaan saja. Jadi setelah menyelesaikannya, Anda akan mampu menerapkan deep learning pada aplikasi Anda sendiri. Jika Anda sedang mencari pekerjaan di bidang AI, setelah mengikuti kursus ini Anda juga akan mampu menjawab pertanyaan-pertanyaan wawancara dasar.



## Pengenalan Deep Learning

> Mampu menjelaskan tren utama yang mendorong kebangkitan deep learning, serta memahami di mana dan bagaimana deep learning diterapkan saat ini.

### Apa itu Neural Network (NN)?

- Satu neuron tunggal == linear regression
- Grafik NN sederhana:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//Others/01.jpg)
  - Gambar diambil dari [tutorialspoint.com](tutorialspoint.com)
- RELU merupakan singkatan dari rectified linear unit, yaitu activation function paling populer saat ini yang membuat deep NN dapat dilatih lebih cepat.
- Hidden layers memprediksi hubungan antar input secara otomatis; itulah keunggulan utama deep learning.
- Deep NN terdiri atas lebih banyak hidden layers (layer yang lebih dalam)
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//Others/02.png)
  - Gambar diambil dari [opennn.net](opennn.net)
- Setiap Input akan terhubung ke hidden layer dan NN akan menentukan koneksinya sendiri.
- Supervised learning berarti kita memiliki data (X,Y) dan kita perlu mencari fungsi yang memetakan X ke Y.

### Supervised Learning dengan Neural Networks

- Berbagai jenis neural networks untuk supervised learning meliputi:
  - CNN atau convolutional neural networks (Berguna dalam computer vision)
  - RNN atau Recurrent neural networks (Berguna dalam pengenalan suara atau NLP)
  - Standard NN (Berguna untuk data terstruktur)
  - Hybrid/custom NN atau gabungan dari berbagai jenis NN
- Data terstruktur (structured data) contohnya adalah basis data dan tabel.
- Data tidak terstruktur (unstructured data) contohnya adalah https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images/, video, audio, dan teks.
- Data terstruktur menghasilkan nilai ekonomi yang lebih besar karena perusahaan bergantung pada prediksi atas big data yang mereka miliki.

### Mengapa Deep Learning Berkembang Pesat?

- Deep learning berkembang pesat karena 3 alasan:
  1. Data:
     - Dari gambar ini kita dapat menyimpulkan:
       - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//11.png)
     - Untuk data berukuran kecil, performa NN bisa setara dengan Linear regression atau SVM (Support vector machine)
     - Untuk big data, NN kecil lebih baik daripada SVM
     - Untuk big data, NN besar lebih baik daripada NN sedang, dan NN sedang lebih baik daripada NN kecil.
     - Untungnya kita memiliki sangat banyak data karena dunia semakin banyak menggunakan perangkat komputasi
       - Perangkat seluler (Mobiles)
       - IOT (Internet of things)
  2. Komputasi:
     - GPU.
     - CPU yang bertenaga.
     - Komputasi terdistribusi (Distributed computing).
     - ASICs
  3. Algoritma:
     1. Munculnya algoritma-algoritma kreatif yang mengubah cara kerja NN.
        - Sebagai contoh, penggunaan fungsi RELU jauh lebih baik daripada fungsi SIGMOID dalam melatih NN karena membantu mengatasi masalah vanishing gradient.



## Dasar-Dasar Neural Networks

> Pelajari cara menyusun masalah machine learning dengan pola pikir neural network. Pelajari cara menggunakan vectorization untuk mempercepat model Anda.

### Binary Classification

- Bagian ini terutama membahas cara melakukan logistic regression untuk membuat binary classifier.
  - ![log](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//Others/03.png)
  - Gambar diambil dari [3.bp.blogspot.com](http://3.bp.blogspot.com)
- Ia membahas contoh untuk mengetahui apakah suatu gambar mengandung kucing atau tidak.
- Berikut beberapa notasi yang digunakan:
  - `M adalah jumlah training vectors`
  - `Nx adalah ukuran input vector`
  - `Ny adalah ukuran output vector`
  - `X(1) adalah input vector pertama`
  - `Y(1) adalah output vector pertama`
  - `X = [x(1) x(2).. x(M)]`
  - `Y = (y(1) y(2).. y(M))`
- Kita akan menggunakan Python dalam kursus ini.
- Di NumPy kita dapat membuat matriks dan melakukan operasi pada matriks tersebut dengan cepat dan andal.

### Logistic Regression

- Algoritma ini digunakan untuk algoritma klasifikasi 2 kelas.
- Persamaan:
  - Persamaan sederhana:	`y = wx + b`
  - Jika x berupa vektor: `y = w(transpose)x + b`
  - Jika kita ingin y berada di antara 0 dan 1 (probabilitas): `y = sigmoid(w(transpose)x + b)`
  - Pada beberapa notasi, bentuk ini mungkin digunakan: `y = sigmoid(w(transpose)x)`
    - Di mana `b` adalah `w0` dari `w` dan kita menambahkan `x0 = 1`. Namun kita tidak akan menggunakan notasi ini dalam kursus ini (Andrew mengatakan bahwa notasi pertama lebih baik).
- Dalam binary classification, `Y` harus bernilai antara `0` dan `1`.
- Pada persamaan terakhir, `w` adalah vektor berukuran `Nx` dan `b` adalah bilangan real.

### Cost Function pada Logistic Regression

- Loss function pertama yang mungkin terpikirkan adalah square root error: `L(y',y) = 1/2 (y' - y)^2`
  - Namun kita tidak akan menggunakan notasi ini karena menyebabkan masalah optimasi menjadi non-convex, yang berarti memiliki titik-titik optimum lokal.
- Ini adalah fungsi yang akan kita gunakan: `L(y',y) = - (y*log(y') + (1-y)*log(1-y'))`
- Untuk menjelaskan fungsi terakhir tersebut, mari kita lihat:
  - jika `y = 1` ==> `L(y',1) = -log(y')`  ==> kita ingin `y'` menjadi sebesar mungkin   ==> nilai terbesar `y'` adalah 1
  - jika `y = 0` ==> `L(y',0) = -log(1-y')` ==> kita ingin `1-y'` menjadi sebesar mungkin ==> `y'` harus sekecil mungkin karena nilainya hanya bisa berada hingga 1.
- Kemudian Cost function menjadi: `J(w,b) = (1/m) * Sum(L(y'[i],y[i]))`
- Loss function menghitung error untuk satu contoh pelatihan (training example); sedangkan cost function adalah rata-rata dari loss function di seluruh training set.

### Gradient Descent

- Kita ingin memprediksi `w` dan `b` yang meminimalkan cost function.
- Cost function kita bersifat convex.
- Pertama kita menginisialisasi `w` dan `b` ke 0,0 atau menginisialisasinya ke nilai acak pada fungsi convex, lalu mencoba memperbaiki nilainya hingga mencapai nilai minimum.
- Pada Logistic regression, orang-orang selalu menggunakan 0,0 alih-alih nilai acak.
- Algoritma gradient descent mengulang: `w = w - alpha * dw`
  di mana alpha adalah learning rate dan `dw` adalah turunan dari `w` (perubahan terhadap `w`).
  Turunan juga merupakan kemiringan (slope) dari `w`.
- Terlihat seperti algoritma greedy. Turunan memberi kita arah untuk memperbaiki parameter kita.


- Persamaan aktual yang akan kita implementasikan:
  - `w = w - alpha * d(J(w,b) / dw)`        (seberapa besar kemiringan fungsi pada arah w)
  - `b = b - alpha * d(J(w,b) / db)`        (seberapa besar kemiringan fungsi pada arah b)

### Turunan (Derivatives)

- Kita akan membahas sebagian kalkulus yang diperlukan.
- Anda tidak perlu menjadi ahli kalkulus untuk menguasai deep learning, tetapi Anda membutuhkan beberapa keterampilan darinya.
- Turunan dari garis linear adalah kemiringannya (slope).
  - mis. `f(a) = 3a`                    `d(f(a))/d(a) = 3`
  - jika `a = 2` maka `f(a) = 6`
  - jika kita menggeser `a` sedikit menjadi `a = 2.001` maka `f(a) = 6.003`, yang berarti kita mengalikan turunan (slope) dengan besar pergeseran lalu menambahkannya ke hasil sebelumnya.

### Contoh Turunan Lainnya

- `f(a) = a^2`  ==> `d(f(a))/d(a) = 2a`
  - `a = 2`  ==> `f(a) = 4`
  - `a = 2.0001` ==> `f(a) = 4.0004` kira-kira.
- `f(a) = a^3`  ==> `d(f(a))/d(a) = 3a^2`
- `f(a) = log(a)`  ==> `d(f(a))/d(a) = 1/a`
- Sebagai kesimpulan, Turunan adalah kemiringan (slope), dan kemiringan berbeda-beda pada titik yang berbeda dalam suatu fungsi; itulah sebabnya turunan berupa sebuah fungsi.

### Computation Graph

- Ini adalah grafik yang mengatur alur komputasi dari kiri ke kanan.
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//02.png)

### Turunan dengan Computation Graph

- Aturan rantai (chain rule) kalkulus menyatakan:
  Jika `x -> y -> z`          (x memengaruhi y dan y memengaruhi z)
  Maka `d(z)/d(x) = d(z)/d(y) * d(y)/d(x)`
- Video tersebut mengilustrasikan contoh yang besar.
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//03.png)
- Kita menghitung turunan pada grafik dari kanan ke kiri dan itu akan menjadi jauh lebih mudah.
- `dvar` berarti turunan dari variabel output akhir terhadap berbagai besaran perantara (intermediate quantities).

### Logistic Regression Gradient Descent

- Dalam video, ia membahas contoh turunan gradient descent untuk satu sampel dengan dua fitur `x1` dan `x2`.
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//04.png)

### Gradient Descent pada m Contoh

- Misalkan kita memiliki variabel-variabel berikut:

  ```
  	X1					Feature
  	X2                  Feature
  	W1                  Weight of the first feature.
  	W2                  Weight of the second feature.
  	B                   Logistic Regression parameter.
  	M                   Number of training examples
  	Y(i)				Expected output of i
  ```

- Jadi kita memiliki:
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//09.png)

- Kemudian dari kanan ke kiri kita akan menghitung turunan terhadap hasilnya:

  ```
  	d(a)  = d(l)/d(a) = -(y/a) + ((1-y)/(1-a))
  	d(z)  = d(l)/d(z) = a - y
  	d(W1) = X1 * d(z)
  	d(W2) = X2 * d(z)
  	d(B) = d(z)
  ```

- Dari uraian di atas, kita dapat menyimpulkan pseudocode logistic regression sebagai berikut:

  ```
  	J = 0; dw1 = 0; dw2 =0; db = 0;                 # Devs.
  	w1 = 0; w2 = 0; b=0;							# Weights
  	for i = 1 to m
  		# Forward pass
  		z(i) = W1*x1(i) + W2*x2(i) + b
  		a(i) = Sigmoid(z(i))
  		J += (Y(i)*log(a(i)) + (1-Y(i))*log(1-a(i)))
  		
  		# Backward pass
  		dz(i) = a(i) - Y(i)
  		dw1 += dz(i) * x1(i)
  		dw2 += dz(i) * x2(i)
  		db  += dz(i)
  	J /= m
  	dw1/= m
  	dw2/= m
  	db/= m
  	
  	# Gradient descent
  	w1 = w1 - alpa * dw1
  	w2 = w2 - alpa * dw2
  	b = b - alpa * db
  ```

- Kode di atas harus dijalankan selama beberapa iterasi untuk meminimalkan error.

- Jadi akan ada dua inner loop untuk mengimplementasikan logistic regression.

- Vectorization sangat penting dalam deep learning untuk mengurangi penggunaan loop. Pada kode terakhir di atas, kita dapat menjalankan seluruh loop dalam satu langkah menggunakan vectorization!

### Vectorization

- Deep learning bersinar ketika dataset berukuran besar. Namun, penggunaan for loop akan membuat Anda menunggu lama untuk mendapatkan hasil. Itulah mengapa kita membutuhkan vectorization untuk menghilangkan sebagian for loop kita.
- Fungsi (`dot`) pada pustaka NumPy menggunakan vectorization secara default.
- Vectorization dapat dilakukan di CPU maupun GPU melalui operasi SIMD. Namun prosesnya lebih cepat di GPU.
- Sedapat mungkin hindari penggunaan for loop.
- Sebagian besar metode pada pustaka NumPy merupakan versi yang sudah tervektorisasi.

### Memvektorkan Logistic Regression

- Kita akan mengimplementasikan Logistic Regression menggunakan satu for loop, lalu tanpa for loop sama sekali.
- Sebagai input, kita memiliki matriks `X` berukuran `[Nx, m]` dan matriks `Y` berukuran `[Ny, m]`.
- Kita kemudian akan menghitung `[z1,z2...zm] = W' * X + [b,b,...b]` secara sekaligus. Dalam Python, ini dapat ditulis sebagai:

    		Z = np.dot(W.T,X) + b    # Vectorization, then broadcasting, Z shape is (1, m)
    		A = 1 / 1 + np.exp(-Z)   # Vectorization, A shape is (1, m)

- Memvektorkan Output Gradient pada Logistic Regression:

   			dz = A - Y                  # Vectorization, dz shape is (1, m)
   			dw = np.dot(X, dz.T) / m    # Vectorization, dw shape is (Nx, 1)
   			db = dz.sum() / m           # Vectorization, db shape is (1, 1)

### Catatan tentang Python dan NumPy

- Di NumPy, `obj.sum(axis = 0)` menjumlahkan kolom, sedangkan `obj.sum(axis = 1)` menjumlahkan baris.
- Di NumPy, `obj.reshape(1,4)` mengubah bentuk (shape) matriks dengan melakukan broadcasting nilai-nilainya.
- Operasi reshape sangat murah secara komputasi, jadi gunakan di mana pun Anda ragu dengan perhitungan dimensi.
- Broadcasting bekerja ketika Anda melakukan operasi matriks dengan matriks yang dimensinya tidak cocok untuk operasi tersebut; dalam kasus ini NumPy secara otomatis menyesuaikan bentuknya agar siap dioperasikan dengan melakukan broadcasting nilai.
- Secara umum prinsip broadcasting: jika Anda memiliki matriks berukuran (m,n) dan Anda menambahkan(+), mengurangkan(-), mengalikan(*), atau membagi(/) dengan matriks berukuran (1,n), maka NumPy akan menyalinnya sebanyak m kali menjadi matriks (m,n). Hal yang sama berlaku jika Anda menggunakan operasi tersebut dengan matriks berukuran (m, 1), maka NumPy akan menyalinnya sebanyak n kali menjadi matriks (m, n). Kemudian menerapkan penjumlahan, pengurangan, perkalian, atau pembagian secara element-wise.
- Beberapa trik untuk menghilangkan berbagai bug aneh pada kode:
  - Jika Anda tidak menentukan bentuk sebuah vektor, vektor tersebut akan memiliki bentuk `(m,)` dan operasi transpose tidak akan bekerja. Anda harus me-reshape-nya menjadi `(m, 1)`
  - Usahakan untuk tidak menggunakan rank-one matrix di ANN
  - Jangan ragu menggunakan `assert(a.shape == (5,1))` untuk memeriksa apakah bentuk matriks Anda sesuai dengan yang diharapkan.
  - Jika Anda menemukan rank-one matrix, cobalah jalankan reshape pada matriks tersebut.
- Jupyter / IPython notebooks adalah pustaka yang sangat berguna di Python yang memudahkan integrasi kode dan dokumen secara bersamaan. Alat ini berjalan di browser dan tidak memerlukan IDE untuk dijalankan.
  
  - Untuk membuka Jupyter Notebook, buka command line dan jalankan: `jupyter-notebook`. Pastikan sudah terpasang agar dapat berjalan.
- Untuk menghitung turunan dari Sigmoid:

  ```
  	s = sigmoid(x)
  	ds = s * (1 - s)       # derivative  using calculus
  ```

- Untuk mengubah gambar berukuran `(width,height,depth)` menjadi sebuah vektor, gunakan kode ini:

  ```
  v = image.reshape(image.shape[0]*image.shape[1]*image.shape[2],1)  #reshapes the image.
  ```

- Gradient descent berkonvergensi lebih cepat setelah dilakukan normalisasi pada matriks input.

### Catatan Umum

- Langkah-langkah utama dalam membangun Neural Network adalah:
  - Menentukan struktur model (seperti jumlah input features dan output)
  - Menginisialisasi parameter model.
  - Melakukan loop:
    - Menghitung loss saat ini (forward propagation)
    - Menghitung gradient saat ini (backward propagation)
    - Memperbarui parameter (gradient descent)
- Pra-pemrosesan (preprocessing) dataset adalah hal yang penting.
- Melakukan tuning pada learning rate (yang merupakan salah satu contoh "hyperparameter") dapat membuat perbedaan besar pada algoritma.
- [kaggle.com](kaggle.com) adalah tempat yang bagus untuk mencari dataset dan kompetisi.
- [Pieter Abbeel](https://www2.eecs.berkeley.edu/Faculty/Homepages/abbeel.html) adalah salah satu peneliti terbaik di bidang deep reinforcement learning.


## Shallow Neural Networks

> Pelajari cara membangun neural network dengan satu hidden layer, menggunakan forward propagation dan backpropagation.

### Ringkasan Neural Networks

- Pada logistic regression kita memiliki:

  ```
  X1  \  
  X2   ==>  z = XW + B ==> a = Sigmoid(z) ==> l(a,Y)
  X3  /
  ```

- Pada neural networks dengan satu layer kita akan memiliki:

  ```
  X1  \  
  X2   =>  z1 = XW1 + B1 => a1 = Sigmoid(z1) => z2 = a1W2 + B2 => a2 = Sigmoid(z2) => l(a2,Y)
  X3  /
  ```


- `X` adalah input vector `(X1, X2, X3)`, dan `Y` adalah variabel output `(1x1)`
- NN adalah tumpukan dari objek-objek logistic regression.

### Representasi Neural Network

- Kita akan mendefinisikan neural network yang memiliki satu hidden layer.
- NN terdiri dari input layer, hidden layer, dan output layer.
- Hidden layer berarti kita tidak dapat melihat nilai layer tersebut secara langsung di dalam training set.
- `a0 = x` (input layer)
- `a1` akan merepresentasikan aktivasi dari hidden neurons.
- `a2` akan merepresentasikan output layer.
- Kita sedang membahas NN 2-layer. Input layer tidak ikut dihitung.

### Menghitung Output Neural Network

- Persamaan untuk Hidden layers:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//05.png)
- Berikut beberapa informasi mengenai gambar tersebut:
  - `noOfHiddenNeurons = 4`
  - `Nx = 3`
  - Bentuk (shape) variabel-variabelnya:
    - `W1` adalah matriks pada hidden layer pertama, memiliki shape `(noOfHiddenNeurons,nx)`
    - `b1` adalah matriks pada hidden layer pertama, memiliki shape `(noOfHiddenNeurons,1)`
    - `z1` adalah hasil persamaan `z1 = W1*X + b`, memiliki shape `(noOfHiddenNeurons,1)`
    - `a1` adalah hasil persamaan `a1 = sigmoid(z1)`, memiliki shape `(noOfHiddenNeurons,1)`
    - `W2` adalah matriks pada hidden layer kedua, memiliki shape `(1,noOfHiddenNeurons)`
    - `b2` adalah matriks pada hidden layer kedua, memiliki shape `(1,1)`
    - `z2` adalah hasil persamaan `z2 = W2*a1 + b`, memiliki shape `(1,1)`
    - `a2` adalah hasil persamaan `a2 = sigmoid(z2)`, memiliki shape `(1,1)`

### Vectorization pada Banyak Contoh

- Pseudocode untuk forward propagation pada NN 2-layer:

  ```
  for i = 1 to m
    z[1, i] = W1*x[i] + b1      # shape of z[1, i] is (noOfHiddenNeurons,1)
    a[1, i] = sigmoid(z[1, i])  # shape of a[1, i] is (noOfHiddenNeurons,1)
    z[2, i] = W2*a[1, i] + b2   # shape of z[2, i] is (1,1)
    a[2, i] = sigmoid(z[2, i])  # shape of a[2, i] is (1,1)
  ```

- Misalkan kita memiliki `X` dengan shape `(Nx,m)`. Maka pseudocode barunya adalah:

  ```
  Z1 = W1X + b1     # shape of Z1 (noOfHiddenNeurons,m)
  A1 = sigmoid(Z1)  # shape of A1 (noOfHiddenNeurons,m)
  Z2 = W2A1 + b2    # shape of Z2 is (1,m)
  A2 = sigmoid(Z2)  # shape of A2 is (1,m)
  ```

- Jika Anda perhatikan, `m` selalu menjadi jumlah kolom.
- Pada contoh terakhir kita dapat menyebut `X` = `A0`. Sehingga langkah sebelumnya dapat ditulis ulang menjadi:

  ```
  Z1 = W1A0 + b1    # shape of Z1 (noOfHiddenNeurons,m)
  A1 = sigmoid(Z1)  # shape of A1 (noOfHiddenNeurons,m)
  Z2 = W2A1 + b2    # shape of Z2 is (1,m)
  A2 = sigmoid(Z2)  # shape of A2 is (1,m)
  ```

### Activation Functions

- Sejauh ini kita menggunakan sigmoid, tetapi dalam beberapa kasus fungsi lain bisa jauh lebih baik.
- Sigmoid dapat menyebabkan masalah pada gradient descent di mana pembaruan (update) menjadi sangat lambat.
- Rentang activation function Sigmoid adalah [0,1]
  `A = 1 / (1 + np.exp(-z)) # Di mana z adalah matriks input`
- Rentang activation function Tanh adalah [-1,1]   (Versi tergeser dari fungsi sigmoid)
  - Di NumPy kita dapat mengimplementasikan Tanh menggunakan salah satu metode berikut:
    `A = (np.exp(z) - np.exp(-z)) / (np.exp(z) + np.exp(-z)) # Di mana z adalah matriks input`

    Atau
    `A = np.tanh(z)   # Di mana z adalah matriks input`
    
    ![image](https://user-images.githubusercontent.com/40623310/135577475-0b0fa892-4fb2-41f0-98bd-c382c8d46621.png)

- Ternyata activation function tanh biasanya bekerja lebih baik daripada sigmoid untuk hidden units karena rata-rata output-nya lebih dekat ke nol, sehingga memusatkan data dengan lebih baik untuk layer berikutnya.
- Kekurangan fungsi Sigmoid atau Tanh adalah jika input terlalu kecil atau terlalu besar, kemiringannya (slope) akan mendekati nol yang akan menyebabkan masalah gradient descent yang lambat.
- Salah satu activation function populer yang mengatasi gradient descent lambat adalah fungsi RELU.
  `RELU = max(0,z) # jadi jika z negatif kemiringannya 0 dan jika z positif kemiringannya tetap linear.`
- Jadi berikut aturan dasar dalam memilih activation functions: jika klasifikasi Anda berada di antara 0 dan 1, gunakan sigmoid pada aktivasi output dan gunakan RELU untuk yang lainnya.
- Perbedaan activation function Leaky RELU dengan RELU adalah jika input bernilai negatif, kemiringannya tetap ada meski sangat kecil. Cara kerjanya mirip RELU, tetapi kebanyakan orang menggunakan RELU.
  `Leaky_RELU = max(0.01z,z)  # angka 0.01 dapat menjadi parameter bagi algoritma Anda.`
- Dalam NN Anda akan menentukan banyak pilihan seperti:
  - Jumlah hidden layers.
  - Jumlah neuron di setiap hidden layer.
  - Learning rate.       (Parameter yang paling penting)
  - Activation functions.
  - Dan lainnya..
- Ternyata tidak ada panduan baku untuk hal tersebut. Anda sebaiknya mencoba berbagai activation functions, misalnya.

### Mengapa Membutuhkan Non-Linear Activation Functions?

- Jika kita menghapus activation function dari algoritma kita, itu dapat disebut linear activation function.
- Linear activation function akan menghasilkan aktivasi yang linear.
  - Berapa pun hidden layer yang Anda tambahkan, aktivasinya akan selalu linear seperti logistic regression (sehingga tidak berguna untuk banyak masalah yang kompleks)
- Anda mungkin menggunakan linear activation function di satu tempat — yaitu di output layer jika output-nya berupa bilangan real (masalah regresi). Namun dalam kasus ini pun, jika nilai output-nya non-negatif, Anda bisa menggunakan RELU sebagai gantinya.

### Turunan dari Activation Functions

- Turunan dari activation function Sigmoid:

  ```
  g(z) = 1 / (1 + np.exp(-z))
  g'(z) = (1 / (1 + np.exp(-z))) * (1 - (1 / (1 + np.exp(-z))))
  g'(z) = g(z) * (1 - g(z))
  ```

- Turunan dari activation function Tanh:

  ```
  g(z)  = (e^z - e^-z) / (e^z + e^-z)
  g'(z) = 1 - np.tanh(z)^2 = 1 - g(z)^2
  ```

- Turunan dari activation function RELU:

  ```
  g(z)  = np.maximum(0,z)
  g'(z) = { 0  if z < 0
            1  if z >= 0  }
  ```

- Turunan dari activation function leaky RELU:

  ```
  g(z)  = np.maximum(0.01 * z, z)
  g'(z) = { 0.01  if z < 0
            1     if z >= 0   }
  ```

### Gradient Descent untuk Neural Networks
- Pada bagian ini kita akan melihat backpropagation lengkap dari neural network (hanya persamaannya saja tanpa penjelasan).
- Algoritma gradient descent:
  - Parameter NN:
    - `n[0] = Nx`
    - `n[1] = NoOfHiddenNeurons`
    - `n[2] = NoOfOutputNeurons = 1`
    - Shape `W1` adalah `(n[1],n[0])`
    - Shape `b1` adalah `(n[1],1)`
    - Shape `W2` adalah `(n[2],n[1])`
    - Shape `b2` adalah `(n[2],1)`
  - Cost function `I =  I(W1, b1, W2, b2) = (1/m) * Sum(L(Y,A2))`
  - Kemudian Gradient descent:

    ```
    Repeat:
    		Compute predictions (y'[i], i = 0,...m)
    		Get derivatives: dW1, db1, dW2, db2
    		Update: W1 = W1 - LearningRate * dW1
    				b1 = b1 - LearningRate * db1
    				W2 = W2 - LearningRate * dW2
    				b2 = b2 - LearningRate * db2
    ```

- Forward propagation:

  ```
  Z1 = W1A0 + b1    # A0 is X
  A1 = g1(Z1)
  Z2 = W2A1 + b2
  A2 = Sigmoid(Z2)      # Sigmoid because the output is between 0 and 1
  ```

- Backpropagation (turunan):   
  ```
  dZ2 = A2 - Y      # derivative of cost function we used * derivative of the sigmoid function
  dW2 = (dZ2 * A1.T) / m
  db2 = Sum(dZ2) / m
  dZ1 = (W2.T * dZ2) * g'1(Z1)  # element wise product (*)
  dW1 = (dZ1 * A0.T) / m   # A0 = X
  db1 = Sum(dZ1) / m
  # Hint there are transposes with multiplication because to keep dimensions correct
  ```
- Bagaimana kita menurunkan 6 persamaan backpropagation tersebut:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//06.png)

### Inisialisasi Acak (Random Initialization)

- Pada logistic regression tidak penting untuk menginisialisasi weights secara acak, sedangkan pada NN kita harus menginisialisasinya secara acak.

- Jika kita menginisialisasi semua weights dengan nol pada NN, itu tidak akan bekerja (menginisialisasi bias dengan nol tidak masalah):
  - semua hidden units akan benar-benar identik (simetris) - menghitung fungsi yang persis sama
  - pada setiap iterasi gradient descent, semua hidden units akan selalu diperbarui secara sama

- Untuk mengatasinya, kita menginisialisasi nilai W dengan bilangan acak kecil:

  ```
  W1 = np.random.randn((2,2)) * 0.01    # 0.01 to make it small enough
  b1 = np.zeros((2,1))                  # its ok to have b as zero, it won't get us to the symmetry breaking problem
  ```

- Kita membutuhkan nilai yang kecil karena pada sigmoid (atau tanh), misalnya, jika weight terlalu besar maka bahkan sejak awal pelatihan Anda kemungkinan besar akan menghasilkan nilai Z yang sangat besar. Hal ini menyebabkan activation function tanh atau sigmoid Anda mengalami saturasi, sehingga memperlambat proses pembelajaran. Jika Anda tidak memiliki activation function sigmoid atau tanh di seluruh neural network Anda, hal ini tidak terlalu menjadi masalah.

- Konstanta 0.01 cukup baik untuk network dengan 1 hidden layer, tetapi jika NN-nya dalam (deep) angka ini dapat diubah namun tetap akan berupa angka yang kecil.

## Deep Neural Networks

> Memahami komputasi utama yang mendasari deep learning, menggunakannya untuk membangun dan melatih deep neural networks, serta menerapkannya pada computer vision.

### Deep L-Layer Neural Network

- Shallow NN adalah NN dengan satu atau dua layer.
- Deep NN adalah NN dengan tiga layer atau lebih.
- Kita akan menggunakan notasi `L` untuk menyatakan jumlah layer dalam suatu NN.
- `n[l]` adalah jumlah neuron pada layer tertentu `l`.
- `n[0]` menyatakan jumlah neuron pada input layer. `n[L]` menyatakan jumlah neuron pada output layer.
- `g[l]` adalah activation function.
- `a[l] = g[l](z[l])`
- `w[l]` adalah weights yang digunakan untuk `z[l]`
- `x = a[0]`, `a[l] = y'`
- Itulah notasi yang akan kita gunakan untuk deep neural network.
- Jadi kita memiliki:
  - Vektor `n` dengan shape `(1, NoOfLayers+1)`
  - Vektor `g` dengan shape `(1, NoOfLayers)`
  - Daftar `w` dengan berbagai shape berdasarkan jumlah neuron pada layer sebelumnya dan layer saat ini.
  - Daftar `b` dengan berbagai shape berdasarkan jumlah neuron pada layer saat ini.

### Forward Propagation pada Deep Network

- Aturan umum forward propagation untuk satu input:

  ```
  z[l] = W[l]a[l-1] + b[l]
  a[l] = g[l](a[l])
  ```

- Aturan umum forward propagation untuk `m` input:

  ```
  Z[l] = W[l]A[l-1] + B[l]
  A[l] = g[l](A[l])
  ```

- Kita tidak dapat menghitung forward propagation seluruh layer tanpa for loop, jadi penggunaan for loop di sini tidak masalah.
- Dimensi matriks sangatlah penting sehingga Anda perlu memahaminya dengan tepat.

### Memastikan Dimensi Matriks Tepat

- Cara terbaik untuk men-debug dimensi matriks Anda adalah dengan pensil dan kertas.
- Dimensi `W` adalah `(n[l],n[l-1])`. Dapat dipikirkan dari kanan ke kiri.
- Dimensi `b` adalah `(n[l],1)`
- `dw` memiliki shape yang sama dengan `W`, sedangkan `db` memiliki shape yang sama dengan `b`
- Dimensi `Z[l],` `A[l]`, `dZ[l]`, dan `dA[l]` adalah `(n[l],m)`

### Mengapa Menggunakan Representasi Mendalam (Deep Representations)?

- Mengapa deep NN bekerja dengan baik, kita akan membahas pertanyaan ini pada bagian ini.
- Deep NN membentuk hubungan antar data dari yang sederhana ke yang kompleks. Di setiap layer, ia mencoba membuat hubungan dengan layer sebelumnya. Contohnya:
  - 1) Aplikasi pengenalan wajah:
      - Gambar ==> Tepi (Edges) ==> Bagian wajah ==> Wajah ==> wajah yang diinginkan
  - 2) Aplikasi pengenalan audio:
      - Audio ==> Fitur suara tingkat rendah seperti (sss,bb) ==> Fonem ==> Kata ==> Kalimat
- Para peneliti neural network berpendapat bahwa deep neural networks "berpikir" seperti otak (sederhana ==> kompleks).
- Teori sirkuit dan deep learning:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//07.png)
- Saat memulai suatu aplikasi, jangan langsung memulai dengan puluhan hidden layers. Cobalah solusi paling sederhana terlebih dahulu (mis. Logistic Regression), lalu coba shallow neural network, dan seterusnya.

### Blok Penyusun Deep Neural Networks

- Forward dan back propagation untuk layer l:
  - ![Untitled](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//10.png)
- Blok-blok Deep NN:
  - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/1-%20Neural%20Networks%20and%20Deep%20Learning/Images//08.png)

### Forward dan Backward Propagation

- Pseudocode untuk forward propagation pada layer l:

  ```
  Input  A[l-1]
  Z[l] = W[l]A[l-1] + b[l]
  A[l] = g[l](Z[l])
  Output A[l], cache(Z[l])
  ```

- Pseudocode untuk back propagation pada layer l:

  ```
  Input da[l], Caches
  dZ[l] = dA[l] * g'[l](Z[l])
  dW[l] = (dZ[l]A[l-1].T) / m
  db[l] = sum(dZ[l])/m                # Dont forget axis=1, keepdims=True
  dA[l-1] = w[l].T * dZ[l]            # The multiplication here are a dot product.
  Output dA[l-1], dW[l], db[l]
  ```

- Jika kita menggunakan loss function kita, maka:

  ```
  dA[L] = (-(y/a) + ((1-y)/(1-a)))
  ```

### Parameters vs Hyperparameters

- Parameter utama dari NN adalah `W` dan `b`
- Hyperparameters (parameter yang mengendalikan algoritma) antara lain:
  - Learning rate.
  - Jumlah iterasi.
  - Jumlah hidden layers `L`.
  - Jumlah hidden units `n`.
  - Pilihan activation functions.
- Anda harus mencoba-coba sendiri nilai hyperparameters.
- Pada masa awal DL dan ML, learning rate sering disebut sebagai parameter, padahal sebenarnya (dan sekarang semua orang menyebutnya) adalah hyperparameter.
- Pada kursus berikutnya kita akan melihat cara mengoptimalkan hyperparameters.

### Apa Hubungannya dengan Otak?

- Analogi bahwa "itu seperti otak" telah menjadi penjelasan yang terlalu disederhanakan.
- Terdapat analogi yang sangat sederhana antara satu unit logistik tunggal dengan satu neuron tunggal di dalam otak.
- Tidak ada manusia saat ini yang benar-benar memahami cara kerja neuron otak manusia.
- Tidak ada manusia saat ini yang tahu persis berapa banyak neuron di dalam otak.
- Menurut pendapat Andrew, deep learning sangat baik dalam mempelajari fungsi yang sangat fleksibel dan kompleks untuk mempelajari pemetaan X ke Y, yaitu mempelajari pemetaan input-output (supervised learning).
- Bidang computer vision mengambil sedikit lebih banyak inspirasi dari otak manusia dibandingkan disiplin ilmu lain yang juga menerapkan deep learning.
- NN adalah representasi kecil dari cara kerja otak. Model yang paling mendekati otak manusia ada di bidang computer vision (CNN).

## Tambahan: Wawancara Ian Goodfellow

- Ian adalah salah satu peneliti deep learning paling terkemuka di dunia.
- Ian terutama bekerja pada generative models. Ia adalah pencipta GANs.
- Kita perlu menstabilkan GANs. GANs yang stabil dapat menjadi generative models terbaik.
- Ian menulis buku teks pertama tentang versi modern deep learning bersama Yoshua Bengio dan Aaron Courville.
- Ian pernah bekerja di [OpenAI.com](https://openai.com/) dan Google pada aplikasi ML dan NN.
- Ian berpesan kepada siapa pun yang ingin terjun ke bidang AI untuk mengambil gelar Ph.D. atau mengunggah kode Anda di GitHub dan perusahaan-perusahaan akan menemukan Anda.
- Ian berpendapat bahwa kita perlu mulai mengantisipasi masalah keamanan pada ML sejak sekarang dan memastikan bahwa algoritma-algoritma ini aman sejak awal, alih-alih mencoba menambalnya secara retroaktif bertahun-tahun kemudian.
