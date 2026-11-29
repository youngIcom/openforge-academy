# Bagian 2: Meningkatkan Deep Neural Networks (Hyperparameter Tuning, Regularisasi & Optimasi)

Ini adalah kursus kedua dari spesialisasi deep learning di [Coursera](https://www.coursera.org/specializations/deep-learning) yang dimoderatori oleh [DeepLearning.ai](http://deeplearning.ai/). Kursus ini diajarkan oleh Andrew Ng.

# Koleksi Catatan Kursus Andrew NG
* [**Bagian-1 Neural Networks dan Deep Learning**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-1-neural-network-deep-learning.md)
* [**Bagian 2 : Meningkatkan Deep Neural Networks: Hyperparameter tuning, Regularization dan Optimization**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-2-improving-deep-learning-network.md)
* [**Bagian-3: Menyusun Proyek Machine Learning**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-3-structuring-ml-projects.md)
* [**Bagian-4 : Convolutional Neural Networks**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-4-convolutional-neural-network.md)
* **[Bagian-5 : Sequence Models](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-5-sequence-models.md)**

## Daftar Isi

* [Bagian 2: Meningkatkan Deep Neural Networks (Hyperparameter Tuning, Regularisasi & Optimasi)](#bagian-2-meningkatkan-deep-neural-networks-hyperparameter-tuning-regularisasi--optimasi)
   * [Daftar Isi](#daftar-isi)
   * [Ringkasan Kursus](#ringkasan-kursus)
   * [Aspek Praktis Deep Learning](#aspek-praktis-deep-learning)
      * [Train / Dev / Test sets](#train--dev--test-sets)
      * [Bias / Variance](#bias--variance)
      * [Resep Dasar untuk Machine Learning](#resep-dasar-untuk-machine-learning)
      * [Regularization](#regularization)
      * [Mengapa regularization mengurangi overfitting?](#mengapa-regularization-mengurangi-overfitting)
      * [Dropout Regularization](#dropout-regularization)
      * [Memahami Dropout](#memahami-dropout)
      * [Metode regularization lainnya](#metode-regularization-lainnya)
      * [Menormalisasi input](#menormalisasi-input)
      * [Vanishing / Exploding gradients](#vanishing--exploding-gradients)
      * [Inisialisasi Bobot untuk Deep Networks](#inisialisasi-bobot-untuk-deep-networks)
      * [Aproksimasi numerik dari gradien](#aproksimasi-numerik-dari-gradien)
      * [Catatan implementasi gradient checking](#catatan-implementasi-gradient-checking)
      * [Ringkasan inisialisasi](#ringkasan-inisialisasi)
      * [Ringkasan regularization](#ringkasan-regularization)
   * [Algoritma Optimasi](#algoritma-optimasi)
      * [Mini-batch gradient descent](#mini-batch-gradient-descent)
      * [Memahami mini-batch gradient descent](#memahami-mini-batch-gradient-descent)
      * [Exponentially weighted averages](#exponentially-weighted-averages)
      * [Memahami exponentially weighted averages](#memahami-exponentially-weighted-averages)
      * [Koreksi bias pada exponentially weighted averages](#koreksi-bias-pada-exponentially-weighted-averages)
      * [Gradient descent dengan momentum](#gradient-descent-dengan-momentum)
      * [RMSprop](#rmsprop)
      * [Algoritma optimasi Adam](#algoritma-optimasi-adam)
      * [Learning rate decay](#learning-rate-decay)
      * [Masalah local optima](#masalah-local-optima)
   * [Hyperparameter Tuning, Batch Normalization dan Framework Pemrograman](#hyperparameter-tuning-batch-normalization-dan-framework-pemrograman)
      * [Proses tuning](#proses-tuning)
      * [Menggunakan skala yang tepat untuk memilih hyperparameter](#menggunakan-skala-yang-tepat-untuk-memilih-hyperparameter)
      * [Tuning hyperparameter dalam praktik: Pandas vs. Caviar](#tuning-hyperparameter-dalam-praktik-pandas-vs-caviar)
      * [Menormalisasi aktivasi dalam sebuah jaringan](#menormalisasi-aktivasi-dalam-sebuah-jaringan)
      * [Memasang Batch Normalization ke dalam neural network](#memasang-batch-normalization-ke-dalam-neural-network)
      * [Mengapa Batch normalization bekerja?](#mengapa-batch-normalization-bekerja)
      * [Batch normalization saat waktu pengujian (test time)](#batch-normalization-saat-waktu-pengujian-test-time)
      * [Softmax Regression](#softmax-regression)
      * [Melatih pengklasifikasi Softmax](#melatih-pengklasifikasi-softmax)
      * [Framework deep learning](#framework-deep-learning)
      * [TensorFlow](#tensorflow)
   * [Catatan Tambahan](#catatan-tambahan)

## Ringkasan Kursus

Berikut adalah ringkasan kursus seperti yang tertera pada [tautan kursus](https://www.coursera.org/learn/deep-neural-network):

> Kursus ini akan mengajarkan Anda "keajaiban" di balik cara membuat deep learning bekerja dengan baik. Alih-alih menganggap proses deep learning sebagai kotak hitam (*black box*), Anda akan memahami apa yang mendorong performa, dan mampu mendapatkan hasil yang baik secara lebih sistematis. Anda juga akan mempelajari TensorFlow.
>
> Setelah 3 minggu, Anda akan:
> - Memahami praktik terbaik industri dalam membangun aplikasi deep learning.
> - Mampu menggunakan berbagai "trik" umum pada neural network secara efektif, termasuk inisialisasi, L2 dan dropout regularization, Batch normalization, serta gradient checking.
> - Mampu mengimplementasikan dan menerapkan berbagai algoritma optimasi, seperti mini-batch gradient descent, Momentum, RMSprop, dan Adam, serta memeriksa konvergensinya.
> - Memahami praktik terbaik baru di era deep learning mengenai cara menyusun train/dev/test sets serta menganalisis bias/variance.
> - Mampu mengimplementasikan neural network menggunakan TensorFlow.
>
> Ini adalah kursus kedua dari Deep Learning Specialization.



## Aspek Praktis Deep Learning

### Train / Dev / Test sets

- Mustahil untuk mendapatkan semua hyperparameter dengan tepat pada aplikasi baru sejak percobaan pertama.
- Jadi idenya adalah Anda menjalani siklus: `Idea ==> Code ==> Experiment`.
- Anda harus melalui siklus ini berkali-kali untuk menemukan hyperparameter yang tepat.
- Data Anda akan dibagi menjadi tiga bagian:
  - Training set. (Harus menjadi set yang paling besar)
  - Hold-out cross validation set / Development atau "dev" set.
  - Testing set.
- Anda akan mencoba membangun model pada training set, lalu berusaha mengoptimalkan hyperparameter pada dev set semaksimal mungkin. Setelah model siap, barulah Anda menguji dan mengevaluasinya pada testing set.
- Jadi tren rasio pembagian data untuk model saat ini:
  - Jika ukuran dataset adalah 100 hingga 1.000.000 ==> 60/20/20
  - Jika ukuran dataset adalah 1.000.000 hingga tak terhingga (INF) ==> 98/1/1 atau 99.5/0.25/0.25
- Tren saat ini memberikan porsi terbesar kepada data pelatihan (training data).
- Pastikan dev set dan test set berasal dari distribusi yang sama.
  - Sebagai contoh, jika gambar kucing untuk training berasal dari web dan gambar dev/test berasal dari ponsel pengguna, distribusinya akan tidak cocok (*mismatch*). Lebih baik memastikan bahwa dev set dan test set berasal dari distribusi yang sama.
- Aturan dev set adalah menggunakannya untuk menguji beberapa model bagus yang telah Anda buat.
- Tidak masalah jika hanya memiliki dev set tanpa testing set. Namun banyak orang dalam kasus ini menyebut dev set tersebut sebagai test set. Terminologi yang lebih tepat adalah menyebutnya dev set karena digunakan selama tahap pengembangan (*development*).

### Bias / Variance

- Teknik Bias / Variance mudah dipelajari, tetapi sulit dikuasai.
- Berikut penjelasan mengenai Bias / Variance:
  - Jika model Anda mengalami underfitting (misalnya logistic regression pada data non-linear), maka model memiliki "high bias".
  - Jika model Anda mengalami overfitting, maka model memiliki "high variance".
  - Model Anda akan berada dalam kondisi baik jika Anda menyeimbangkan Bias / Variance.
  - Untuk penjelasan lebih lanjut:
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/2-%20Improving%20Deep%20Neural%20Networks/Images//01-_Bias_-_Variance.png)
- Ide lain untuk mengidentifikasi bias / variance jika Anda tidak memiliki mekanisme plotting 2D:
  - High variance (overfitting), misalnya:
    - Training error: 1%
    - Dev error: 11%
  - High bias (underfitting), misalnya:
    - Training error: 15%
    - Dev error: 14%
  - High bias (underfitting) && High variance (overfitting), misalnya:
    - Training error: 15%
    - Test error: 30%
  - Terbaik:
    - Training error: 0.5%
    - Test error: 1%
  - Asumsi-asumsi ini berasal dari anggapan bahwa manusia memiliki error 0%. Jika masalahnya tidak seperti itu, Anda perlu menggunakan human error sebagai baseline.

### Resep Dasar untuk Machine Learning

- Jika algoritma Anda memiliki high bias:
  - Coba perbesar NN Anda (jumlah hidden unit, jumlah layer).
  - Coba model berbeda yang lebih sesuai untuk data Anda.
  - Coba jalankan pelatihan lebih lama.
  - Gunakan algoritma optimasi yang berbeda (lebih canggih).
- Jika algoritma Anda memiliki high variance:
  - Tambah lebih banyak data.
  - Coba regularization.
  - Coba model berbeda yang lebih sesuai untuk data Anda.
- Anda sebaiknya mencoba dua poin di atas hingga mendapatkan low bias dan low variance.
- Pada masa sebelum era deep learning, terdapat istilah "Bias/variance tradeoff". Namun karena kini Anda memiliki lebih banyak opsi/alat untuk menyelesaikan masalah bias dan variance, penggunaan deep learning menjadi sangat membantu.
- Melatih neural network yang lebih besar tidak pernah merugikan.

### Regularization

- Menambahkan regularization ke NN akan membantu mengurangi variance (overfitting).
- L1 matrix norm:
  
  - `||W|| = Sum(|w[i,j]|)  # jumlah nilai absolut dari semua w`
- L2 matrix norm karena alasan matematika teknis yang khusus disebut juga Frobenius norm:
  - `||W||^2 = Sum(|w[i,j]|^2)	# jumlah kuadrat dari semua w`
  - Dapat juga dihitung sebagai `||W||^2 = W.T * W`
- Regularization untuk logistic regression:
  - Cost function normal yang ingin kita minimalkan adalah: `J(w,b) = (1/m) * Sum(L(y(i),y'(i)))`
  - Versi L2 regularization: `J(w,b) = (1/m) * Sum(L(y(i),y'(i))) + (lambda/2m) * Sum(|w[i]|^2)`
  - Versi L1 regularization: `J(w,b) = (1/m) * Sum(L(y(i),y'(i))) + (lambda/2m) * Sum(|w[i]|)`
  - Versi L1 regularization membuat banyak nilai `w` menjadi nol, sehingga ukuran model menjadi lebih kecil.
  - L2 regularization jauh lebih sering digunakan.
  - `lambda` di sini adalah parameter regularization (hyperparameter).
- Regularization untuk NN:
  - Cost function normal yang ingin kita minimalkan adalah:   
    `J(W1,b1...,WL,bL) = (1/m) * Sum(L(y(i),y'(i)))`

  - Versi L2 regularization:   
    `J(w,b) = (1/m) * Sum(L(y(i),y'(i))) + (lambda/2m) * Sum((||W[l]||^2)`

  - Kita menyusun matriks menjadi satu vektor `(mn,1)` lalu menerapkan `sqrt(w1^2 + w2^2.....)`

  - Untuk melakukan backpropagation (cara lama):   
    `dw[l] = (from back propagation)`

  - Cara baru:   
    `dw[l] = (from back propagation) + lambda/m * w[l]`

  - Jadi jika dimasukkan ke dalam langkah pembaruan bobot (weight update step):

    - ```
      w[l] = w[l] - learning_rate * dw[l]
           = w[l] - learning_rate * ((from back propagation) + lambda/m * w[l])
           = w[l] - (learning_rate*lambda/m) * w[l] - learning_rate * (from back propagation) 
           = (1 - (learning_rate*lambda)/m) * w[l] - learning_rate * (from back propagation)
      ```

  - Dalam praktiknya, hal ini memberi penalti pada bobot yang besar dan secara efektif membatasi kebebasan model Anda.

  - Suku baru `(1 - (learning_rate*lambda)/m) * w[l]` menyebabkan **bobot meluruh (weight decay)** secara proporsional terhadap ukurannya.


### Mengapa regularization mengurangi overfitting?

Berikut beberapa intuisinya:
  - Intuisi 1:
     - Jika `lambda` terlalu besar - banyak nilai `w` akan mendekati nol sehingga membuat NN menjadi lebih sederhana (Anda dapat membayangkannya berperilaku lebih mendekati logistic regression).
     - Jika `lambda` cukup tepat, ia hanya akan mengecilkan sebagian bobot yang membuat neural network mengalami overfitting.
  - Intuisi 2 (dengan fungsi aktivasi _tanh_):
     - Jika `lambda` terlalu besar, `w` akan bernilai kecil (mendekati nol) - sehingga akan menggunakan bagian linear dari fungsi aktivasi _tanh_, membuat kita beralih dari aktivasi non-linear menjadi _kira-kira_ linear yang menjadikan NN sebagai pengklasifikasi yang _kira-kira_ linear.
     - Jika `lambda` cukup tepat, ia hanya akan membuat sebagian aktivasi _tanh_ menjadi _kira-kira_ linear yang akan mencegah overfitting.
     

_**Tip implementasi**_: jika Anda mengimplementasikan gradient descent, salah satu langkah untuk men-debug gradient descent adalah memplot cost function `J` sebagai fungsi dari jumlah iterasi gradient descent, dan Anda ingin melihat bahwa cost function `J` menurun secara **monoton** setelah setiap iterasi gradient descent dengan regularization. Jika Anda memplot definisi lama dari `J` (tanpa regularization), Anda mungkin tidak melihatnya menurun secara monoton.


### Dropout Regularization

- Dalam sebagian besar kasus, Andrew Ng mengatakan bahwa ia menggunakan L2 regularization.
- Dropout regularization mengeliminasi beberapa neuron/bobot pada setiap iterasi berdasarkan suatu probabilitas.
- Teknik paling umum untuk mengimplementasikan dropout disebut "Inverted dropout".
- Kode untuk Inverted dropout:

  ```python
  keep_prob = 0.8   # 0 <= keep_prob <= 1
  l = 3  # this code is only for layer 3
  # the generated number that are less than 0.8 will be dropped. 80% stay, 20% dropped
  d3 = np.random.rand(a[l].shape[0], a[l].shape[1]) < keep_prob

  a3 = np.multiply(a3,d3)   # keep only the values in d3

  # increase a3 to not reduce the expected value of output
  # (ensures that the expected value of a3 remains the same) - to solve the scaling problem
  a3 = a3 / keep_prob       
  ```
- Vektor `d[l]` digunakan untuk forward propagation dan backpropagation dan bernilai sama untuk keduanya, tetapi berbeda untuk setiap iterasi (pass) atau contoh pelatihan.
- Pada saat test time kita tidak menggunakan dropout. Jika Anda menerapkan dropout pada test time, hal itu akan menambahkan noise pada prediksi.

### Memahami Dropout

- Pada video sebelumnya, intuisinya adalah dropout menonaktifkan unit-unit secara acak dalam jaringan Anda. Jadi seolah-olah pada setiap iterasi Anda bekerja dengan NN yang lebih kecil, dan penggunaan NN yang lebih kecil tampaknya memberikan efek regularisasi.
- Intuisi lain: jaringan tidak dapat bergantung pada satu fitur saja, sehingga harus menyebarkan bobot-bobotnya.
- Dapat ditunjukkan bahwa dropout memiliki efek yang mirip dengan L2 regularization.
- Dropout dapat memiliki nilai `keep_prob` yang berbeda untuk setiap layer.
- Dropout pada input layer harus mendekati 1 (atau 1 - tanpa dropout) karena Anda tidak ingin menghilangkan banyak fitur.
- Jika Anda lebih khawatir terhadap overfitting pada beberapa layer dibanding layer lainnya, Anda dapat menetapkan `keep_prob` yang lebih rendah untuk layer tertentu dibanding yang lain. Kekurangannya, hal ini menambah lebih banyak hyperparameter yang harus dicari menggunakan cross-validation. Alternatif lainnya adalah menerapkan dropout pada beberapa layer saja dan tidak pada layer lainnya, sehingga hanya memiliki satu hyperparameter yaitu satu nilai `keep_prob` untuk layer-layer yang menerapkan dropout.
- Banyak peneliti menggunakan dropout dalam Computer Vision (CV) karena ukuran input mereka sangat besar dan hampir tidak pernah memiliki data yang cukup, sehingga overfitting adalah masalah yang umum terjadi. Dan dropout adalah teknik regularization untuk mencegah overfitting.
- Salah satu kekurangan dropout adalah cost function `J` tidak terdefinisi dengan baik dan akan sulit untuk di-debug (memplot `J` terhadap iterasi).
  - Untuk mengatasinya, Anda perlu mematikan dropout, mengatur semua `keep_prob` ke 1, lalu menjalankan kode dan memastikan bahwa nilai `J` menurun secara monoton, kemudian mengaktifkan kembali dropout.

### Metode regularization lainnya

- **Data augmentation**:
  - Contohnya pada data computer vision:
    - Anda dapat membalik semua gambar secara horizontal; hal ini akan memberi Anda `m` contoh data tambahan.
    - Anda juga dapat menerapkan posisi dan rotasi acak pada gambar untuk mendapatkan lebih banyak data.
  - Contohnya pada OCR, Anda dapat memberikan rotasi acak dan distorsi pada angka/huruf.
  - Data baru yang diperoleh menggunakan teknik ini tidak sebagus data independen asli, tetapi tetap dapat digunakan sebagai teknik regularization.
- **Early stopping**:
  - Pada teknik ini kita memplot cost training set dan dev set secara bersamaan untuk setiap iterasi. Pada iterasi tertentu, cost dev set akan berhenti menurun dan mulai meningkat.
  - Kita akan memilih titik di mana error training set dan error dev set berada pada kondisi terbaik (training cost terendah dengan dev cost terendah).
  - Kita akan mengambil parameter pada titik tersebut sebagai parameter terbaik.
    - ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/2-%20Improving%20Deep%20Neural%20Networks/Images//02-_Early_stopping.png)
  - Andrew lebih memilih menggunakan L2 regularization daripada early stopping karena teknik ini mencoba meminimalkan cost function sekaligus menghindari overfitting secara bersamaan, yang bertentangan dengan pendekatan ortogonalisasi (akan dibahas lebih lanjut).
  - Namun keunggulannya adalah Anda tidak perlu mencari hyperparameter seperti pada pendekatan regularization lainnya (seperti `lambda` pada L2 regularization).
- **Model Ensembles**:
  - Algoritma:
    - Latih beberapa model secara independen.
    - Pada saat test time, rata-ratakan hasilnya.
  - Teknik ini dapat memberi Anda tambahan performa sebesar 2%.
  - Teknik ini mengurangi generalization error.
  - Anda dapat menggunakan beberapa snapshot dari NN Anda selama pelatihan, lalu menggabungkannya (*ensemble*) dan mengambil hasilnya.

### Menormalisasi input

- Jika Anda menormalisasi input Anda, proses pelatihan akan jauh lebih cepat.
- Normalisasi dilakukan melalui langkah-langkah berikut:
  1. Dapatkan rata-rata (mean) dari training set: `mean = (1/m) * sum(x(i))`
  2. Kurangkan mean dari setiap input: `X = X - mean`
     - Hal ini membuat input Anda berpusat di sekitar 0.
  3. Dapatkan varians (variance) dari training set: `variance = (1/m) * sum(x(i)^2)`
  4. Normalisasi varians: `X /= variance`
- Langkah-langkah ini harus diterapkan pada training, dev, dan testing sets (tetapi menggunakan mean dan variance dari training set).
- Mengapa harus menormalisasi?
  - Jika kita tidak menormalisasi input, cost function kita akan sangat dalam dan bentuknya tidak konsisten (memanjang/lonjong), sehingga proses optimasinya akan memakan waktu lama.
  - Namun jika kita menormalisasinya, hal sebaliknya akan terjadi. Bentuk cost function akan lebih konsisten (tampak lebih simetris seperti lingkaran pada contoh 2D) dan kita dapat menggunakan learning rate alpha yang lebih besar - optimasinya akan berjalan lebih cepat.

### Vanishing / Exploding gradients

- Vanishing / Exploding gradients terjadi ketika turunan (derivatif) Anda menjadi sangat kecil atau sangat besar.
- Untuk memahami masalah ini, misalkan kita memiliki deep neural network dengan jumlah layer `L`, dan semua fungsi aktivasinya adalah **linear** serta setiap `b = 0`:
  - Maka:   
    ```
    Y' = W[L]W[L-1].....W[2]W[1]X
    ```
  - Kemudian, jika kita memiliki 2 hidden unit per layer dan `x1 = x2 = 1`, kita memperoleh:

    ```
    if W[l] = [1.5   0] 
              [0   1.5] (l != L because of different dimensions in the output layer)
    Y' = W[L] [1.5  0]^(L-1) X = 1.5^L 	# which will be very large
              [0  1.5]
    ```
    ```
    if W[l] = [0.5  0]
              [0  0.5]
    Y' = W[L] [0.5  0]^(L-1) X = 0.5^L 	# which will be very small
              [0  0.5]
    ```
- Contoh terakhir menjelaskan bahwa aktivasi (dan demikian pula turunannya) akan menurun/meningkat secara eksponensial sebagai fungsi dari jumlah layer.
- Jadi jika `W > I` (matriks Identitas), aktivasi dan gradien akan meledak (*explode*).
- Dan jika `W < I` (matriks Identitas), aktivasi dan gradien akan menghilang (*vanish*).
- Baru-baru ini Microsoft melatih 152 layer (ResNet)! Itu adalah jumlah yang sangat besar. Pada neural network sedalam itu, jika aktivasi atau gradien meningkat atau menurun secara eksponensial sebagai fungsi dari `L`, maka nilai-nilai ini bisa menjadi sangat besar atau sangat kecil. Dan hal ini menyulitkan pelatihan, terutama jika gradien Anda secara eksponensial jauh lebih kecil daripada `L`, maka gradient descent akan mengambil langkah-langkah yang sangat kecil. Gradient descent akan membutuhkan waktu yang sangat lama untuk mempelajari sesuatu.
- Ada solusi parsial yang tidak sepenuhnya menyelesaikan masalah ini tetapi sangat membantu — yaitu pemilihan cara menginisialisasi bobot secara cermat (video berikutnya).

### Inisialisasi Bobot untuk Deep Networks

- Solusi parsial untuk Vanishing / Exploding gradients pada NN adalah pemilihan inisialisasi acak bobot yang lebih baik atau lebih cermat.
- Dalam satu neuron tunggal (model Perceptron): `Z = w1x1 + w2x2 + ... + wnxn`
  
  - Jadi jika `n_x` besar, kita ingin nilai `W` lebih kecil agar tidak meledakkan cost.
- Ternyata kita membutuhkan varians yang sama dengan `1/n_x` sebagai rentang nilai `W`.
- Jadi misalkan kita menginisialisasi `W` seperti ini (lebih baik digunakan bersama aktivasi `tanh`):   
  ```
  np.random.rand(shape) * np.sqrt(1/n[l-1])
  ```
  atau variasi dari ini (Bengio et al.):   
  ```
  np.random.rand(shape) * np.sqrt(2/(n[l-1] + n[l]))
  ```
- Mengatur bagian inisialisasi di dalam `sqrt` menjadi `2/n[l-1]` untuk `ReLU` memberikan hasil yang lebih baik:   
  ```
  np.random.rand(shape) * np.sqrt(2/n[l-1])
  ```
- Angka 1 atau 2 pada pembilang juga dapat menjadi hyperparameter untuk di-tune (namun bukan hal pertama yang perlu dimulai).
- Ini adalah salah satu solusi parsial terbaik untuk Vanishing / Exploding gradients (ReLU + Inisialisasi Bobot dengan varians) yang membantu gradien tidak menghilang/meledak terlalu cepat.
- Inisialisasi dalam video ini disebut "He Initialization / Xavier Initialization" dan telah dipublikasikan dalam makalah tahun 2015.

### Aproksimasi numerik dari gradien

- Ada teknik bernama gradient checking yang memberi tahu Anda apakah implementasi backpropagation Anda sudah benar.
- Ada cara numerik untuk menghitung turunan:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/2-%20Improving%20Deep%20Neural%20Networks/Images//03-_Numerical_approximation_of_gradients.png)
- Gradient checking mengaproksimasi gradien dan sangat membantu untuk menemukan error pada implementasi backpropagation Anda, tetapi lebih lambat daripada gradient descent (jadi gunakan hanya untuk debugging).
- Implementasinya sangat sederhana.
- Gradient checking:
  - Pertama, ambil `W[1],b[1],...,W[L],b[L]` dan ubah bentuknya (reshape) menjadi satu vektor besar (`theta`).
  - Cost function-nya adalah `L(theta)`.
  - Kemudian ambil `dW[1],db[1],...,dW[L],db[L]` menjadi satu vektor besar (`d_theta`).
  - **Algoritma**:   
    ```
    eps = 10^-7   # small number
    for i in len(theta):
      d_theta_approx[i] = (J(theta1,...,theta[i] + eps) -  J(theta1,...,theta[i] - eps)) / 2*eps
    ```
  - Terakhir, kita mengevaluasi rumus `(||d_theta_approx - d_theta||) / (||d_theta_approx||+||d_theta||)` (`||` - norm vektor Euclidean) dan memeriksa (dengan `eps = 10^-7`):
    - jika `< 10^-7` - sangat bagus, sangat besar kemungkinan implementasi backpropagation sudah benar
    - jika sekitar `10^-5` - bisa jadi OK, tetapi perlu diperiksa apakah tidak ada nilai yang sangat besar pada vektor `d_theta_approx - d_theta`
    - jika `>= 10^-3` - buruk, kemungkinan besar terdapat bug pada implementasi backpropagation

### Catatan implementasi gradient checking

- Jangan gunakan algoritma gradient checking saat waktu pelatihan (training time) karena sangat lambat.
- Gunakan gradient checking hanya untuk debugging.
- Jika algoritma gagal pada grad check, periksa komponen-komponennya untuk mencoba mengidentifikasi bug.
- Jangan lupa menambahkan `lamda/(2m) * sum(W[l])` ke `J` jika Anda menggunakan L1 atau L2 regularization.
- Gradient checking tidak bekerja dengan dropout karena `J` tidak konsisten.
  - Anda dapat mematikan dropout terlebih dahulu (atur `keep_prob = 1.0`), menjalankan gradient checking, lalu mengaktifkan dropout kembali.
- Jalankan gradient checking saat inisialisasi acak dan setelah melatih jaringan sebentar; mungkin saja ada bug yang baru terlihat ketika `w` dan `b` menjadi lebih besar (lebih jauh dari 0) dan tidak terlihat pada iterasi pertama (saat `w` dan `b` masih sangat kecil).

### Ringkasan inisialisasi

- Bobot $W^{[l]}$ harus diinisialisasi secara acak untuk memecah simetri (*break symmetry*).

- Namun, tidak masalah untuk menginisialisasi bias $b^{[l]}$ dengan nilai nol. Simetri tetap terpecahkan selama $W^{[l]}$ diinisialisasi secara acak.

- Inisialisasi yang berbeda menghasilkan hasil yang berbeda.

- Inisialisasi acak digunakan untuk memecah simetri dan memastikan hidden unit yang berbeda dapat mempelajari hal yang berbeda.

- Jangan menginisialisasi dengan nilai yang terlalu besar.

- He initialization bekerja dengan baik untuk jaringan dengan aktivasi ReLU.

### Ringkasan regularization

#### 1. L2 Regularization   
**Observasi**:   
  - Nilai λ adalah hyperparameter yang dapat Anda tune menggunakan dev set.
  - L2 regularization membuat batas keputusan (decision boundary) Anda lebih halus (*smoother*). Jika λ terlalu besar, dimungkinkan juga terjadi "oversmooth", yang menghasilkan model dengan high bias.

**Apa yang sebenarnya dilakukan L2-regularization?**:   
  - L2-regularization bergantung pada asumsi bahwa model dengan bobot kecil lebih sederhana daripada model dengan bobot besar. Dengan demikian, dengan memberi penalti pada nilai kuadrat bobot dalam cost function, Anda mendorong semua bobot menuju nilai yang lebih kecil. Menjadi terlalu mahal bagi cost untuk memiliki bobot yang besar! Hal ini menghasilkan model yang lebih halus di mana output berubah lebih lambat seiring perubahan input.

**Yang harus Anda ingat:**   
Implikasi dari L2-regularization terhadap:
  - komputasi cost:
    - Suku regularization ditambahkan ke cost
  - fungsi backpropagation:
    - Terdapat suku tambahan pada gradien terhadap matriks bobot
  - bobot (weights):
    - bobot menjadi lebih kecil ("weight decay") - terdorong menuju nilai yang lebih kecil.
    
#### 2. Dropout   
**Yang harus Anda ingat tentang dropout:**   
- Dropout adalah teknik regularization.
- Anda hanya menggunakan dropout saat pelatihan (training). Jangan gunakan dropout (mengeliminasi node secara acak) saat test time.
- Terapkan dropout baik saat forward propagation maupun backward propagation.
- Selama waktu pelatihan, bagi setiap layer dropout dengan `keep_prob` untuk menjaga nilai ekspektasi aktivasi tetap sama. Sebagai contoh, jika `keep_prob` adalah 0.5, maka rata-rata kita akan mematikan setengah node, sehingga output akan diskalakan sebesar 0.5 karena hanya setengah sisanya yang berkontribusi pada solusi. Membagi dengan 0.5 sama dengan mengalikan dengan 2. Oleh karena itu, output kini memiliki nilai ekspektasi yang sama. Anda dapat memeriksa bahwa hal ini tetap berlaku bahkan ketika `keep_prob` bernilai selain 0.5.


## Algoritma Optimasi

### Mini-batch gradient descent

- Melatih NN dengan data berukuran besar berjalan lambat. Jadi menemukan algoritma optimasi yang berjalan lebih cepat adalah ide yang bagus.
- Misalkan kita memiliki `m = 50 million`. Untuk melatih data ini akan memakan waktu pemrosesan yang sangat besar hanya untuk satu langkah.
  
  - karena 50 juta data tidak akan muat di memori sekaligus, kita memerlukan pemrosesan lain untuk menangani hal tersebut.
- Ternyata Anda bisa membuat algoritma yang lebih cepat agar gradient descent memproses sebagian item Anda bahkan sebelum selesai memproses seluruh 50 juta item.
- Misalkan kita membagi `m` menjadi **mini-batches** berukuran 1000.
  - `X{1} = 0    ...  1000`
  - `X{2} = 1001 ...  2000`
  - `...`
  - `X{bs} = ...`
- Kita juga membagi `X` & `Y` dengan cara yang sama.
- Jadi definisi mini-batches ==> `t: X{t}, Y{t}`
- Pada **Batch gradient descent**, kita menjalankan gradient descent pada keseluruhan dataset.
- Sementara pada **Mini-Batch gradient descent**, kita menjalankan gradient descent pada dataset mini tersebut.
- Pseudo code algoritma Mini-Batch:
  ```
  for t = 1:No_of_batches                         # this is called an epoch
  	AL, caches = forward_prop(X{t}, Y{t})
  	cost = compute_cost(AL, Y{t})
  	grads = backward_prop(AL, caches)
  	update_parameters(grads)
  ```
- Kode di dalam satu epoch harus divektorisasi (*vectorized*).
- Mini-batch gradient descent bekerja jauh lebih cepat pada dataset berukuran besar.

### Memahami mini-batch gradient descent

- Pada algoritma mini-batch, cost tidak akan turun di setiap langkah seperti pada algoritma batch. Nilainya bisa mengalami naik-turun, tetapi secara umum harus turun (berbeda dengan batch gradient descent di mana cost function turun pada setiap iterasi).
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/2-%20Improving%20Deep%20Neural%20Networks/Images//04-_batch_vs_mini_batch_cost.png)
- Ukuran mini-batch:
  - (`mini batch size = m`)  ==>    Batch gradient descent
  - (`mini batch size = 1`)  ==>    Stochastic gradient descent (SGD)
  - (`mini batch size = between 1 and m`) ==>    Mini-batch gradient descent
- Batch gradient descent:
  - terlalu lama per iterasi (epoch)
- Stochastic gradient descent:
  - terlalu berisik (*noisy*) dalam meminimalkan cost (dapat dikurangi dengan menggunakan learning rate yang lebih kecil)
  - tidak akan pernah konvergen (mencapai cost minimum)
  - kehilangan percepatan dari vektorisasi
- Mini-batch gradient descent:
  1. pembelajaran lebih cepat:
      - Anda mendapatkan keuntungan vektorisasi
      - membuat kemajuan tanpa harus menunggu seluruh training set selesai diproses
  2. tidak selalu konvergen secara tepat (berosilasi di wilayah yang sangat kecil, tetapi Anda dapat menurunkan learning rate)
- Panduan memilih ukuran mini-batch:
  1. Jika training set kecil (< 2000 contoh) - gunakan batch gradient descent.
  2. Ukurannya harus berupa pangkat 2 (karena cara memori komputer disusun dan diakses, terkadang kode Anda berjalan lebih cepat jika ukuran mini-batch adalah pangkat 2):
      `64, 128, 256, 512, 1024, ...`
  3. Pastikan mini-batch muat di dalam memori CPU/GPU.
- Ukuran mini-batch adalah sebuah `hyperparameter`.

### Exponentially weighted averages

- Terdapat algoritma optimasi yang lebih baik daripada **gradient descent**, namun Anda harus mempelajari Exponentially weighted averages terlebih dahulu.
- Jika kita memiliki data seperti suhu harian sepanjang tahun, datanya bisa terlihat seperti ini:
  ```
  t(1) = 40
  t(2) = 49
  t(3) = 45
  ...
  t(180) = 60
  ...
  ```
- Data ini bernilai kecil di musim dingin dan besar di musim panas. Jika kita memplot data ini, kita akan melihatnya cukup berisik (*noisy*).
- Sekarang mari hitung Exponentially weighted averages:
  ```
  V0 = 0
  V1 = 0.9 * V0 + 0.1 * t(1) = 4		# 0.9 and 0.1 are hyperparameters
  V2 = 0.9 * V1 + 0.1 * t(2) = 8.5
  V3 = 0.9 * V2 + 0.1 * t(3) = 12.15
  ...
  ```
- Persamaan umum
  ```
  V(t) = beta * v(t-1) + (1-beta) * theta(t)
  ```
- Jika kita memplotnya, kurva tersebut akan merepresentasikan rata-rata selama kira-kira `~ (1 / (1 - beta))` entri:
    - `beta = 0.9` akan merata-ratakan 10 entri terakhir
    - `beta = 0.98` akan merata-ratakan 50 entri terakhir
    - `beta = 0.5` akan merata-ratakan 2 entri terakhir
- Rata-rata `beta` terbaik untuk kasus kita adalah antara 0.9 dan 0.98.
- Contoh visual lainnya:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/2-%20Improving%20Deep%20Neural%20Networks/Images//Nasdaq1_small.png)   
    _(diambil dari [investopedia.com](https://www.investopedia.com/))_

### Memahami exponentially weighted averages

- Intuisi:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/2-%20Improving%20Deep%20Neural%20Networks/Images//05-_exponentially_weighted_averages_intuitions.png)
- Kita dapat mengimplementasikan algoritma ini dengan hasil lebih akurat menggunakan moving window. Namun kodenya lebih efisien dan lebih cepat menggunakan algoritma exponentially weighted averages.
- Algoritmanya sangat sederhana:
  ```
  v = 0
  Repeat
  {
  	Get theta(t)
  	v = beta * v + (1-beta) * theta(t)
  }
  ```

### Koreksi bias pada exponentially weighted averages

- Koreksi bias membantu membuat exponentially weighted averages menjadi lebih akurat.
- Karena `v(0) = 0`, bias dari rata-rata tertimbang bergeser dan akurasinya menurun pada bagian awal.
- Untuk mengatasi masalah bias tersebut, kita harus menggunakan persamaan ini:
  ```
  v(t) = (beta * v(t-1) + (1-beta) * theta(t)) / (1 - beta^t)
  ```
- Seiring `t` menjadi semakin besar, nilai `(1 - beta^t)` akan mendekati `1`.

### Gradient descent dengan momentum

- Algoritma momentum hampir selalu bekerja lebih cepat daripada gradient descent standar.
- Ide sederhananya adalah menghitung exponentially weighted averages untuk gradien Anda, lalu memperbarui bobot Anda dengan nilai baru tersebut.
- Pseudo code:
  ```
  vdW = 0, vdb = 0
  on iteration t:
  	# can be mini-batch or batch gradient descent
  	compute dw, db on current mini-batch                
  			
  	vdW = beta * vdW + (1 - beta) * dW
  	vdb = beta * vdb + (1 - beta) * db
  	W = W - learning_rate * vdW
  	b = b - learning_rate * vdb
  ```
- Momentum membantu cost function menuju titik minimum dengan cara yang lebih cepat dan konsisten.
- `beta` adalah `hyperparameter` lainnya. `beta = 0.9` sangat umum digunakan dan bekerja dengan sangat baik di sebagian besar kasus.
- Dalam praktiknya orang jarang repot-repot mengimplementasikan **koreksi bias** (*bias correction*).

### RMSprop

- Merupakan singkatan dari **Root mean square prop**.
- Algoritma ini mempercepat gradient descent.
- Pseudo code:
  ```
  sdW = 0, sdb = 0
  on iteration t:
  	# can be mini-batch or batch gradient descent
  	compute dw, db on current mini-batch
  	
  	sdW = (beta * sdW) + (1 - beta) * dW^2  # squaring is element-wise
  	sdb = (beta * sdb) + (1 - beta) * db^2  # squaring is element-wise
  	W = W - learning_rate * dW / sqrt(sdW)
  	b = B - learning_rate * db / sqrt(sdb)
  ```
- RMSprop akan membuat cost function bergerak lebih lambat pada arah vertikal dan lebih cepat pada arah horizontal pada contoh berikut:
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/2-%20Improving%20Deep%20Neural%20Networks/Images//06-_RMSprop.png)
- Pastikan `sdW` tidak bernilai nol dengan menambahkan nilai kecil `epsilon` (misalnya `epsilon = 10^-8`) ke dalamnya:   
   `W = W - learning_rate * dW / (sqrt(sdW) + epsilon)`
- Dengan RMSprop Anda dapat menaikkan learning rate Anda.
- Dikembangkan oleh Geoffrey Hinton dan pertama kali diperkenalkan pada kursus [Coursera.org](https://www.coursera.org/).

### Algoritma optimasi Adam

- Merupakan singkatan dari **Adaptive Moment Estimation**.
- Optimasi Adam dan RMSprop termasuk di antara algoritma optimasi yang bekerja sangat baik pada banyak arsitektur NN.
- Optimasi Adam secara sederhana menggabungkan RMSprop dan momentum!
- Pseudo code:
  ```
  vdW = 0, vdW = 0
  sdW = 0, sdb = 0
  on iteration t:
  	# can be mini-batch or batch gradient descent
  	compute dw, db on current mini-batch                
  			
  	vdW = (beta1 * vdW) + (1 - beta1) * dW     # momentum
  	vdb = (beta1 * vdb) + (1 - beta1) * db     # momentum
  			
  	sdW = (beta2 * sdW) + (1 - beta2) * dW^2   # RMSprop
  	sdb = (beta2 * sdb) + (1 - beta2) * db^2   # RMSprop
  			
  	vdW = vdW / (1 - beta1^t)      # fixing bias
  	vdb = vdb / (1 - beta1^t)      # fixing bias
  			
  	sdW = sdW / (1 - beta2^t)      # fixing bias
  	sdb = sdb / (1 - beta2^t)      # fixing bias
  					
  	W = W - learning_rate * vdW / (sqrt(sdW) + epsilon)
  	b = B - learning_rate * vdb / (sqrt(sdb) + epsilon)
  ```
- Hyperparameter untuk Adam:
  - Learning rate: perlu di-tune.
  - `beta1`: parameter dari momentum - `0.9` direkomendasikan secara default.
  - `beta2`: parameter dari RMSprop - `0.999` direkomendasikan secara default.
  - `epsilon`: `10^-8` direkomendasikan secara default.

### Learning rate decay

- Menurunkan learning rate secara perlahan.
- Seperti yang disebutkan sebelumnya, mini-batch gradient descent tidak akan mencapai titik optimum secara tepat (konvergen). Namun dengan membuat learning rate meluruh seiring iterasi, hasilnya akan jauh lebih dekat ke titik optimum karena langkah-langkahnya (dan kemungkinan osilasi) di dekat titik optimum menjadi lebih kecil.
- Salah satu persamaan tekniknya adalah `learning_rate = (1 / (1 + decay_rate * epoch_num)) * learning_rate_0`  
  - `epoch_num` berlaku untuk seluruh data (bukan satu mini-batch tunggal).
- Metode learning rate decay lainnya (kontinu):
  - `learning_rate = (0.95 ^ epoch_num) * learning_rate_0`
  - `learning_rate = (k / sqrt(epoch_num)) * learning_rate_0`
- Sebagian orang melakukan learning rate decay secara diskrit — menurunkannya berulang kali setelah sejumlah epoch tertentu.
- Sebagian orang melakukan perubahan terhadap learning rate secara manual.
- `decay_rate` adalah `hyperparameter` lainnya.
- Bagi Andrew Ng, learning rate decay memiliki prioritas yang lebih rendah.

### Masalah local optima

- Local optima biasa cenderung tidak muncul pada deep neural network karena data biasanya berdimensi tinggi. Agar suatu titik menjadi local optima, titik tersebut harus menjadi local optima di setiap dimensinya, yang sangat kecil kemungkinannya terjadi.
- Kecil kemungkinannya terjebak di local optima yang buruk pada dimensi tinggi; jauh lebih mungkin menemukan saddle point daripada local optima, yang mana bukan merupakan masalah.
- Plateau dapat membuat pembelajaran berjalan lambat:
  - Plateau adalah wilayah di mana turunannya mendekati nol untuk waktu yang lama.
  - Di sinilah algoritma seperti momentum, RMSprop, atau Adam dapat membantu.



## Hyperparameter Tuning, Batch Normalization dan Framework Pemrograman

### Proses tuning

- Kita perlu melakukan tuning pada hyperparameter agar mendapatkan performa terbaik darinya.
- Tingkat kepentingan hyperparameter adalah (menurut Andrew Ng):
  1. Learning rate.
  2. Momentum beta.
  3. Mini-batch size.
  4. Jumlah hidden unit.
  5. Jumlah layer.
  6. Learning rate decay.
  7. Regularization lambda.
  8. Fungsi aktivasi.
  9. Adam `beta1` & `beta2`.
- Sulit untuk memutuskan hyperparameter mana yang paling penting dalam suatu masalah. Hal itu sangat bergantung pada masalah Anda.
- Salah satu cara untuk melakukan tuning adalah mengambil sampel grid dengan `N` pengaturan hyperparameter lalu mencoba semua kombinasi pengaturan tersebut pada masalah Anda.
- Cobalah nilai acak: jangan gunakan grid.
- Anda dapat menggunakan `Coarse to fine sampling scheme`:
  - Ketika Anda menemukan beberapa nilai hyperparameter yang memberikan performa lebih baik - perbesar (zoom in) ke wilayah yang lebih kecil di sekitar nilai tersebut dan ambil sampel lebih padat di dalam ruang tersebut.
- Metode-metode ini dapat diotomatisasi.

### Menggunakan skala yang tepat untuk memilih hyperparameter

- Misalkan Anda memiliki rentang tertentu untuk suatu hyperparameter dari "a" hingga "b". Lebih baik mencari nilai yang tepat menggunakan skala logaritmik daripada skala linear:
  - Hitung: `a_log = log(a)  # misal a = 0.0001 maka a_log = -4`
  - Hitung: `b_log = log(b)  # misal b = 1  maka b_log = 0`
  - Kemudian:
    ```
    r = (a_log - b_log) * np.random.rand() + b_log
    # In the example the range would be from [-4, 0] because rand range [0,1)
    result = 10^r
    ```
    Ini mengambil sampel nilai secara seragam dalam skala log dari `[a,b]`.
- Jika kita ingin menggunakan metode di atas untuk mengeksplorasi "momentum beta":
  - Rentang terbaik `beta` adalah dari 0.9 hingga 0.999.
  - Anda sebaiknya mencari `1 - beta` dalam rentang `0.001` hingga `0.1` (`1 - 0.9` dan `1 - 0.999`), lalu gunakan `a = 0.001` dan `b = 0.1`. Maka:
    ```
    a_log = -3
    b_log = -1
    r = (a_log - b_log) * np.random.rand() + b_log
    beta = 1 - 10^r   # because 1 - beta = 10^r
    ```

### Tuning hyperparameter dalam praktik: Pandas vs. Caviar

- Intuisi tentang pengaturan hyperparameter dari satu bidang aplikasi mungkin dapat atau tidak dapat diterapkan ke bidang aplikasi yang berbeda.
- Jika Anda tidak memiliki banyak sumber daya komputasi, Anda dapat menggunakan pendekatan "babysitting model":
  - Hari ke-0 Anda mungkin menginisialisasi parameter secara acak lalu mulai melatih.
  - Kemudian Anda memantau kurva pembelajaran (learning curve) menurun secara bertahap sepanjang hari.
  - Dan setiap hari Anda sedikit menggeser/menyesuaikan parameter selama pelatihan.
  - Disebut pendekatan panda.
- Jika Anda memiliki sumber daya komputasi yang cukup, Anda dapat menjalankan beberapa model secara paralel dan di akhir hari (atau beberapa hari) Anda memeriksa hasilnya.
  - Disebut pendekatan Caviar.

### Menormalisasi aktivasi dalam sebuah jaringan

- Dalam kebangkitan deep learning, salah satu gagasan terpenting adalah algoritma bernama **batch normalization**, yang diciptakan oleh dua peneliti, Sergey Ioffe dan Christian Szegedy.
- Batch Normalization mempercepat pembelajaran.
- Sebelumnya kita menormalisasi input dengan mengurangkan mean dan membaginya dengan variance. Hal ini sangat membantu memperbaiki bentuk cost function dan mencapai titik minimum lebih cepat.
- Pertanyaannya adalah: *untuk sembarang hidden layer, dapatkah kita menormalisasi `A[l]` agar melatih `W[l]`, `b[l]` lebih cepat?* Inilah inti dari batch normalization.
- Terdapat perdebatan dalam literatur deep learning mengenai apakah Anda harus menormalisasi nilai sebelum fungsi aktivasi `Z[l]` atau setelah menerapkan fungsi aktivasi `A[l]`. Dalam praktiknya, menormalisasi `Z[l]` jauh lebih sering dilakukan dan itulah yang dipaparkan Andrew Ng.
- Algoritma:
  - Diberikan `Z[l] = [z(1), ..., z(m)]`, `i = 1` hingga `m` (untuk setiap input)
  - Hitung `mean = 1/m * sum(z[i])`
  - Hitung `variance = 1/m * sum((z[i] - mean)^2)`
  - Kemudian `Z_norm[i] = (z(i) - mean) / np.sqrt(variance + epsilon)` (tambahkan `epsilon` untuk stabilitas numerik jika `variance = 0`)
    - Memaksa input ke distribusi dengan mean nol dan varians 1.
  - Kemudian `Z_tilde[i] = gamma * Z_norm[i] + beta`
    - Untuk membuat input mengikuti distribusi lain (dengan mean dan varians yang berbeda).
    - `gamma` dan `beta` adalah parameter model yang dapat dipelajari (*learnable parameters*).
    - Membuat NN mempelajari distribusi output.
    - _Catatan:_ jika `gamma = sqrt(variance + epsilon)` dan `beta = mean` maka `Z_tilde[i] = Z_norm[i]`

### Memasang Batch Normalization ke dalam neural network

- Menggunakan batch norm pada NN dengan 3 hidden layer:
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/2-%20Improving%20Deep%20Neural%20Networks/Images//bn.png)
- Parameter NN kita akan menjadi:
  - `W[1]`, `b[1]`, ..., `W[L]`, `b[L]`, `beta[1]`, `gamma[1]`, ..., `beta[L]`, `gamma[L]`
  - `beta[1]`, `gamma[1]`, ..., `beta[L]`, `gamma[L]` diperbarui menggunakan algoritma optimasi apa pun (seperti GD, RMSprop, Adam)
- Jika Anda menggunakan framework deep learning, Anda tidak perlu mengimplementasikan batch norm sendiri:
  
  - Misal di TensorFlow Anda dapat menambahkan baris ini: `tf.nn.batch-normalization()`
- Batch normalization biasanya diterapkan bersama mini-batches.
- Jika kita menggunakan batch normalization, parameter `b[1]`, ..., `b[L]` tidak berpengaruh karena akan tereliminasi setelah langkah pengurangan mean, sehingga:
  ```
  Z[l] = W[l]A[l-1] + b[l] => Z[l] = W[l]A[l-1]
  Z_norm[l] = ...
  Z_tilde[l] = gamma[l] * Z_norm[l] + beta[l]
  ```
  - Mengambil rata-rata dari konstanta `b[l]` akan mengeliminasi `b[l]` tersebut.
- Jadi jika Anda menggunakan batch normalization, Anda dapat menghapus `b[l]` atau membuatnya selalu bernilai nol.
- Jadi parameternya akan menjadi `W[l]`, `beta[l]`, dan `alpha[l]`.
- Bentuk (Shapes):
  - `Z[l]       - (n[l], m)`
  - `beta[l]    - (n[l], m)`
  - `gamma[l]   - (n[l], m)`

### Mengapa Batch normalization bekerja?

- Alasan pertama sama dengan alasan mengapa kita menormalisasi `X`.
- Alasan kedua adalah batch normalization mengurangi masalah berubahnya (bergesernya) nilai input (*covariate shift*).
- Batch normalization memberikan sedikit efek regularization:
  - Setiap mini-batch diskalakan oleh mean/variance yang dihitung pada mini-batch tersebut.
  - Hal ini menambahkan sedikit noise pada nilai `Z[l]` di dalam mini-batch tersebut. Jadi mirip dengan dropout, hal ini menambahkan sedikit noise ke aktivasi setiap hidden layer.
  - Ini memberikan sedikit efek regularization.
  - Dengan menggunakan ukuran mini-batch yang lebih besar, Anda mengurangi noise dan oleh karena itu mengurangi efek regularization.
  - Jangan mengandalkan batch normalization sebagai regularization. Tujuannya adalah untuk menormalisasi hidden unit dan aktivasi sehingga mempercepat pembelajaran. Untuk regularization, gunakan teknik regularization lainnya (L2 atau dropout).

### Batch normalization saat waktu pengujian (test time)

- Saat kita melatih NN dengan Batch normalization, kita menghitung mean dan variance dari mini-batch.
- Saat pengujian (testing), kita mungkin perlu memproses contoh satu per satu. Mean dan variance dari satu contoh saja tidak masuk akal.
- Kita harus menghitung nilai estimasi mean dan variance untuk digunakan pada saat test time.
- Kita dapat menggunakan weighted average di seluruh mini-batches.
- Kita akan menggunakan nilai estimasi mean dan variance tersebut untuk pengujian.
- Metode ini terkadang juga disebut "Running average".
- Dalam praktiknya, paling sering Anda akan menggunakan framework deep learning yang sudah memiliki implementasi bawaan untuk melakukan hal tersebut.

### Softmax Regression

- Dalam setiap contoh yang kita gunakan sejauh ini, kita selalu membahas klasifikasi biner (*binary classification*).
- Terdapat generalisasi dari logistic regression yang disebut Softmax regression yang digunakan untuk klasifikasi/regresi multikelas (*multiclass*).
- Misalnya jika kita mengklasifikasikan kelas `dog` (anjing), `cat` (kucing), `baby chick` (anak ayam), dan `none of that` (bukan semuanya):
  - Dog `class = 1`
  - Cat `class = 2`
  - Baby chick `class = 3`
  - None `class = 0`
  - Untuk merepresentasikan dog vektor `y = [0 1 0 0]`
  - Untuk merepresentasikan cat vektor `y = [0 0 1 0]`
  - Untuk merepresentasikan baby chick vektor `y = [0 0 0 1]`
  - Untuk merepresentasikan none vektor `y = [1 0 0 0]`
- Notasi:
  - `C = jumlah kelas`
  - Rentang kelas adalah `(0, ..., C-1)`
  - Pada output layer `Ny = C`
- Masing-masing dari `C` nilai pada output layer akan berisi probabilitas contoh tersebut termasuk ke dalam masing-masing kelas.
- Pada layer terakhir kita harus mengaktifkan fungsi aktivasi Softmax alih-alih aktivasi sigmoid.
- Persamaan aktivasi Softmax:
  ```
  t = e^(Z[L])                      # shape(C, m)
  A[L] = e^(Z[L]) / sum(t)          # shape(C, m), sum(t) - sum of t's for each example (shape (1, m))
  ```

### Melatih pengklasifikasi Softmax

- Terdapat aktivasi yang disebut hard max, yang memberikan nilai 1 untuk nilai maksimum dan nol untuk nilai lainnya.
  
  - Jika Anda menggunakan NumPy, itu adalah `np.max` sepanjang sumbu vertikal.
- Nama Softmax berasal dari "melembutkan" nilai-nilainya (*softening*) dan tidak memaksanya menjadi keras (*hard*) seperti hard max.
- Softmax adalah generalisasi dari fungsi aktivasi logistik ke `C` kelas. Jika `C = 2`, softmax tereduksi menjadi logistic regression.
- Loss function yang digunakan dengan softmax:
  ```
  L(y, y_hat) = - sum(y[j] * log(y_hat[j])) # j = 0 to C-1
  ```
- Cost function yang digunakan dengan softmax:
  ```
  J(w[1], b[1], ...) = - 1 / m * (sum(L(y[i], y_hat[i]))) # i = 0 to m
  ```
- Backpropagation dengan softmax:
  ```
  dZ[L] = Y_hat - Y
  ```
- Turunan dari softmax adalah:
  ```
  Y_hat * (1 - Y_hat)
  ```
- Contoh:
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/2-%20Improving%20Deep%20Neural%20Networks/Images//07-_softmax.png)

### Framework deep learning

- Tidaklah praktis untuk mengimplementasikan semuanya dari nol (*from scratch*). Implementasi NumPy kita bertujuan untuk mengetahui cara kerja NN.
- Ada banyak framework deep learning yang bagus.
- Deep learning kini berada pada fase mengerjakan sesuatu menggunakan framework dan tidak lagi dari nol agar dapat terus bergerak maju.
- Berikut adalah beberapa framework deep learning terkemuka:
  - Caffe/ Caffe2
  - CNTK
  - DL4j
  - Keras
  - Lasagne
  - mxnet
  - PaddlePaddle
  - TensorFlow
  - Theano
  - Torch/Pytorch
- Framework-framework ini terus membaik dari bulan ke bulan. Perbandingan di antara mereka dapat ditemukan [di sini](https://en.wikipedia.org/wiki/Comparison_of_deep_learning_software).
- Cara memilih framework deep learning:
  - Kemudahan pemrograman (pengembangan dan deployment)
  - Kecepatan eksekusi
  - Benar-benar terbuka (open source dengan tata kelola yang baik)
- Framework pemrograman tidak hanya dapat mempersingkat waktu penulisan kode Anda, tetapi terkadang juga melakukan optimasi yang mempercepat kode Anda.

### TensorFlow

- Pada bagian ini kita akan mempelajari struktur dasar program TensorFlow.
- Mari lihat cara mengimplementasikan fungsi minimisasi:
  - Contoh fungsi: `J(w) = w^2 - 10w + 25`
  - Hasilnya seharusnya `w = 5` karena fungsinya adalah `(w-5)^2 = 0`
  - Kode v.1:
    ```python
    import numpy as np
    import tensorflow as tf
    
    
    w = tf.Variable(0, dtype=tf.float32)                 # creating a variable w
    cost = tf.add(tf.add(w**2, tf.multiply(-10.0, w)), 25.0)        # can be written as this - cost = w**2 - 10*w + 25
    train = tf.train.GradientDescentOptimizer(0.01).minimize(cost)

    init = tf.global_variables_initializer()
    session = tf.Session()
    session.run(init)
    session.run(w)    # Runs the definition of w, if you print this it will print zero
    session.run(train)

    print("W after one iteration:", session.run(w))

    for i in range(1000):
    	session.run(train)

    print("W after 1000 iterations:", session.run(w))
    ```
  - Kode v.2 (kita memasukkan input ke algoritma melalui koefisien):

    ```python
    import numpy as np
    import tensorflow as tf
    
    
    coefficients = np.array([[1.], [-10.], [25.]])

    x = tf.placeholder(tf.float32, [3, 1])
    w = tf.Variable(0, dtype=tf.float32)                 # Creating a variable w
    cost = x[0][0]*w**2 + x[1][0]*w + x[2][0]

    train = tf.train.GradientDescentOptimizer(0.01).minimize(cost)

    init = tf.global_variables_initializer()
    session = tf.Session()
    session.run(init)
    session.run(w)    # Runs the definition of w, if you print this it will print zero
    session.run(train, feed_dict={x: coefficients})

    print("W after one iteration:", session.run(w))

    for i in range(1000):
    	session.run(train, feed_dict={x: coefficients})

    print("W after 1000 iterations:", session.run(w))
    ```
- Di TensorFlow Anda hanya mengimplementasikan forward propagation dan TensorFlow akan melakukan backpropagation secara otomatis.
- Di TensorFlow, placeholder adalah variabel yang nilainya dapat Anda berikan nanti.
- Jika Anda menggunakan pelatihan mini-batch, Anda harus mengubah `feed_dict={x: coefficients}` menjadi data mini-batch saat ini.
- Hampir semua program TensorFlow menggunakan ini:
  ```python
  with tf.Session() as session:       # better for cleaning up in case of error/exception
  	session.run(init)
  	session.run(w)
  ```
- Di framework deep learning, ada banyak hal yang dapat Anda lakukan hanya dengan satu baris kode seperti mengganti optimizer.
_**Catatan sampingan:**_
- Menulis dan menjalankan program di TensorFlow memiliki langkah-langkah berikut:
  1. Buat Tensor (variabel) yang belum dieksekusi/dievaluasi.
  2. Tulis operasi-operasi di antara Tensor tersebut.
  3. Inisialisasi Tensor Anda.
  4. Buat sebuah Session.
  5. Jalankan Session. Ini akan mengeksekusi operasi yang telah Anda tulis di atas.
- Alih-alih harus menulis kode untuk menghitung cost function yang kita ketahui, kita dapat menggunakan baris ini di TensorFlow:
  `tf.nn.sigmoid_cross_entropy_with_logits(logits = ...,  labels = ...)`
- Untuk menginisialisasi bobot pada NN menggunakan TensorFlow, gunakan:
  ```
  W1 = tf.get_variable("W1", [25,12288], initializer = tf.contrib.layers.xavier_initializer(seed = 1))

  b1 = tf.get_variable("b1", [25,1], initializer = tf.zeros_initializer())
  ```
- Untuk NN 3-layer, penting untuk dicatat bahwa forward propagation berhenti di `Z3`. Alasannya adalah di TensorFlow output layer linear terakhir diberikan sebagai input ke fungsi yang menghitung loss. Oleh karena itu, Anda tidak memerlukan `A3`!
- Untuk mereset graph, gunakan `tf.reset_default_graph()`.

## Catatan Tambahan

- Jika Anda menginginkan makalah-makalah bagus di bidang deep learning, lihatlah prosiding ICLR (atau prosiding NIPS) dan itu akan memberi Anda gambaran yang sangat baik tentang bidang ini.
- Siapakah Yuanqing Lin?
  - Kepala riset Baidu.
  - Orang pertama yang memenangkan ImageNet.
  - Bekerja di platform deep learning PaddlePaddle.
