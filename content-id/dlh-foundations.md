# Fondasi Deep Learning: Neural Network, Aktivasi, Loss & Optimizer

Deep Learning adalah cabang Kecerdasan Buatan (AI) yang menggunakan model matematis berlapis-lapis bernama *neural network* untuk mengekstrak fitur secara otomatis dari data mentah—menggantikan rekayasa fitur manual yang lazim pada *machine learning* tradisional.

## Pengertian Deep Learning & Tonggak Sejarah

Istilah **deep** merujuk pada tumpukan banyak lapisan tersembunyi (*hidden layers*) yang berisi simpul-simpul komputasi (*neuron*). Setiap lapisan melakukan kalkulasi matematis sederhana dan secara bertahap mempelajari representasi fitur yang makin abstrak—mulai dari tepian dan tekstur di lapisan awal hingga objek utuh di lapisan yang lebih dalam.

| Era | Tonggak Penting | Dampak |
| --- | --- | --- |
| **1940-an–1950-an** | Konsep neuron tiruan & Perceptron | Meletakkan dasar matematis yang terinspirasi dari cara kerja jaringan saraf biologis. |
| **1986** | Penemuan kembali & popularisasi **Backpropagation** | Memungkinkan gradien fungsi biaya dihitung efisien lintas lapisan sehingga jaringan berlapis banyak bisa dilatih. |
| **2012** | **AlexNet (CNN)** menjuarai ImageNet | Membuktikan keunggulan telak *deep learning* berbasis GPU pada tugas pengolahan citra berskala besar. |
| **2017–Sekarang** | **Transformer** & Foundation Models | Menyatukan NLP, visi komputer, suara, dan AI multimodal lewat mekanisme *self-attention*. |

### Aplikasi Deep Learning dalam Kehidupan Sehari-hari

- **Pengenalan Suara:** Asisten virtual (Google Assistant, Siri, Alexa) mengubah gelombang suara menjadi perintah teks.
- **Pengenalan Gambar & Visi Komputer:** Penandaan foto otomatis, sistem buka kunci wajah (Face ID), analisis citra medis, dan inspeksi cacat industri.
- **Penerjemahan Bahasa:** *Neural Machine Translation* (seperti Google Translate) menerjemahkan kalimat dengan memahami konteks.
- **Sistem Rekomendasi:** Personalisasi produk, film, dan musik (Amazon, Netflix, Spotify).
- **Kendaraan Otonom & Robotika:** Persepsi lingkungan real-time, deteksi objek, navigasi, dan *robotic grasping*.

## Anatomi Neural Network

Sebuah *neural network* umpan-maju (*feedforward*) terdiri atas tiga bagian utama:

1. **Input Layer:** Menerima data masukan mentah. Setiap neuron mewakili satu fitur (misalnya 784 neuron untuk gambar grayscale $28 \times 28$ yang diratakan).
2. **Hidden Layer(s):** Satu atau beberapa lapisan di antara input dan output. Kedalaman (*depth*) dan lebar (*width*) menentukan kapasitas model menangkap pola kompleks.
3. **Output Layer:** Menghasilkan prediksi akhir—umumnya $K$ neuron untuk klasifikasi $K$ kelas, atau 1 neuron untuk klasifikasi biner maupun regresi.

```text
  Input Layer             Hidden Layer(s)              Output Layer
  +--------+   W, b       +--------------+   W, b      +----------+
  | x1..xn | -----------> |  z = Wx + b  | ----------> |  y_hat   |
  +--------+              |  a = f(z)    |             +----------+
                          +--------------+
```

### Forward Propagation, Bobot, Bias & Learning Rate

- **Forward Propagation:** Data mengalir maju dari *input layer* ke *output layer*. Setiap neuron mengalikan masukan dengan bobot, menambahkan **bias** ($z = \mathbf{w}^\top \mathbf{x} + b$), lalu meneruskannya ke **fungsi aktivasi** ($a = f(z)$). Bias memastikan output tidak terkunci di nol saat seluruh input bernilai nol.
- **Learning Rate ($\eta$):** Parameter pengatur seberapa besar langkah pembaruan bobot. Terlalu kecil membuat pelatihan sangat lambat; terlalu besar membuat optimizer melompati titik minimum dan gagal konvergen.

## Fungsi Aktivasi (Activation Functions)

Tanpa fungsi aktivasi non-linear, menumpuk banyak lapisan linear hanyalah setara dengan satu transformasi linear saja. Pilihan fungsi aktivasi memengaruhi kelancaran aliran gradien dan stabilitas pelatihan.

| Aktivasi | Rumus | Rentang Output | Kelebihan | Kekurangan / Catatan |
| --- | --- | --- | --- | --- |
| **Sigmoid** | $\sigma(x) = \frac{1}{1 + e^{-x}}$ | $(0, 1)$ | Mudah ditafsirkan sebagai probabilitas (cocok di *output layer* klasifikasi biner). | Rentan **vanishing gradient** pada $|x|$ besar; output tidak berpusat di nol. |
| **Tanh** | $\tanh(x) = 2\sigma(2x) - 1$ | $(-1, 1)$ | Berpusat di nol; lebih baik menangani input negatif daripada Sigmoid. | Masih mengalami *vanishing gradient* di daerah saturasi. |
| **ReLU** | $\text{ReLU}(x) = \max(0, x)$ | $[0, \infty)$ | Sangat cepat dihitung; mencegah *vanishing gradient* untuk $x > 0$; pilihan utama *hidden layer*. | **Dying ReLU:** neuron yang terus menerima $x \le 0$ bergradien nol dan berhenti belajar. |
| **Leaky ReLU** | $\text{LReLU}(x) = \max(0.01x, x)$ | $(-\infty, \infty)$ | Menjaga gradien kecil non-nol untuk $x < 0$ guna mengatasi *dying ReLU*. | Dapat sensitif pada data berderau; menambah parameter kemiringan $\alpha$. |
| **Softmax** | $\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$ | $(0, 1)$, jumlah $= 1$ | Mengubah vektor logit mentah menjadi distribusi probabilitas multi-kelas. | Dipakai di **output layer** klasifikasi multi-kelas, bukan di *hidden layer*. |

## Fungsi Biaya (Cost / Loss Functions)

**Cost function** (atau **loss function**) mengukur seberapa jauh prediksi model $\hat{y}$ dari nilai sebenarnya $y$. Tujuan utama pelatihan adalah meminimalkan nilai fungsi ini.

### Mean Squared Error (MSE)

Standar untuk tugas **regresi**, memberi penalti kuadratik pada galat yang besar:

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

### Binary Cross-Entropy (Log Loss)

Standar untuk **klasifikasi biner** ($y_i \in \{0, 1\}$, $\hat{y}_i \in (0, 1)$). Prediksi salah dengan keyakinan tinggi dihukum keras secara logaritmik:

$$\mathcal{L}_{\text{BCE}} = -\frac{1}{n} \sum_{i=1}^{n} \Big( y_i \log(\hat{y}_i) + (1 - y_i)\log(1 - \hat{y}_i) \Big)$$

### Categorical Cross-Entropy

Standar untuk **klasifikasi multi-kelas** pada $K$ kategori:

$$\mathcal{L}_{\text{CE}} = -\frac{1}{n} \sum_{i=1}^{n} \sum_{k=1}^{K} y_{i,k} \log(\hat{y}_{i,k})$$

## Backpropagation Langkah demi Langkah

**Backpropagation** adalah tulang punggung pelatihan *neural network* yang menghitung kontribusi setiap bobot dan bias terhadap galat akhir menggunakan aturan rantai kalkulus:

1. **Forward Pass:** Kirim satu *batch* input melewati jaringan hingga diperoleh prediksi akhir.
2. **Hitung Error (Loss):** Bandingkan keluaran jaringan $\hat{y}$ dengan label target $y$.
3. **Backward Pass:** Propagasikan gradien mundur dari *output layer* ke *input layer* untuk memperoleh $\frac{\partial \mathcal{L}}{\partial W}$ dan $\frac{\partial \mathcal{L}}{\partial b}$ di setiap lapisan.
4. **Update Bobot & Bias:** Geser bobot dan bias berlawanan arah gradiennya sebesar *learning rate* $\eta$.

> **Peran Fungsi Aktivasi dalam Backpropagation:** Gradien setiap lapisan dikalikan dengan turunan fungsi aktivasinya. Jika memakai Sigmoid atau Tanh di jaringan yang sangat dalam, perkalian turunan kecil berulang kali menyebabkan **vanishing gradient** sehingga lapisan awal belajar sangat lambat.

## Algoritma Optimasi (Optimization Algorithms)

Algoritma optimasi menentukan *bagaimana* gradien dipakai memperbarui bobot. Bayangkan Anda berada di puncak gunung berkabut dan ingin turun ke lembah terendah hanya dengan merasakan kemiringan di sekitar langkah Anda.

### 1. Batch Gradient Descent

Menghitung gradien atas seluruh dataset di setiap langkah:

$$w \leftarrow w - \eta \nabla J(w)$$

- **Kelebihan:** Arah penurunan mulus dan deterministik.
- **Kekurangan:** Lambat untuk dataset besar; rentan terjebak di titik datar atau minimum lokal.

### 2. Stochastic Gradient Descent (SGD)

Memperbarui bobot dari **satu sampel data** $(x^{(i)}, y^{(i)})$ setiap kali:

$$w \leftarrow w - \eta \nabla J\big(w;\, x^{(i)}, y^{(i)}\big)$$

- **Kelebihan:** Sangat cepat per langkah; fluktuasi stokastik dapat membantu keluar dari minimum lokal dangkal.
- **Kekurangan:** Pembaruan bobot sangat berfluktuasi dan kurang memanfaatkan paralelisme GPU.

### 3. Mini-Batch Gradient Descent

Menghitung gradien rata-rata dari sekelompok kecil (*batch*) berukuran $n$ sampel (mis. 32, 64, 256):

$$w \leftarrow w - \eta \nabla J\big(w;\, x^{(i:i+n)}, y^{(i:i+n)}\big)$$

- **Kelebihan:** Jauh lebih stabil dari SGD sekaligus memanfaatkan paralelisme perangkat keras GPU secara optimal.
- **Kekurangan:** Memerlukan pemilihan ukuran *batch* yang tepat.

### 4. SGD dengan Momentum

Mengumpulkan "kecepatan" $v$ dari pembaruan sebelumnya—seperti bersepeda menuruni bukit sehingga tetap melaju melewati tanjakan kecil:

$$v \leftarrow \beta v - \eta \nabla J(w)$$
$$w \leftarrow w + v$$

- **Kelebihan:** Mempercepat konvergensi dan meredam osilasi pada lembah sempit.
- **Kekurangan:** Menambah parameter momentum $\beta$ (umumnya `0.9`).

### 5. Adam (Adaptive Moment Estimation)

Menggabungkan **momentum** (momen pertama $m$) dengan **penyesuaian learning rate per parameter** berbasis varians gradien (momen kedua $v$) serta koreksi bias:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1)\nabla J(w)$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2)(\nabla J(w))^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
$$w \leftarrow w - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$$

- **Kelebihan:** Efisien, cepat konvergen, dan bekerja andal dengan nilai bawaan ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$).
- **Kekurangan:** Membutuhkan memori status optimizer sedikit lebih besar; untuk model modern sering dipadukan dengan *decoupled weight decay* (**AdamW**).
