# Arsitektur Model Deep Learning: MLP, CNN, RNN, LSTM, Autoencoder, GAN & Transformer

Berbagai jenis data—tabular, gambar, deret waktu, teks, hingga media generatif—memerlukan arsitektur jaringan saraf yang berbeda. Bab ini merangkum tujuh keluarga model fundamental Deep Learning lengkap dengan struktur, cuplikan kode bersih, serta tips praktiknya.

## Multilayer Perceptron (MLP)

**MLP** adalah arsitektur jaringan *feedforward* paling mendasar di mana setiap neuron terhubung penuh (*fully connected*) ke lapisan berikutnya. MLP cocok untuk data tabular serta sering dipakai sebagai lapisan kepala klasifikasi di ujung arsitektur lain.

```python
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
x_test = x_test.reshape(-1, 784).astype("float32") / 255.0
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

model = Sequential([
    Dense(64, activation="relu", input_shape=(784,)),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax"),
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, epochs=10, batch_size=32, validation_split=0.1)
loss, acc = model.evaluate(x_test, y_test)
print(f"Akurasi Uji: {acc * 100:.2f}%")  # ~97% pada MNIST
```

**Tips & Trik:**
- Gunakan inisialisasi bobot **He** untuk ReLU dan **Xavier/Glorot** untuk Sigmoid/Tanh.
- Pantau akurasi latih vs. validasi untuk mendeteksi *overfitting*; tambahkan Dropout atau regularisasi L2 bila diperlukan.

## Convolutional Neural Network (CNN)

**CNN** dirancang khusus untuk data berstruktur grid seperti citra dan video. Alih-alih langsung meratakan piksel, CNN menggeser filter kecil (*kernel*) secara spasial sehingga mempertahankan struktur lokal dan menghemat parameter lewat *weight sharing*.

- **Convolutional Layer:** Mengaplikasikan filter (mis. $3 \times 3$) untuk menghasilkan *feature map*.
- **Pooling Layer:** Menurunkan dimensi spasial (*Max Pooling* menjaga fitur terkuat) agar komputasi hemat dan lebih tahan pergeseran kecil.
- **Fully Connected Layer:** Meratakan hasil ekstraksi fitur untuk menghasilkan prediksi akhir.

```python
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.layers import Conv2D, Dense, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

(x_train, y_train), (x_test, y_test) = cifar10.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(32, 32, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax"),
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, epochs=10, batch_size=32)
```

**Tips & Trik:**
- Padukan **Batch Normalization**, **Data Augmentation**, dan **Transfer Learning** (ResNet, MobileNet, EfficientNet) jika ukuran dataset gambar terbatas.

## Recurrent Neural Network (RNN)

**RNN** dirancang untuk data sekuensial (teks, audio, deret waktu) dengan meneruskan status tersembunyi $h_{t-1}$ dari langkah sebelumnya ke langkah saat ini $t$, menggunakan bobot yang sama sepanjang waktu.

- **Kelebihan:** Mampu memproses sekuens dengan panjang bervariasi dan berbagi parameter lintas langkah waktu.
- **Keterbatasan:** Mengalami **vanishing gradient** dan kesulitan menjaga memori jangka panjang pada sekuens panjang.

```python
from tensorflow.keras.datasets import imdb
from tensorflow.keras.layers import Dense, Embedding, SimpleRNN
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences

max_features = 10000
maxlen = 500
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=max_features)
x_train = pad_sequences(x_train, maxlen=maxlen)
x_test = pad_sequences(x_test, maxlen=maxlen)

model = Sequential([
    Embedding(max_features, 32),
    SimpleRNN(32),
    Dense(1, activation="sigmoid"),
])

model.compile(optimizer="rmsprop", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(x_train, y_train, epochs=10, batch_size=128, validation_split=0.2)
```

## Long Short-Term Memory (LSTM)

**LSTM** mengatasi masalah *vanishing gradient* pada RNN biasa lewat jalur **Cell State** ($C_t$) yang dikendalikan tiga gerbang (*gates*):

1. **Forget Gate ($f_t$):** Memakai Sigmoid pada $[h_{t-1}, x_t]$ untuk memilih informasi lama di $C_{t-1}$ yang perlu dilupakan ($0$ = lupakan, $1$ = simpan).
2. **Input Gate ($i_t$ & $\tilde{C}_t$):** Sigmoid memilih dimensi yang diperbarui; Tanh menghasilkan kandidat nilai baru.
3. **Pembaruan Cell State:** $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$.
4. **Output Gate ($o_t$):** Menyaring $\tanh(C_t)$ lewat gerbang Sigmoid untuk menghasilkan output $h_t$.

```python
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.models import Sequential

# Template peramalan deret waktu (look_back = 50 langkah)
# Bentuk x_train: (jumlah_sampel, 50, 1), y_train: (jumlah_sampel,)
model = Sequential([
    LSTM(units=50, return_sequences=True, input_shape=(50, 1)),
    LSTM(units=50, return_sequences=False),
    Dense(units=25),
    Dense(units=1),
])

model.compile(optimizer="adam", loss="mean_squared_error")
# model.fit(x_train, y_train, batch_size=32, epochs=20)
```

**Tips & Trik:**
- Saat menumpuk beberapa lapisan LSTM, aktifkan `return_sequences=True` pada semua lapisan kecuali lapisan LSTM terakhir.
- Tambahkan Dropout untuk mencegah *overfitting* pada data deret waktu atau teks berukuran kecil.

## Autoencoders

**Autoencoder** mempelajari representasi fitur laten secara *unsupervised* dengan melatih jaringan merekonstruksi input-nya sendiri:

- **Encoder:** Mengompresi input $x$ menjadi kode laten berdimensi lebih rendah $z$.
- **Decoder:** Merekonstruksi $\hat{x} \approx x$ dari $z$ dengan meminimalkan *reconstruction loss* (MSE atau Binary Cross-Entropy).

### Varian & Aplikasi Utama

- **Sparse Autoencoder:** Membatasi hanya sebagian kecil neuron laten yang aktif agar representasi lebih informatif.
- **Denoising Autoencoder:** Dilatih memulihkan data bersih dari input yang diberi *noise*.
- **Variational Autoencoder (VAE):** Mempelajari distribusi probabilistik laten ($\mu, \sigma$) untuk membangkitkan sampel baru.
- **Aplikasi:** Reduksi dimensi, pembersihan *noise*, dan **deteksi anomali** (data anomali menghasilkan *reconstruction error* tinggi).

```python
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model

(x_train, _), (x_test, _) = mnist.load_data()
x_train = x_train.astype("float32").reshape(-1, 784) / 255.0
x_test = x_test.astype("float32").reshape(-1, 784) / 255.0

encoding_dim = 32  # 784 -> 32 (rasio kompresi 24,5x)
input_img = Input(shape=(784,))
encoded = Dense(encoding_dim, activation="relu")(input_img)
decoded = Dense(784, activation="sigmoid")(encoded)

autoencoder = Model(input_img, decoded)
encoder = Model(input_img, encoded)

autoencoder.compile(optimizer="adam", loss="binary_crossentropy")
autoencoder.fit(
    x_train, x_train,
    epochs=20,
    batch_size=256,
    shuffle=True,
    validation_data=(x_test, x_test),
)
```

## Generative Adversarial Networks (GANs)

**GAN** melatih dua jaringan saraf secara berlawanan dalam permainan *adversarial*:

- **Generator ($G$):** Mengubah vektor *noise* laten acak $z$ menjadi data sintetis yang berusaha meniru distribusi data asli.
- **Discriminator ($D$):** Klasifikator biner yang berusaha membedakan data asli dari data buatan Generator.

```python
import numpy as np
from tensorflow.keras.layers import BatchNormalization, Dense, Flatten, Input, LeakyReLU, Reshape
from tensorflow.keras.models import Model, Sequential

img_shape = (32, 32, 3)
noise_dim = 100

def build_generator():
    net = Sequential([
        Dense(256, input_shape=(noise_dim,)),
        LeakyReLU(0.2),
        BatchNormalization(momentum=0.8),
        Dense(512),
        LeakyReLU(0.2),
        BatchNormalization(momentum=0.8),
        Dense(1024),
        LeakyReLU(0.2),
        BatchNormalization(momentum=0.8),
        Dense(int(np.prod(img_shape)), activation="tanh"),
        Reshape(img_shape),
    ])
    z = Input(shape=(noise_dim,))
    return Model(z, net(z))

def build_discriminator():
    net = Sequential([
        Flatten(input_shape=img_shape),
        Dense(512),
        LeakyReLU(0.2),
        Dense(256),
        LeakyReLU(0.2),
        Dense(1, activation="sigmoid"),
    ])
    img = Input(shape=img_shape)
    return Model(img, net(img))
```

**Tips Stabilitas Pelatihan GAN:**
- Normalisasi piksel input ke $[-1, 1]$ agar serasi dengan aktivasi `tanh` pada Generator.
- Gunakan **LeakyReLU** dan **Batch Normalization** untuk menjaga aliran gradien.
- Jaga keseimbangan laju pelatihan $G$ dan $D$ agar salah satu tidak terlalu cepat mendominasi.

## Transformers & Self-Attention

**Transformer** menggantikan konvolusi dan rekurensi pada pemodelan sekuens dengan mekanisme **Self-Attention**, yang menghitung keterkaitan antar seluruh token secara paralel tanpa terhambat jarak antar kata.

- **Enkoder:** Terdiri dari *Multi-Head Self-Attention* + *Feed-Forward Network* dengan *residual connection* dan *Layer Normalization* (dipakai pada **BERT**, RoBERTa).
- **Dekoder:** Menambahkan *Masked Self-Attention* (untuk generasi autoregresif) serta *Cross-Attention* ke enkoder bila berbentuk *encoder-decoder* (dipakai pada **GPT**, T5, Llama).

```python
import torch
from transformers import BertForSequenceClassification, BertTokenizer

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

sentences = ["This is a positive sentence.", "This is a negative sentence."]
inputs = tokenizer(sentences, padding=True, truncation=True, max_length=512, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

print(probs)
```

**Tips & Trik:**
- Pilih keluarga model sesuai tugas: *encoder-only* (**BERT/RoBERTa/IndoBERT**) untuk klasifikasi/NER, *decoder-only* (**GPT/Llama**) untuk generasi teks, *encoder-decoder* (**T5/BART**) untuk terjemahan/ringkasan.
- Selalu lakukan *fine-tuning* pada dataset target dan perhatikan batas panjang token (misalnya 512 token untuk BERT standar).
