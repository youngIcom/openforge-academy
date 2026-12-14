# Framework & Pustaka Deep Learning: TensorFlow, Keras, PyTorch & Scikit-Learn

Memilih framework yang tepat mempercepat eksperimen, debugging, hingga *deployment* produksi. Bab ini membandingkan empat pustaka Python terpopuler untuk neural network dan deep learning, lengkap dengan skrip pelatihan ujung-ke-ujung dan lembar contekan API.

## Ringkasan Ekosistem Framework

| Pustaka | Paling Cocok Untuk | Gaya Eksekusi | Keunggulan Utama |
| --- | --- | --- | --- |
| **TensorFlow** | Pipeline produksi, mobile/edge (TFLite), serving | *Eager execution* (TF 2.x) + graf `@tf.function` | Ekosistem deployment matang, `tf.data`, TensorBoard. |
| **Keras** | Prototipe cepat & definisi model yang ringkas | API tingkat tinggi (terintegrasi TF / Keras 3) | Kode sangat ringkas (`Sequential`, `compile`, `fit`). |
| **PyTorch** | Riset, loop pelatihan kustom, ekosistem LLM/CV modern | Graf komputasi dinamis (*define-by-run*) | Mudah di-debug secara Pythonic, `autograd`, ekosistem Hugging Face & Ultralytics. |
| **Scikit-Learn** | Baseline ML klasik & MLP cepat pada data tabular | API estimator `fit`/`predict` | Prapemrosesan, validasi silang, dan metrik siap pakai. |

## TensorFlow 2.x

Dikembangkan oleh tim Google Brain, **TensorFlow 2** memakai **Eager Execution** secara bawaan sehingga operasi tensor langsung dieksekusi saat didefinisikan (mudah dipahami dan di-debug), sembari tetap mendukung kompilasi graf `@tf.function` untuk performa GPU/TPU.

```python
import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist

# 1. Muat & normalisasi Fashion-MNIST
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()
train_images = train_images / 255.0
test_images = test_images / 255.0

# 2. Bangun model
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10),  # keluaran logit mentah
])

# 3. Kompilasi, latih, dan evaluasi
model.compile(
    optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
model.fit(train_images, train_labels, epochs=5)
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print(f"Akurasi Uji: {test_acc:.4f}")
```

**Praktik Terbaik TensorFlow:**
- Gunakan `tf.data.Dataset` (`cache`, `shuffle`, `batch`, `prefetch`) agar pipeline data efisien.
- Pantau kurva loss dan akurasi secara real-time dengan **TensorBoard**.
- Simpan model menggunakan format SavedModel / `.keras` (`model.save(...)`) agar siap dipakai ulang.

## API Tingkat Tinggi Keras

Keras menyederhanakan pembuatan neural network menjadi lima langkah jelas: **Import → Definisi Arsitektur → Tambah Layer → Kompilasi → Latih & Evaluasi**.

```python
from tensorflow import keras
from tensorflow.keras import layers

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
x_test = x_test.reshape(-1, 784).astype("float32") / 255.0
y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

model = keras.Sequential([
    layers.Dense(512, activation="relu", input_shape=(784,)),
    layers.Dropout(0.2),
    layers.Dense(512, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(10, activation="softmax"),
])

model.compile(
    loss="categorical_crossentropy",
    optimizer=keras.optimizers.RMSprop(),
    metrics=["accuracy"],
)
model.fit(x_train, y_train, batch_size=128, epochs=10, validation_data=(x_test, y_test))
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")
```

### Contekan API Penting Keras

- `model.compile(optimizer, loss, metrics)` — Mengatur algoritma optimasi, fungsi kerugian, dan metrik.
- `model.fit(x, y, epochs, batch_size, validation_data, callbacks)` — Melatih model (mendukung callback seperti `EarlyStopping` dan `ModelCheckpoint`).
- `model.evaluate(x, y)` / `model.predict(x)` — Menjalankan evaluasi dan prediksi.
- Lapisan inti: `Dense(units, activation)`, `Conv2D(filters, kernel_size, activation)`, `MaxPooling2D(pool_size)`, `Dropout(rate)`, `BatchNormalization()`.

## PyTorch

**PyTorch** adalah framework dominan di dunia riset maupun produksi AI modern (digunakan oleh Hugging Face Transformers, Ultralytics YOLO, vLLM, dll.). Empat pilar utamanya adalah:

1. **Tensors:** Array multidimensi ala NumPy yang dapat berjalan di GPU.
2. **Autograd:** Sistem diferensiasi otomatis yang menghitung seluruh gradien melalui `loss.backward()`.
3. **`torch.nn.Module`:** Kelas dasar berorientasi objek untuk menyusun arsitektur model secara rapi.
4. **`torch.optim`:** Koleksi optimizer (`SGD`, `Adam`, `AdamW`, `RMSprop`) dan *learning-rate scheduler*.

```python
import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn, optim

# 1. Siapkan dataset Iris
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
X_test = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# 2. Definisikan arsitektur jaringan
class IrisNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 100)
        self.fc2 = nn.Linear(100, 50)
        self.fc3 = nn.Linear(50, 3)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

model = IrisNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=0.05)

# 3. Loop pelatihan
for epoch in range(300):
    model.train()
    optimizer.zero_grad()
    logits = model(X_train)
    loss = criterion(logits, y_train)
    loss.backward()
    optimizer.step()

# 4. Evaluasi
model.eval()
with torch.no_grad():
    preds = model(X_test).argmax(dim=1)
    acc = (preds == y_test).float().mean().item()
print(f"Akurasi Uji: {acc * 100:.2f}%")
```

> **Kebiasaan Wajib di PyTorch:** Selalu panggil `optimizer.zero_grad()` sebelum `loss.backward()` agar gradien dari iterasi sebelumnya tidak menumpuk, serta aktifkan `model.eval()` dan `with torch.no_grad():` saat evaluasi agar Dropout dan BatchNorm bekerja pada mode inferensi.

## Scikit-Learn untuk Baseline Neural Cepat

Meskipun **Scikit-Learn** tidak dirancang untuk deep learning berbasis GPU, kelas `MLPClassifier` dan `MLPRegressor` sangat praktis untuk membuat *baseline* neural network pada data tabular secara cepat sembari memanfaatkan ekosistem prapemrosesan dan validasi silangnya.

```python
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

# Selalu fit scaler hanya pada data latih untuk mencegah kebocoran data (data leakage)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

clf = MLPClassifier(
    hidden_layer_sizes=(100,),
    activation="relu",
    solver="adam",
    max_iter=300,
    random_state=1,
)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
print(f"Akurasi: {accuracy_score(y_test, y_pred):.4f}")
```

### Parameter Utama `MLPClassifier` / `MLPRegressor`

- `hidden_layer_sizes`: Tuple jumlah neuron per *hidden layer*, misalnya `(100, 50)`.
- `activation`: `'relu'` (bawaan), `'tanh'`, `'logistic'`, atau `'identity'`.
- `solver`: `'adam'` (bawaan untuk data besar), `'sgd'`, atau `'lbfgs'` (cepat untuk data kecil).
- `max_iter`: Batas maksimum iterasi (bawaan `200`; tingkatkan jika muncul peringatan belum konvergen).
