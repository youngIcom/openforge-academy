# Best Practices: Regularisasi, Hyperparameter Tuning, Pretrained Models & Transfer Learning

Membuat prototipe model yang bisa berjalan hanyalah separuh perjalanan rekayasa. Model deep learning yang siap dipakai di dunia nyata membutuhkan pencegahan *overfitting* yang disiplin, pencarian *hyperparameter* sistematis, serta pemanfaatan model *pretrained*.

## Menghindari Overfitting: Empat Strategi Utama

**Overfitting** terjadi ketika model terlalu menghafal data latih beserta deraunya sehingga buruk pada data baru—ditandai *train loss* terus turun sementara *validation loss* mulai naik.

### 1. Memperbanyak Data (Data Augmentation)

Menciptakan variasi data baru dari sampel yang ada—transformasi geometris/pencahayaan pada visi komputer, atau *synonym replacement*, *random swap*, dan *back-translation* pada NLP. Pastikan transformasi tidak mengubah makna label aslinya.

### 2. Regularisasi (L1, L2 & Dropout)

- **L1 Regularization:** Menambahkan penalti $\lambda \sum |w_i|$ pada fungsi loss untuk mendorong bobot menjadi jarang (*sparse*).
- **L2 Regularization (Weight Decay):** Menambahkan penalti $\lambda \sum w_i^2$ agar bobot tidak membengkak.
- **Dropout:** Mematikan sebagian neuron secara acak sebesar probabilitas $p$ selama pelatihan sehingga jaringan tidak bergantung pada satu jalur neuron saja.

```python
import torch
from torch import nn

class RegularizedLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim, n_layers=2, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=n_layers,
            batch_first=True, dropout=dropout if n_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, token_ids):
        embedded = self.embedding(token_ids)
        _, (hidden, _) = self.lstm(embedded)
        return self.fc(self.dropout(hidden[-1]))
```

### 3. Early Stopping

Pantau *validation loss* di akhir tiap epoch, simpan bobot terbaik (`best_model.pt`) setiap kali skor membaik, dan hentikan pelatihan otomatis jika tidak ada perbaikan selama `patience` epoch berturut-turut:

```python
best_val_loss = float("inf")
patience = 3
counter = 0

for epoch in range(100):
    train_loss = run_train_epoch(model, train_loader)
    val_loss = run_val_epoch(model, val_loader)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pt")
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            print(f"Early stopping aktif di epoch {epoch + 1}")
            break
```

### 4. Ensemble Methods

Menggabungkan prediksi beberapa model berbeda (misalnya *soft voting* antara Logistic Regression, Random Forest, dan SVM, atau merata-ratakan logit beberapa checkpoint neural network) untuk menekan varians dan meningkatkan kestabilan.

## Hyperparameter Tuning: Grid Search, Random Search & Bayesian Optimization

**Hyperparameter** (learning rate, jumlah layer/neuron, batch size, optimizer, dropout rate) disetel sebelum pelatihan dan tidak dipelajari lewat backpropagation.

| Metode | Cara Pencarian | Kelebihan | Keterbatasan |
| --- | --- | --- | --- |
| **Grid Search** | Mencoba seluruh kombinasi pada grid tetap (`GridSearchCV`). | Sistematis dan mudah direproduksi untuk 1–2 parameter. | Biaya komputasi melonjak eksponensial seiring bertambahnya parameter. |
| **Random Search** | Memilih kombinasi acak (`RandomizedSearchCV`). | Jauh lebih efisien mengeksplorasi rentang kontinu saat hanya beberapa parameter yang dominan. | Tidak belajar dari hasil percobaan sebelumnya. |
| **Bayesian Optimization** | Memakai model probabilistik (*surrogate model*, mis. TPE di **Hyperopt** / **Optuna**) untuk menyeimbangkan eksplorasi & eksploitasi. | Menemukan konfigurasi unggul dalam jumlah eksperimen GPU jauh lebih sedikit. | Konfigurasi sedikit lebih kompleks; sifatnya sekuensial secara bawaan. |

```python
import numpy as np
from hyperopt import fmin, hp, tpe

def objective(params):
    # Ganti dengan perhitungan validation loss model Anda
    rng = np.random.default_rng(42)
    sample = rng.normal(loc=params["mean"], scale=params["std"], size=100)
    return float(np.mean(sample ** 2))

space = {
    "mean": hp.uniform("mean", -10, 10),
    "std": hp.uniform("std", 1, 5),
}
best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=100)
print("Hyperparameter terbaik:", best)
```

## Pretrained Models & Transfer Learning

Melatih model deep learning modern dari nol menuntut dataset dan komputasi raksasa. **Transfer learning** memanfaatkan pengetahuan dari model *pretrained* (yang dilatih di ImageNet, Wikipedia, atau Common Crawl) lalu menyesuaikannya pada tugas spesifik Anda.

### Ekstraksi Embedding Semantik dengan IndoBERT

```python
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import BertModel, BertTokenizer

model_name = "indobenchmark/indobert-base-p1"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name)
model.eval()

def get_sentence_embedding(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    # Mean-pooling embedding token menjadi satu vektor kalimat
    return outputs.last_hidden_state.mean(dim=1).numpy()

v1 = get_sentence_embedding("Ini adalah contoh teks dalam Bahasa Indonesia.")
v2 = get_sentence_embedding("Kalimat ini membahas pemrosesan bahasa alami.")
print("Cosine similarity:", float(cosine_similarity(v1, v2)[0][0]))
```

### Fine-Tuning Klasifikator dengan IndoBERT

```python
import torch
from torch.optim import AdamW
from transformers import BertForSequenceClassification, BertTokenizer

model_name = "indobenchmark/indobert-base-p1"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

texts = ["Produk ini sangat bagus!", "Pengemasan buruk dan barang rusak."]
labels = torch.tensor([1, 0])

batch = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
optimizer = AdamW(model.parameters(), lr=2e-5)

model.train()
for epoch in range(3):
    optimizer.zero_grad()
    outputs = model(**batch, labels=labels)
    outputs.loss.backward()
    optimizer.step()
```

## Normalisasi Input & Penskalaan Fitur

Normalisasi yang konsisten mempercepat konvergensi dan menjaga stabilitas gradien:

- **Data tabular:** Lakukan `fit_transform` dengan `StandardScaler`/`MinMaxScaler` hanya pada data latih, lalu `.transform()` pada data validasi dan uji.
- **Gambar:** Skala piksel ke $[0, 1]$ atau normalisasi dengan rata-rata & standar deviasi kanal ImageNet.
- **Teks:** Lakukan *lowercasing* dan pembersihan seperlunya, atau serahkan langsung ke tokenizer resmi model *pretrained*.

## Tantangan, Masa Depan & Peta Jalan Belajar

Di balik kemajuan pesatnya, praktisi deep learning terus menghadapi tantangan besar: **interpretabilitas model**, **ketahanan terhadap data berderau dan perubahan distribusi**, serta **efisiensi komputasi dan energi**.

Langkah lanjutan untuk mengasah kemampuan:
1. **Kerjakan Proyek Nyata:** Jangan berhenti di notebook contoh—kumpulkan data nyata, rancang metrik evaluasi, lakukan analisis error, dan bangun demo.
2. **Perkuat Fondasi Matematika:** Aljabar linear, statistika/probabilitas, dan kalkulus multivariabel sangat membantu saat mendiagnosis kegagalan pelatihan.
3. **Kode & Eksperimen Terukur:** Biasakan mengubah satu variabel per eksperimen dan membandingkan hasilnya secara objektif.
