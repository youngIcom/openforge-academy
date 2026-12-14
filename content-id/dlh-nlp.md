# Deep Learning untuk Natural Language Processing (NLP): Klasifikasi, Sentimen & Generasi Teks

Natural Language Processing (NLP) menjembatani bahasa manusia dengan pemahaman komputasional. Model deep learning modern—mulai dari pipeline Embedding + LSTM hingga Transformer *pretrained*—telah merevolusi klasifikasi teks, analisis sentimen, dan generasi teks.

## Pipeline Prapemrosesan Teks untuk NLP

Sebelum teks mentah masuk ke jaringan saraf, pastikan langkah pembersihan dan tokenisasi diterapkan secara konsisten saat pelatihan maupun inferensi:

1. **Case Folding:** Mengubah teks menjadi huruf kecil (*lowercasing*) agar kosakata tidak terpecah karena huruf kapital.
2. **Pembersihan Tanda Baca & Noise:** Menghapus tag HTML dan simbol tak relevan, namun tetap berhati-hati menjaga kata kunci penting (seperti kata negasi *"tidak"* atau *"bukan"* pada analisis sentimen!).
3. **Stopword Removal & Stemming (Sesuai Kebutuhan):** Bermanfaat bagi model LSTM ber-kosakata kecil (misalnya memakai pustaka **Sastrawi** untuk bahasa Indonesia), sedangkan model Transformer modern (**IndoBERT/BERT**) umumnya justru bekerja paling baik *tanpa* stemming agresif.
4. **Tokenisasi & Padding:** Memetakan kata/subkata menjadi indeks integer lalu menyamakan panjang sekuens dengan `pad_sequences`.

## Text Classification Multi-Kelas dengan LSTM

**Text classification** mengelompokkan dokumen ke dalam kategori tertentu (filter spam, kategori berita, klasifikasi tiket layanan). Berikut contoh klasifikasi 3 topik bahasa Indonesia (`0 = makanan`, `1 = teknologi`, `2 = olahraga`) dengan arsitektur LSTM:

```python
import string
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

texts = [
    "Pizza di restoran ini sangat lezat",
    "Laptop terbaru ini memiliki performa yang sangat baik",
    "Tim sepak bola ini menang dalam pertandingan terakhir",
    "Sushi di tempat ini sangat enak dan segar",
    "Ponsel pintar ini memiliki baterai yang tahan lama",
    "Pemain basket ini mencetak banyak poin dalam pertandingan",
    "Roti bakar di kafe ini memiliki rasa yang unik",
    "Kamera digital ini menghasilkan foto yang tajam",
    "Atlet lari ini memenangkan medali emas perlombaan",
]
labels = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])  # 0: makanan, 1: teknologi, 2: olahraga

def preprocess_text(text: str) -> str:
    text = text.lower()
    return text.translate(str.maketrans("", "", string.punctuation))

cleaned = [preprocess_text(t) for t in texts]

tokenizer = Tokenizer(num_words=1000, oov_token="<OOV>")
tokenizer.fit_on_texts(cleaned)
sequences = tokenizer.texts_to_sequences(cleaned)
data = pad_sequences(sequences, padding="post")

X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.25, random_state=42)

# Klasifikasi multi-kelas memakai jumlah unit = jumlah kelas + softmax + sparse_categorical_crossentropy
model = Sequential([
    Embedding(input_dim=1000, output_dim=64, input_length=data.shape[1]),
    LSTM(64),
    Dense(3, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=10, verbose=0)

# Prediksi pada teks baru
sample_seq = pad_sequences(
    tokenizer.texts_to_sequences([preprocess_text("Satenya enak dan bumbunya meresap")]),
    maxlen=data.shape[1],
    padding="post",
)
pred_label = int(np.argmax(model.predict(sample_seq)[0]))
print("Prediksi kelas topik:", pred_label)
```

> **Kesalahan Umum yang Harus Dihindari:** Pastikan lapisan output dan fungsi loss sesuai jumlah kelas. Gunakan `Dense(1, activation="sigmoid")` + `binary_crossentropy` untuk klasifikasi **biner**, dan `Dense(num_classes, activation="softmax")` + `sparse_categorical_crossentropy` untuk klasifikasi **multi-kelas**.

## Analisis Sentimen (Sentiment Analysis)

**Analisis sentimen** mengekstrak opini atau polaritas emosi (positif, negatif, netral) dari ulasan pelanggan dan media sosial. Berbeda dari klasifikasi topik, **jangan menghapus kata negasi** (*tidak*, *kurang*, *bukan*) saat *stopword removal*, karena kalimat *"tidak enak"* bisa terbalik maknanya menjadi *"enak"*.

```python
import numpy as np
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

texts = [
    "Saya sangat suka makanan di restoran ini",
    "Film ini sangat mengecewakan",
    "Pemandangan dari hotel ini sangat indah",
    "Pelayanannya buruk dan makanannya tidak enak",
    "Buku ini sangat membantu saya dalam belajar",
    "Saya sangat kecewa dengan kualitas produk ini",
]
labels = np.array([1, 0, 1, 0, 1, 0])  # 1 = positif, 0 = negatif

tok = Tokenizer(num_words=2000, oov_token="<OOV>")
tok.fit_on_texts(texts)
X = pad_sequences(tok.texts_to_sequences(texts))

sentiment_model = Sequential([
    Embedding(2000, 64, input_length=X.shape[1]),
    LSTM(64),
    Dropout(0.3),
    Dense(1, activation="sigmoid"),
])
sentiment_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
sentiment_model.fit(X, labels, epochs=10, verbose=0)

# Scoring teks baru
new_seq = pad_sequences(tok.texts_to_sequences(["Saya sangat menikmati makanan di restoran ini"]), maxlen=X.shape[1])
prob = float(sentiment_model.predict(new_seq)[0][0])
print(f"Probabilitas positif: {prob:.3f} -> Label: {1 if prob > 0.5 else 0}")
```

## Text Generation & Prediksi Kata Berikutnya

**Text generation** memodelkan probabilitas bersyarat kata berikutnya berdasarkan konteks sebelumnya: $P(w_t \mid w_1, \dots, w_{t-1})$. Saat inferensi, teks dibangkitkan secara autoregresif dengan mengumpankan kata hasil prediksi kembali ke jendela konteks.

```python
import numpy as np
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

corpus = [
    "saya sedang belajar bahasa indonesia",
    "pemandangan gunung di indonesia sangat indah",
    "saya suka makan rendang dan nasi goreng",
    "indonesia memiliki berbagai macam budaya",
]

tok = Tokenizer()
tok.fit_on_texts(corpus)
vocab_size = len(tok.word_index) + 1

# Bangun pasangan sekuens n-gram (awalan -> kata berikutnya)
input_seqs = []
for line in corpus:
    token_list = tok.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        input_seqs.append(token_list[: i + 1])

max_len = max(len(s) for s in input_seqs)
padded = np.array(pad_sequences(input_seqs, maxlen=max_len, padding="pre"))
X, y = padded[:, :-1], padded[:, -1]

gen_model = Sequential([
    Embedding(vocab_size, 50, input_length=max_len - 1),
    LSTM(100, return_sequences=True),
    LSTM(100),
    Dense(100, activation="relu"),
    Dense(vocab_size, activation="softmax"),
])
gen_model.compile(loss="sparse_categorical_crossentropy", optimizer="adam")
```

### Strategi Decoding: Menghindari Pengulangan Kata

Selalu memilih kata berprobabilitas tertinggi (`np.argmax` / **greedy decoding**) sering menjebak model pada pengulangan kata (misalnya *"indah budaya budaya budaya"*). Model generasi modern memakai teknik sampling stokastik:

- **Temperature Scaling ($T$):** Membagi logit dengan $T$ sebelum softmax ($T < 1$ lebih konservatif; $T > 1$ lebih kreatif).
- **Top-$k$ Sampling:** Membatasi pemilihan acak hanya pada $k$ kata teratas.
- **Top-$p$ (Nucleus) Sampling:** Mengambil sampel dari himpunan terkecil kata yang jumlah probabilitas kumulatifnya mencapai $p$ (mis. $p = 0.9$).

## Tips Praktis NLP Bahasa Indonesia & Multibahasa

- **Gunakan Model Pretrained:** Untuk proyek nyata bahasa Indonesia, lakukan *fine-tuning* model seperti **IndoBERT** atau **IndoLEM** agar representasi semantik jauh lebih kaya dibanding melatih LSTM dari nol.
- **Tangani Dataset Tak Seimbang:** Gunakan *stratified split*, *class weighting*, atau *oversampling* jika distribusi kelas timpang.
- **Kendalikan Overfitting:** Dataset NLP berukuran kecil mudah menghafal teks latih—padukan Dropout, *weight decay*, dan *Early Stopping*.
