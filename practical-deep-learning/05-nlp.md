# Deep Learning for Natural Language Processing: Classification, Sentiment & Text Generation

Natural Language Processing (NLP) bridges human language and machine understanding. Modern deep learning models—from Embedding + LSTM pipelines to pretrained Transformers—have transformed topic classification, sentiment analysis, and text generation.

## Text Preprocessing Pipeline for NLP

Before feeding raw text into a neural network, clean and tokenize it consistently for both training and inference:

1. **Case Normalization:** Lowercase text (for uncased models) to reduce vocabulary fragmentation.
2. **Noise & Punctuation Removal:** Strip HTML tags, stray symbols, or irrelevant punctuation while keeping domain-critical tokens (e.g., negation words like *"not"* or *"tidak"* in sentiment tasks!).
3. **Stopword Removal & Stemming (Task-Dependent):** Useful for classical or small-vocabulary LSTM models (e.g., **Sastrawi** for Indonesian stemming/stopwords), though modern subword Transformers (BERT/IndoBERT) generally work best *without* aggressive stemming or stopword stripping.
4. **Tokenization & Sequence Padding:** Map words/subwords to integer IDs and pad batches to a fixed length (`pad_sequences`).

## Multi-Class Text Classification with LSTM

**Text classification** assigns documents into predefined categories (spam detection, news tagging, support ticket routing). Below is a clean multi-class LSTM workflow for 3 topic categories (`0 = food`, `1 = technology`, `2 = sports`):

```python
import string
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

texts = [
    "The pizza at this restaurant is delicious",
    "This new laptop delivers impressive performance",
    "The football team won the final match",
    "Fresh sushi and warm ramen at the night market",
    "This smartphone features an all-day battery",
    "The basketball player scored thirty points",
    "Sweet pastries and artisan bread at the bakery",
    "The mirrorless camera captures razor-sharp photos",
    "The sprinter won a gold medal in the championship",
]
labels = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])  # 0: food, 1: tech, 2: sports

def clean_text(text: str) -> str:
    text = text.lower()
    return text.translate(str.maketrans("", "", string.punctuation))

cleaned = [clean_text(t) for t in texts]

tokenizer = Tokenizer(num_words=1000, oov_token="<OOV>")
tokenizer.fit_on_texts(cleaned)
sequences = tokenizer.texts_to_sequences(cleaned)
data = pad_sequences(sequences, padding="post")

X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.25, random_state=42)

# Multi-class classification uses num_classes units + softmax + sparse_categorical_crossentropy
model = Sequential([
    Embedding(input_dim=1000, output_dim=64, input_length=data.shape[1]),
    LSTM(64),
    Dense(3, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=10, verbose=0)

# Inference on unseen text
sample = pad_sequences(tokenizer.texts_to_sequences([clean_text("The grilled satay is tasty")]), maxlen=data.shape[1], padding="post")
pred_class = int(np.argmax(model.predict(sample)[0]))
print("Predicted topic ID:", pred_class)
```

> **Common Bug to Avoid:** Always match the final layer and loss to your number of classes. Use `Dense(1, activation="sigmoid")` + `binary_crossentropy` for **binary** tasks, and `Dense(num_classes, activation="softmax")` + `sparse_categorical_crossentropy` for **multi-class** tasks.

## Sentiment Analysis

**Sentiment analysis** extracts subjective polarity (positive, negative, neutral) from reviews, social media, and customer feedback. Unlike topic classification, **never remove negation words** (*not*, *never*, *tidak*, *bukan*) during stopword filtering, because flipping *"not good"* into *"good"* reverses the true sentiment.

```python
import numpy as np
from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

reviews = [
    "I really love the food at this restaurant",
    "This movie was deeply disappointing",
    "The hotel view is breathtaking",
    "Poor customer service and cold meals",
    "This handbook helped me learn fast",
    "Very unhappy with the broken package",
]
sentiments = np.array([1, 0, 1, 0, 1, 0])  # 1 = positive, 0 = negative

tok = Tokenizer(num_words=2000, oov_token="<OOV>")
tok.fit_on_texts(reviews)
X = pad_sequences(tok.texts_to_sequences(reviews))

sentiment_model = Sequential([
    Embedding(2000, 64, input_length=X.shape[1]),
    LSTM(64),
    Dropout(0.3),
    Dense(1, activation="sigmoid"),
])
sentiment_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
sentiment_model.fit(X, sentiments, epochs=10, verbose=0)

# Predict probability and threshold at 0.5
new_seq = pad_sequences(tok.texts_to_sequences(["I enjoyed the meal very much"]), maxlen=X.shape[1])
prob = float(sentiment_model.predict(new_seq)[0][0])
print(f"Positive probability: {prob:.3f} -> Label: {1 if prob > 0.5 else 0}")
```

## Text Generation & Next-Token Prediction

**Text generation** models the conditional probability of the next token given preceding context: $P(w_t \mid w_1, \dots, w_{t-1})$. During inference, the model generates text autoregressively—appending each predicted token back into the context window.

```python
import numpy as np
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

corpus = [
    "deep learning models learn representations from data",
    "neural networks use gradient descent to minimize loss",
    "transformers rely on self attention mechanisms",
    "convolutional layers excel at spatial image features",
]

tok = Tokenizer()
tok.fit_on_texts(corpus)
vocab_size = len(tok.word_index) + 1

# Build n-gram training sequences (prefix -> next word)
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

### Decoding Strategies: Avoiding Repetitive Loops

Always picking the single highest-probability word (`np.argmax`, called **greedy decoding**) frequently causes models to fall into repetitive loops (e.g., *"beautiful culture culture culture"*). Modern language generators use stochastic decoding instead:

- **Temperature Scaling ($T$):** Divides logits by $T$ before softmax ($T < 1$ makes output sharper/safer; $T > 1$ increases creativity).
- **Top-$k$ Sampling:** Restricts sampling to the $k$ most likely tokens.
- **Top-$p$ (Nucleus) Sampling:** Samples from the smallest set of tokens whose cumulative probability exceeds $p$ (e.g., $p = 0.9$).

## Practical NLP Tips for Multilingual & Indonesian Tasks

- **Use Pretrained Language Models:** For real-world tasks, fine-tune pretrained Transformers (**BERT**, **RoBERTa**, or **IndoBERT** / **IndoLEM** for Indonesian) instead of training LSTMs from scratch on small datasets.
- **Handle Class Imbalance:** Use stratified splits, class weights, or oversampling when minority sentiment/topic classes are scarce.
- **Regularize Aggressively:** Small NLP corpora overfit quickly—combine Dropout, weight decay, and Early Stopping.
