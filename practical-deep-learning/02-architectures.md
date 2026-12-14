# Deep Learning Architectures: MLP, CNN, RNN, LSTM, Autoencoders, GANs & Transformers

Different data modalities—tabular vectors, images, time series, text, and generative media—demand specialized neural architectures. This chapter provides a practical blueprint of the seven foundational deep learning model families with clean code templates and engineering tips.

## Multilayer Perceptron (MLP)

An **MLP** is the most fundamental dense feedforward network, connecting every neuron in one layer to every neuron in the next. It excels on structured/tabular data and serves as the classification head inside larger architectures.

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
print(f"Test Accuracy: {acc * 100:.2f}%")  # ~97% on MNIST
```

**Engineering Tips:**
- Use **He initialization** with ReLU and **Xavier/Glorot** with Tanh/Sigmoid.
- Monitor train vs. validation accuracy to spot overfitting early; add Dropout or L2 weight decay as needed.

## Convolutional Neural Network (CNN)

**CNNs** are purpose-built for grid-structured data (images, spectrograms, video frames). Instead of flattening pixels immediately, they slide small learnable kernels across spatial dimensions to preserve locality and share weights.

- **Convolutional Layer:** Applies learnable filters (e.g., $3 \times 3$) to produce spatial feature maps.
- **Pooling Layer:** Downsamples feature maps (Max Pooling retains the strongest local activations) to reduce compute and add slight translation invariance.
- **Fully Connected Head:** Flattens pooled features to produce class probabilities.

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

**Engineering Tips:**
- Combine **Batch Normalization**, **Data Augmentation**, and **Transfer Learning** (ResNet, MobileNet, EfficientNet) when training data is limited.

## Recurrent Neural Network (RNN)

**RNNs** process sequential data (text, audio, sensor streams) by passing a hidden state $h_{t-1}$ from the previous time step into the current step $t$, sharing weights across time.

- **Strengths:** Handles variable-length sequences with parameter sharing across steps.
- **Limitations:** Suffers from **vanishing gradients** over long sequences, making long-range memory difficult.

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

**LSTMs** solve the vanilla RNN vanishing-gradient problem by introducing a dedicated **Cell State** ($C_t$) highway regulated by three learnable gates:

1. **Forget Gate ($f_t$):** Uses Sigmoid on $[h_{t-1}, x_t]$ to decide which old memories in $C_{t-1}$ to discard ($0$ = forget, $1$ = keep).
2. **Input Gate ($i_t$ & $\tilde{C}_t$):** Sigmoid selects which dimensions to update; Tanh proposes new candidate values.
3. **Cell State Update:** $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$.
4. **Output Gate ($o_t$):** Filters $\tanh(C_t)$ through a Sigmoid gate to emit the next hidden state $h_t$.

```python
import numpy as np
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.models import Sequential

# Time-series forecasting template (look_back = 50 time steps)
# X_train shape: (num_samples, 50, 1), y_train shape: (num_samples,)
model = Sequential([
    LSTM(units=50, return_sequences=True, input_shape=(50, 1)),
    LSTM(units=50, return_sequences=False),
    Dense(units=25),
    Dense(units=1),
])

model.compile(optimizer="adam", loss="mean_squared_error")
# model.fit(x_train, y_train, batch_size=32, epochs=20)
```

**Engineering Tips:**
- When stacking multiple LSTM layers, set `return_sequences=True` on all layers except the final recurrent layer.
- Apply `dropout` / `recurrent_dropout` to curb overfitting on small time-series or NLP datasets.

## Autoencoders

An **Autoencoder** learns a compact latent representation in an unsupervised manner by training to reconstruct its own input:

- **Encoder:** Compresses input $x$ into a lower-dimensional latent bottleneck $z$.
- **Decoder:** Reconstructs $\hat{x} \approx x$ from $z$ by minimizing reconstruction loss (e.g., MSE or Binary Cross-Entropy).

### Common Variants & Use Cases

- **Sparse Autoencoder:** Penalizes active latent neurons to encourage compact, disentangled features.
- **Denoising Autoencoder:** Trained to reconstruct clean inputs from corrupted/noisy inputs.
- **Variational Autoencoder (VAE):** Learns a probabilistic latent distribution ($\mu, \sigma$) enabling generative sampling.
- **Applications:** Dimensionality reduction, denoising, and **anomaly detection** (anomalies produce unusually high reconstruction error).

```python
import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model

(x_train, _), (x_test, _) = mnist.load_data()
x_train = x_train.astype("float32").reshape(-1, 784) / 255.0
x_test = x_test.astype("float32").reshape(-1, 784) / 255.0

encoding_dim = 32  # 784 -> 32 (24.5x compression)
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

**GANs** pit two neural networks against each other in a minimax game:

- **Generator ($G$):** Maps random latent noise $z$ to synthetic data samples designed to look authentic.
- **Discriminator ($D$):** Binary classifier trained to distinguish real samples from generator fakes.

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

**GAN Stability Tips:**
- Normalize image pixels to $[-1, 1]$ to match the generator's `tanh` output.
- Prefer **LeakyReLU** and **Batch Normalization** to keep gradients flowing and avoid mode collapse.
- Balance $G$ and $D$ update schedules so neither network completely overpowers the other.

## Transformers & Self-Attention

**Transformers** replaced recurrence and convolution for sequence modeling with **Self-Attention**, which computes pairwise interactions across all tokens simultaneously—capturing long-range dependencies in parallel regardless of distance.

- **Encoder Stack:** Multi-Head Self-Attention + Feed-Forward Network with residual connections and Layer Normalization (used in **BERT**, RoBERTa).
- **Decoder Stack:** Adds Masked Self-Attention (for autoregressive generation) and optional Encoder–Decoder Cross-Attention (used in **GPT**, T5, Llama).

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

**Engineering Tips:**
- Choose the right pretrained family: encoder-only (**BERT/RoBERTa/IndoBERT**) for classification/NER, decoder-only (**GPT/Llama**) for generation, encoder-decoder (**T5/BART**) for translation/summarization.
- Always fine-tune the classification head on downstream task data and respect token limits (e.g., 512 tokens for standard BERT).
