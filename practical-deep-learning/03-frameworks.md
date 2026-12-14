# Deep Learning Frameworks & Libraries: TensorFlow, Keras, PyTorch & Scikit-Learn

Choosing the right framework accelerates prototyping, debugging, and production deployment. This guide compares the four most common Python libraries for deep learning and neural networks, complete with end-to-end training scripts and API cheat sheets.

## Framework Landscape at a Glance

| Library | Best For | Execution Style | Key Strength |
| --- | --- | --- | --- |
| **TensorFlow** | Production pipelines, mobile/edge (TFLite), serving | Eager execution (TF 2.x) + `@tf.function` graphs | Mature deployment ecosystem, `tf.data`, TensorBoard. |
| **Keras** | Rapid prototyping & clean model composition | High-level API (bundled with TF or multi-backend Keras 3) | Minimal boilerplate (`Sequential`, `compile`, `fit`). |
| **PyTorch** | Research, custom training loops, modern LLM/CV stacks | Dynamic define-by-run computation graphs | Pythonic debugging, `autograd`, massive Hugging Face / Ultralytics ecosystem. |
| **Scikit-Learn** | Classical ML baselines & quick tabular MLPs | Fit/predict estimator API | Zero-friction preprocessing, cross-validation, and metrics. |

## TensorFlow 2.x

Developed by the Google Brain team, **TensorFlow 2** uses **Eager Execution** by default so tensor operations evaluate immediately (making debugging intuitive), while still allowing compiled graphs via `@tf.function` for GPU/TPU speed.

```python
import tensorflow as tf
from tensorflow.keras.datasets import fashion_mnist

# 1. Load & normalize Fashion-MNIST
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()
train_images = train_images / 255.0
test_images = test_images / 255.0

# 2. Build model
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10),  # raw logits
])

# 3. Compile, train, and evaluate
model.compile(
    optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
model.fit(train_images, train_labels, epochs=5)
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print(f"Test accuracy: {test_acc:.4f}")
```

**TensorFlow Best Practices:**
- Build scalable input pipelines with `tf.data.Dataset` (`cache`, `shuffle`, `batch`, `prefetch`).
- Track training curves and histograms in real time with **TensorBoard**.
- Save models in SavedModel / `.keras` format (`model.save(...)`) for reproducible deployment.

## Keras High-Level API

Keras streamlines building neural networks into five clear steps: **Import → Define Architecture → Add Layers → Compile → Fit & Evaluate**.

```python
import tensorflow as tf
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

### Essential Keras API Cheat Sheet

- `model.compile(optimizer, loss, metrics)` — Configures training loop objectives.
- `model.fit(x, y, epochs, batch_size, validation_data, callbacks)` — Runs training (supports `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`).
- `model.evaluate(x, y)` / `model.predict(x)` — Runs evaluation or inference.
- Core layers: `Dense(units, activation)`, `Conv2D(filters, kernel_size, activation)`, `MaxPooling2D(pool_size)`, `Dropout(rate)`, `BatchNormalization()`.

## PyTorch

**PyTorch** is the dominant framework in modern deep learning research and production (powering Hugging Face Transformers, Ultralytics YOLO, vLLM, and more). Its four core pillars are:

1. **Tensors:** GPU-accelerated N-dimensional arrays with a NumPy-like API.
2. **Autograd:** Automatic differentiation tracking operations to compute gradients via `loss.backward()`.
3. **`torch.nn.Module`:** Clean object-oriented base class for custom layers and models.
4. **`torch.optim`:** Optimizers (`SGD`, `Adam`, `AdamW`, `RMSprop`) and learning-rate schedulers.

```python
import torch
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn, optim

# 1. Prepare Iris dataset
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = torch.tensor(scaler.fit_transform(X_train), dtype=torch.float32)
X_test = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# 2. Define neural network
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

# 3. Training loop
for epoch in range(300):
    model.train()
    optimizer.zero_grad()
    logits = model(X_train)
    loss = criterion(logits, y_train)
    loss.backward()
    optimizer.step()

# 4. Evaluation
model.eval()
with torch.no_grad():
    preds = model(X_test).argmax(dim=1)
    acc = (preds == y_test).float().mean().item()
print(f"Test Accuracy: {acc * 100:.2f}%")
```

> **Critical PyTorch Habits:** Always call `optimizer.zero_grad()` before `loss.backward()` (otherwise gradients accumulate across steps), and switch to `model.eval()` + `with torch.no_grad():` during validation and inference so Dropout and BatchNorm behave correctly.

## Scikit-Learn for Quick Neural Baselines

While **Scikit-Learn** is not built for GPU deep learning, its `MLPClassifier` and `MLPRegressor` let you benchmark a neural baseline on tabular data in under 15 lines—while sharing the exact same preprocessing and cross-validation tools as classical models.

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

# Always fit the scaler on training data only to prevent data leakage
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
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
```

### Key `MLPClassifier` / `MLPRegressor` Parameters

- `hidden_layer_sizes`: Tuple specifying neurons per hidden layer, e.g., `(100, 50)`.
- `activation`: `'relu'` (default), `'tanh'`, `'logistic'`, or `'identity'`.
- `solver`: `'adam'` (default for large datasets), `'sgd'`, or `'lbfgs'` (fast on small datasets).
- `max_iter`: Maximum training epochs (default `200`; increase if you see `ConvergenceWarning`).
