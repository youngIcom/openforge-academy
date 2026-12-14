# Best Practices: Regularization, Hyperparameter Tuning, Pretrained Models & Transfer Learning

Building a working prototype is only half the engineering battle. Production-ready deep learning models require disciplined overfitting prevention, systematic hyperparameter search, and smart reuse of pretrained foundation models.

## Preventing Overfitting: Four Core Strategies

**Overfitting** occurs when a model memorizes training-set noise instead of generalizable patterns—showing low training loss while validation loss climbs.

### 1. Data Augmentation

Generate realistic training variations from existing examples—geometric/photometric transforms for vision, or synonym replacement, random swap, and back-translation for text. Always ensure augmentations preserve the true label.

### 2. Regularization (L1, L2 & Dropout)

- **L1 Regularization:** Adds $\lambda \sum |w_i|$ to the loss, encouraging sparse weights.
- **L2 Regularization (Weight Decay):** Adds $\lambda \sum w_i^2$ to the loss, discouraging overly large weights.
- **Dropout:** Randomly zeroes a fraction $p$ of neuron activations during training so the network cannot rely on brittle co-adaptations.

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

Monitor validation loss after each epoch, save the best checkpoint whenever validation improves, and halt training if no improvement occurs for `patience` consecutive epochs:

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
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break
```

### 4. Ensemble Methods

Combining predictions from diverse models (e.g., soft voting across Logistic Regression, Random Forest, and SVM, or averaging logits across multiple neural checkpoints) reduces variance and improves robustness.

## Hyperparameter Tuning: Grid, Random & Bayesian Search

**Hyperparameters** (learning rate, hidden width, batch size, optimizer, dropout rate) are configured before training rather than learned by backpropagation.

| Method | How It Searches | Strengths | Limitations |
| --- | --- | --- | --- |
| **Grid Search** | Evaluates every point on a fixed cartesian grid (`GridSearchCV`). | Exhaustive and reproducible for 1–2 parameters. | Exponential cost as dimensions grow (*curse of dimensionality*). |
| **Random Search** | Samples random configurations (`RandomizedSearchCV`). | Explores continuous ranges much more efficiently than grids when only a few hyperparameters dominate. | Does not learn from previous trial outcomes. |
| **Bayesian Optimization** | Builds a probabilistic surrogate model (e.g., Tree-structured Parzen Estimator in **Hyperopt** / **Optuna**) to balance exploration and exploitation. | Reaches strong configs in far fewer expensive GPU trials. | Slightly more setup overhead; sequential by default. |

```python
import numpy as np
from hyperopt import fmin, hp, tpe

def objective(params):
    # Replace with your model's validation loss calculation
    rng = np.random.default_rng(42)
    sample = rng.normal(loc=params["mean"], scale=params["std"], size=100)
    return float(np.mean(sample ** 2))

space = {
    "mean": hp.uniform("mean", -10, 10),
    "std": hp.uniform("std", 1, 5),
}
best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=100)
print("Best hyperparameters:", best)
```

## Pretrained Models & Transfer Learning

Training modern deep networks from scratch requires massive datasets and compute. **Transfer learning** reuses representations learned on billion-scale corpora (ImageNet, Wikipedia, Common Crawl) and adapts them to your specialized task with modest data.

### Extracting Semantic Embeddings with IndoBERT / BERT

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
    # Mean-pool token embeddings into a single sentence vector
    return outputs.last_hidden_state.mean(dim=1).numpy()

v1 = get_sentence_embedding("Ini adalah contoh teks dalam Bahasa Indonesia.")
v2 = get_sentence_embedding("Kalimat ini membahas pemrosesan bahasa alami.")
print("Cosine similarity:", float(cosine_similarity(v1, v2)[0][0]))
```

### Fine-Tuning a Pretrained Classifier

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

## Input Normalization & Feature Scaling

Consistent normalization speeds up convergence and prevents gradient instability:

- **Tabular features:** Fit `StandardScaler` or `MinMaxScaler` exclusively on the training split, then `.transform()` validation and test splits.
- **Images:** Scale pixel values to $[0, 1]$ or normalize using channel-wise ImageNet mean/std.
- **Text:** Normalize casing, whitespace, and punctuation cleanly—or delegate directly to the pretrained model's official tokenizer.

## Challenges, Future Directions & Learning Roadmap

Despite rapid progress, deep learning engineers actively navigate key challenges: **model interpretability**, **robustness to distribution shift and noisy data**, and **compute/energy efficiency**.

To keep sharpening your engineering skills:
1. **Build End-to-End Projects:** Move beyond toy notebooks—collect messy data, define evaluation metrics, debug errors, and deploy a demo.
2. **Strengthen Math Fundamentals:** Linear algebra, probability/statistics, and multivariable calculus unlock deeper intuition when debugging failing training runs.
3. **Read & Reproduce:** Study model cards, evaluation reports, and open-source implementations, then test one controlled hypothesis at a time.
