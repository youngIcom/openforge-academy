# Foundations of Deep Learning: Neural Networks, Activations, Loss & Optimizers

Deep Learning is a subfield of Artificial Intelligence that uses multi-layered mathematical models called neural networks to automatically extract hierarchical representations from raw data—eliminating the need for manual feature engineering in traditional machine learning.

## What Is Deep Learning & Historical Milestones

The term **deep** refers to stacking multiple hidden layers of interconnected nodes (neurons). Each layer performs simple linear and non-linear transformations, progressively learning richer features—from edges and textures in early vision layers to complete objects in deeper layers.

| Era | Milestone | Impact |
| --- | --- | --- |
| **1940s–1950s** | Artificial neuron & Perceptron concepts | Established the mathematical inspiration from biological neural networks. |
| **1986** | Rediscovery & popularization of **Backpropagation** | Enabled efficient gradient computation across hidden layers so multi-layer networks could actually be trained. |
| **2012** | **AlexNet (CNN)** wins ImageNet | Demonstrated the decisive advantage of deep networks trained on GPUs for computer vision at scale. |
| **2017–Present** | **Transformers** & Foundation Models | Unified NLP, vision, speech, and multimodal AI with self-attention architectures. |

### Everyday Real-World Applications

- **Speech Recognition:** Virtual assistants (Google Assistant, Siri, Alexa) convert spoken audio waves into commands.
- **Computer Vision & Face Recognition:** Automated photo tagging, biometric unlock (Face ID), medical imaging, and industrial defect inspection.
- **Machine Translation:** Neural Machine Translation (e.g., Google Translate) models sentence context across languages.
- **Recommendation Systems:** Personalized product, video, and music feeds (Amazon, Netflix, Spotify).
- **Autonomous Vehicles & Robotics:** Real-time perception, lane tracking, obstacle avoidance, and robotic grasping.

## Anatomy of a Neural Network

A feedforward neural network consists of three core layer groups:

1. **Input Layer:** Receives raw input features. Each neuron corresponds to one feature (e.g., 784 neurons for a flattened $28 \times 28$ grayscale image).
2. **Hidden Layer(s):** One or more intermediate layers between input and output. Depth (number of layers) and width (neurons per layer) determine the model's representational capacity.
3. **Output Layer:** Produces the final prediction—typically $K$ neurons for $K$-class classification, or 1 neuron for binary classification or regression.

```text
  Input Layer             Hidden Layer(s)              Output Layer
  +--------+   W, b       +--------------+   W, b      +----------+
  | x1..xn | -----------> |  z = Wx + b  | ----------> |  y_hat   |
  +--------+              |  a = f(z)    |             +----------+
                          +--------------+
```

### Forward Propagation, Weights, Bias & Learning Rate

- **Forward Propagation:** Data flows forward from the input layer through each hidden layer to the output. Every neuron computes a weighted sum of inputs plus a **bias** term ($z = \mathbf{w}^\top \mathbf{x} + b$), then applies an **activation function** ($a = f(z)$). Bias ensures a neuron can still activate even when all inputs are zero.
- **Learning Rate ($\eta$):** Controls the step size during weight updates. Too small causes painfully slow convergence; too large causes the optimizer to overshoot the minimum and diverge.

## Activation Functions

Without non-linear activation functions, stacking multiple linear layers collapses into a single linear transformation. Choosing the right activation directly affects gradient flow and training stability.

| Activation | Formula | Output Range | Pros | Cons / Watch-outs |
| --- | --- | --- | --- | --- |
| **Sigmoid** | $\sigma(x) = \frac{1}{1 + e^{-x}}$ | $(0, 1)$ | Interpretable as probability (great for binary output layer). | Suffers from **vanishing gradients** for large $|x|$; outputs not zero-centered. |
| **Tanh** | $\tanh(x) = 2\sigma(2x) - 1$ | $(-1, 1)$ | Zero-centered; handles negative inputs better than Sigmoid. | Still suffers from vanishing gradients in saturation regions. |
| **ReLU** | $\text{ReLU}(x) = \max(0, x)$ | $[0, \infty)$ | Fast to compute; mitigates vanishing gradients for $x > 0$; default choice for hidden layers. | **Dying ReLU problem:** neurons stuck at $x \le 0$ produce zero gradient and stop learning. |
| **Leaky ReLU** | $\text{LReLU}(x) = \max(0.01x, x)$ | $(-\infty, \infty)$ | Keeps a small non-zero slope for $x < 0$, fixing dying ReLU. | Slight sensitivity to noisy negative activations; introduces slope hyperparameter $\alpha$. |
| **Softmax** | $\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$ | $(0, 1)$, sums to $1$ | Converts raw logits into a valid multi-class probability distribution. | Used in the **output layer** for multi-class classification, not in hidden layers. |

## Cost Functions (Loss Functions)

A **cost function** (or **loss function**) quantifies how far the model's predictions $\hat{y}$ deviate from the ground truth $y$. Training is the optimization problem of minimizing this loss.

### Mean Squared Error (MSE)

Standard loss for **regression** tasks, penalizing large errors quadratically:

$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$

### Binary Cross-Entropy (Log Loss)

Standard loss for **binary classification** ($y_i \in \{0, 1\}$, $\hat{y}_i \in (0, 1)$). Confident wrong predictions incur a heavy logarithmic penalty:

$$\mathcal{L}_{\text{BCE}} = -\frac{1}{n} \sum_{i=1}^{n} \Big( y_i \log(\hat{y}_i) + (1 - y_i)\log(1 - \hat{y}_i) \Big)$$

### Categorical Cross-Entropy

Standard loss for **multi-class classification** across $K$ classes:

$$\mathcal{L}_{\text{CE}} = -\frac{1}{n} \sum_{i=1}^{n} \sum_{k=1}^{K} y_{i,k} \log(\hat{y}_{i,k})$$

## Backpropagation Step by Step

**Backpropagation** is the backbone algorithm that computes how much each weight and bias contributed to the final loss using the chain rule of calculus:

1. **Forward Pass:** Feed a batch of inputs through the network and cache intermediate activations.
2. **Compute Loss:** Compare predicted outputs $\hat{y}$ with true labels $y$ using the chosen cost function.
3. **Backward Pass:** Propagate gradients backward from the output layer to the input layer, computing $\frac{\partial \mathcal{L}}{\partial W}$ and $\frac{\partial \mathcal{L}}{\partial b}$ for every layer.
4. **Update Parameters:** Step each weight and bias in the opposite direction of its gradient scaled by the learning rate $\eta$.

> **Activation Choice Matters:** Because backpropagation multiplies gradients by the derivative of each activation function at every layer, saturating activations like Sigmoid or Tanh can shrink gradients exponentially across many layers (**vanishing gradient problem**). ReLU-family activations avoid this for positive pre-activations.

## Optimization Algorithms

Optimizers decide *how* gradients are turned into parameter updates. Think of minimizing a loss surface as descending a mountain in dense fog—you can only feel the local slope beneath your feet.

### 1. Batch Gradient Descent

Computes the exact gradient over the entire dataset per step:

$$w \leftarrow w - \eta \nabla J(w)$$

- **Pros:** Smooth, deterministic convergence.
- **Cons:** Slow and memory-intensive on large datasets; can stall in flat regions or local minima.

### 2. Stochastic Gradient Descent (SGD)

Updates weights using **one training example** $(x^{(i)}, y^{(i)})$ at a time:

$$w \leftarrow w - \eta \nabla J\big(w;\, x^{(i)}, y^{(i)}\big)$$

- **Pros:** Fast per-step updates; noisy steps can help escape shallow local minima.
- **Cons:** High variance / noisy loss trajectory; underutilizes vectorized GPU hardware.

### 3. Mini-Batch Gradient Descent

Computes gradients on small batches of size $n$ (e.g., 32, 64, 256):

$$w \leftarrow w - \eta \nabla J\big(w;\, x^{(i:i+n)}, y^{(i:i+n)}\big)$$

- **Pros:** Best of both worlds—stable convergence plus full GPU/CPU SIMD parallelism.
- **Cons:** Requires tuning the `batch_size` hyperparameter.

### 4. SGD with Momentum

Accumulates an exponentially decaying velocity $v$ of past gradients—like riding a bicycle downhill that coasts smoothly over small bumps:

$$v \leftarrow \beta v - \eta \nabla J(w)$$
$$w \leftarrow w + v$$

- **Pros:** Accelerates through consistent directions and dampens oscillations across ravines.
- **Cons:** Adds the momentum hyperparameter $\beta$ (commonly `0.9`).

### 5. Adam (Adaptive Moment Estimation)

Combines **momentum** (first moment $m$) with **per-parameter adaptive learning rates** (second moment $v$) and bias correction:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1)\nabla J(w)$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2)(\nabla J(w))^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
$$w \leftarrow w - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$$

- **Pros:** Fast convergence, memory-efficient, works well out-of-the-box with defaults ($\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$).
- **Cons:** Slightly more hyperparameters and memory per weight than plain SGD; sometimes benefits from decoupled weight decay (**AdamW**).
