# 🧠 AldoosMiniNN

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/Backend-NumPy-013243?logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-yellow)

A lightweight, PyTorch-like deep learning library built from scratch using **NumPy** as the sole computational backend. Developed as part of the Neural Networks Lab (4th Year, Informatics Engineering - AI Specialization, Damascus University).

---

## 📌 Overview

**AldoosMiniNN** moves away from static, layer-based sequential architectures toward a **Dynamic Computational Graph (Define-by-Run)** paradigm. Every tensor tracks its computational history, enabling automatic differentiation (`autograd`) and support for complex topologies such as **RNN**, **LSTM**, and **CNN/VGG**.

---

## 🗺️ Roadmap & Features

- [x] **Project Structure & Git Setup**
- [ ] **Phase 1: Core Autograd Engine**
  - `Tensor` wrapper over NumPy arrays with gradient accumulation
  - `Function` base class with forward/backward passes and `weakref` cycle prevention
  - Topological sort in `backward()` and operator overloading (`+`, `-`, `*`, `**`, unary `-`)
  - `no_grad` context manager
- [ ] **Phase 2: Neural Network Modules**
  - `Parameter` and `Module` with recursive parameter tracking (`parameters()`, `train()`, `eval()`)
  - Containers: `Sequential`, `ModuleList`
  - Layers: `Linear`, `Conv2d`, `BatchNorm2d`, `MaxPool2d`, `RNNCell`, `LSTMCell`
  - Activations & Losses: `ReLU`, `Sigmoid`, `Tanh`, `Softmax`, `MSELoss`, `CrossEntropyLoss`
- [ ] **Phase 3: Optimizers**
  - `Optimizer` base class with `zero_grad()`
  - `SGD` with optional `momentum`
- [ ] **Phase 4: Data Utilities**
  - `Dataset`, `TensorDataset`, and `DataLoader` (batching, shuffling, `drop_last`)

---

## 📁 Repository Structure

```text
AldoosMiniNN/
├── aldoos_mininn/
│   ├── autograd/      # Tensor, Function, and basic math ops
│   ├── nn/            # Modules, layers, activations, and losses
│   ├── optim/         # Optimizers (SGD with momentum)
│   └── data/          # Dataset and DataLoader
├── tests/             # Unit tests and gradient checks
├── examples/          # Training examples
└── README.md
```

---

## 🚀 Quick Start (Target API)

```python
from aldoos_mininn.autograd import Tensor
from aldoos_mininn.nn import Sequential, Linear, ReLU, MSELoss
from aldoos_mininn.optim import SGD

# Build model
model = Sequential(
    Linear(10, 5),
    ReLU(),
    Linear(5, 1)
)

optimizer = SGD(model.parameters(), lr=0.01, momentum=0.9)
criterion = MSELoss()

# Training step
y_pred = model(x)
loss = criterion(y_pred, y_true)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

---

## ⚙️ Requirements

- **Python** 3.10+
- **NumPy**

---

## 👤 Author

**Alaa Aldoos**