# Neural Networks — Customer Tier Classification

## Classification

This project is a **supervised multi-class classification** solution. The goal is to automatically assign customers to one of three service tiers — **premium**, **medium**, or **basic** — based on their personal and demographic profile.

The context simulates a real-world business scenario where a company needs to segment its customer base to tailor product offers, pricing, or services. Instead of applying manual rules, a neural network learns the patterns that define each tier from labeled training examples and uses that knowledge to classify new, unseen customers.

---

## Problem

Given a customer's profile, the system must predict which tier they belong to:

| Tier | Description |
|---|---|
| `premium` | High-value profile (e.g., specific age, location, color preference) |
| `medium` | Mid-range profile |
| `basic` | Entry-level profile |

Each customer is described by **7 numerical features**, since neural networks only understand numbers. Categorical data (color preference, city) is converted using **one-hot encoding**, and continuous data (age) is **min-max normalized** to the `[0, 1]` range.

### Input Features (7 dimensions)

| # | Feature | Type | Encoding |
|---|---|---|---|
| 0 | Age | Continuous | `(age - 25) / (40 - 25)` |
| 1 | Color: blue | Binary | one-hot |
| 2 | Color: red | Binary | one-hot |
| 3 | Color: green | Binary | one-hot |
| 4 | Location: São Paulo | Binary | one-hot |
| 5 | Location: Rio | Binary | one-hot |
| 6 | Location: Curitiba | Binary | one-hot |

### Output (3 classes — one-hot encoded)

| Index | Class | Encoding |
|---|---|---|
| 0 | premium | `[1, 0, 0]` |
| 1 | medium | `[0, 1, 0]` |
| 2 | basic | `[0, 0, 1]` |

---

## Tech Stack

| Technology | Version | Purpose |
|---|---|---|
| [Python](https://www.python.org/) | 3.10+ | Programming language |
| [uv](https://docs.astral.sh/uv/) | latest | Fast Python package manager |
| [TensorFlow](https://www.tensorflow.org/) | 2.20+ | Neural network training and inference |
| [Keras](https://keras.io/) | 3.12+ | High-level neural network API |

---

## Model Architecture

The model is a **Sequential Neural Network** with two fully connected (Dense) layers:

```
Input (7 features)
        │
        ▼
┌─────────────────────────────┐
│  Dense Layer                │
│  Units:      80-100 neurons │
│  Activation: ReLU           │
│  Input Shape: [7]           │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  Dense Layer (Output)       │
│  Units:      3 neurons      │
│  Activation: Softmax        │
└─────────────────────────────┘
        │
        ▼
Output: [p_premium, p_medium, p_basic]
```

### Configuration

| Parameter | Value | Reason |
|---|---|---|
| Optimizer | `Adam` | Adaptive learning rate; efficient and reliable for small datasets |
| Loss | `categorical_crossentropy` | Standard loss for multi-class classification |
| Metric | `accuracy` | Measures percentage of correct predictions |
| Epochs | `100` | Full passes over the training data |
| Random Seed | `42` | Ensures reproducible results |

**ReLU** (Rectified Linear Unit) is used in the hidden layer as a non-linear filter: it passes positive activations through and zeroes out negative ones, allowing the network to learn complex patterns.

**Softmax** in the output layer converts raw scores into a probability distribution across the 3 classes, where all values sum to 1.0.

---

## Project Structure

```
ml_user_classifierPy/
├── main.py                 # Entry point
├── pyproject.toml          # Project dependencies
├── README.md               # This file
├── app/
│   └── pipeline.py         # Orchestrates the ML pipeline
├── core/
│   ├── config.py          # Training configuration
│   ├── constants.py       # Model constants
│   └── labels.py          # Label definitions
├── data/
│   ├── dataset.py         # Dataset creation
│   └── normalization.py   # Feature normalization
├── inference/
│   └── predictor.py       # Prediction logic
├── model/
│   └── network.py         # Neural network architecture
├── training/
│   └── trainer.py         # Training logic
└── utils/
    └── seed.py            # Random seed utilities
```

---

## How to Execute

### Prerequisites

- [Python](https://www.python.org/) 3.10 or higher
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- Git

### 1. Clone the repository

```bash
git clone <repository-url>
cd ml_user_classifierPy
```

### 2. Install uv (if not already installed)

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or using pip
pip install uv
```

### 3. Install dependencies

If you already have uv installed, simply run:

```bash
# Creates virtual environment and installs all dependencies automatically
uv sync
```

This command will:
- Create a `.venv` virtual environment (if it doesn't exist)
- Install all project dependencies from `pyproject.toml`
- Lock dependencies for reproducibility

**Alternative (manual setup):**

```bash
# Create and activate virtual environment
uv venv
source .venv/bin/activate  # On macOS/Linux
# .venv\Scripts\activate   # On Windows

# Install dependencies
uv pip install -e .
```

### 4. Run

```bash
# With uv (recommended)
uv run python main.py

# Or if you activated the virtual environment
python main.py
```

### Expected output

```
Epoch 1/100
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 234ms/step - accuracy: 0.3333 - loss: 1.0986
Epoch 2/100
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.3333 - loss: 1.0958
...
Epoch 100/100
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 1.0000 - loss: 0.2145

premium (85.12%)
medium (11.34%)
basic (3.54%)
```

---

## Key Concepts

### One-Hot Encoding
Categorical features (colors, locations) are converted into binary vectors. For example:
- Blue → `[1, 0, 0]`
- Red → `[0, 1, 0]`
- Green → `[0, 0, 1]`

### Min-Max Normalization
Continuous features are scaled to the `[0, 1]` range:
```
normalized_value = (value - min) / (max - min)
```

### Sequential Model
Layers are stacked in order, where the output of one layer becomes the input of the next.

### Activation Functions
- **ReLU**: Introduces non-linearity, allowing the network to learn complex patterns
- **Softmax**: Converts raw scores into probabilities that sum to 1.0

### Loss Function
**Categorical Crossentropy** measures the distance between predicted probabilities and true labels. The network adjusts its weights to minimize this distance during training.

---

## License

This project is for educational purposes as part of the Fundamentos de IA e LLMs course at UNIPDS.