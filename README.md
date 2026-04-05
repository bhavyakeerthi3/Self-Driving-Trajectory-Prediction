<h1 align="center">🚗 Self-Driving Trajectory Prediction</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Status-Research%20Project-blue?style=for-the-badge" alt="Status"/>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter"/>
</p>

<p align="center">
  <b>Deep Learning-based trajectory forecasting for autonomous vehicles using LSTM &amp; Transformer architectures.</b><br/>
  Built on the <a href="https://www.argoverse.org/">Argoverse v1</a> motion forecasting &amp; 3D tracking datasets.
</p>

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Key Results](#-key-results)
- [Model Architectures](#-model-architectures)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Usage](#-usage)
- [Tech Stack](#-tech-stack)
- [Research Paper](#-research-paper)
- [License](#-license)

---

## 🔍 Overview

Trajectory prediction is a **critical safety component** in autonomous driving — enabling vehicles to anticipate the future movements of surrounding agents (cars, pedestrians, cyclists) and make real-time navigation decisions.

This project investigates and compares two state-of-the-art deep learning approaches:

| Approach | Mechanism | Strength |
|---|---|---|
| **LSTM** | Sequential memory with gated recurrence | Short-to-medium range temporal patterns |
| **Transformer** | Multi-head self-attention in parallel | Long-range dependencies & multi-agent interactions |

> 🏆 **Transformers outperformed LSTMs** on both ADE and FDE metrics, demonstrating their superiority in complex, multi-agent driving environments.

---

## 📊 Key Results

> Evaluated on **Argoverse v1** datasets.

| Metric | LSTM Model | Transformer Model | Winner |
|:---|:---:|:---:|:---:|
| **ADE** *(Avg. Displacement Error)* | 0.58 m | **0.52 m** | 🏆 Transformer |
| **FDE** *(Final Displacement Error)* | 1.23 m | **1.07 m** | 🏆 Transformer |

- **ADE**: Average L2 distance between predicted and ground-truth trajectory over all timesteps.
- **FDE**: L2 distance between the final predicted position and the ground-truth endpoint.

---

## 🧠 Model Architectures

### LSTM-based Model  *(TensorFlow / Keras)*
```
Input (10 timesteps × 3 features: x, y, z)
    └── LSTM Layer 1  [128 units, return_sequences=True, L2 reg]
    └── Dropout(0.1)
    └── LSTM Layer 2  [64 units]
    └── Dropout(0.1)
    └── Dense(32, ReLU)
    └── Dense(output_dim)   ← predicted next position
```
- Captures **sequential temporal dependencies** via gated memory cells.
- Prone to vanishing gradients over long prediction horizons.

---

### Transformer-based Model  *(PyTorch)*
```
Input (10 timesteps × 3 features: x, y, z)
    └── Linear Embedding    [128 dimensions]
    └── Transformer Encoder ×3
        ├── Multi-Head Self-Attention [4 heads]
        ├── LayerNorm + Residual
        └── Feed-Forward Network
    └── Final token  →  Linear head  →  predicted next position
```
- Processes all timesteps **in parallel** via self-attention.
- No sequential memory bottleneck → captures **long-range dependencies** effectively.

---

## 📁 Dataset

**[Argoverse v1](https://www.argoverse.org/)** — developed by Argo AI.

| Subset | Details |
|---|---|
| 3D Tracking | 113 scenes, 290,000+ labeled 3D object tracks |
| Motion Forecasting | ~324,557 vehicle trajectory scenarios |
| Scenario Duration | 5 seconds @ 10 Hz |
| HD Maps | 290 km of annotated lanes with centerlines & drivable areas |

> ⚠️ **Note**: Due to size constraints, the dataset is **not included** in this repository. Download it directly from the [official Argoverse website](https://www.argoverse.org/data.html).

---

## 📂 Project Structure

```
Self-Driving-Trajectory-Prediction/
│
├── 📓 deep_learning_final.ipynb        # Full end-to-end notebook (Colab-ready)
├── 📄 RESEARCH_PAPER.md                # Full academic paper (LSTM vs Transformer)
├── 📄 requirements.txt                 # Python dependencies
├── 📄 README.md                        # Project documentation (this file)
├── 📄 .gitignore                       # Excludes data files, model weights, caches
│
└── 📁 src/                             # Modular source code
    ├── 📁 data/
    │   ├── load_tracking_data.py       # Load Argoverse 3D tracking JSON → DataFrame
    │   ├── preprocess.py               # Merge CSVs, normalise, interpolate missing values
    │   └── generate_sequences.py       # Create sliding-window (X, Y) sequence pairs
    │
    ├── 📁 models/
    │   ├── lstm_model.py               # LSTM model definition (TensorFlow/Keras)
    │   └── transformer_model.py        # Transformer model + Dataset class (PyTorch)
    │
    ├── 📁 train/
    │   ├── train_lstm.py               # LSTM training script (with callbacks & plots)
    │   └── train_transformer.py        # Transformer training script (Adam + StepLR)
    │
    └── 📁 evaluate/
        └── evaluate.py                 # Metrics (MSE/MAE/RMSE/ADE/FDE) + visualisations
```

> **Large data and model files** (`.npy`, `.npz`, `.csv`, `.h5`, `.pth`, `.keras`) are excluded via `.gitignore`.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- pip or conda
- (Optional) GPU + CUDA for faster training

### 1. Clone the Repository
```bash
git clone https://github.com/bhavyakeerthi3/Self-Driving-Trajectory-Prediction.git
cd Self-Driving-Trajectory-Prediction
```

### 2. Create a Virtual Environment *(Recommended)*
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the Dataset
Download **Argoverse v1** from:
👉 https://www.argoverse.org/data.html

Place the extracted data in a `data/` folder at the project root (already excluded from git).

---

## ⚙️ Usage

### Option A — Jupyter Notebook *(Colab-ready)*
```bash
jupyter notebook deep_learning_final.ipynb
```

### Option B — Modular Python Scripts

#### Step 1 — Preprocess the data
```bash
python src/data/preprocess.py data/forecasting/forecasting_sample/data
```

#### Step 2 — Generate sequence pairs
```bash
python src/data/generate_sequences.py cleaned_trajectory_data.csv trajectory_sequences.npz
```

#### Step 3 — Train the LSTM model
```bash
python src/train/train_lstm.py \
    --x_train X_train.npy \
    --y_train y_train.npy \
    --output  lstm_trajectory_model.keras \
    --epochs  50
```

#### Step 4 — Train the Transformer model
```bash
python src/train/train_transformer.py \
    --data_path data/tracking/argoverse-tracking/sample/c6911883-1843-3727-8eaa-41dc8cda8993/track_labels_amodal \
    --output    trajectory_transformer.pth \
    --epochs    10
```

#### Step 5 — Evaluate both models
```bash
python src/evaluate/evaluate.py \
    --data_path  data/tracking/argoverse-tracking/sample/c6911883-1843-3727-8eaa-41dc8cda8993/track_labels_amodal \
    --lstm_model lstm_trajectory_model.keras \
    --tf_model   trajectory_transformer.pth
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Language** | Python 3.11 |
| **Deep Learning (LSTM)** | TensorFlow 2.x, Keras |
| **Deep Learning (Transformer)** | PyTorch 2.x |
| **Data Processing** | NumPy, Pandas, scikit-learn |
| **Visualisation** | Matplotlib |
| **Environment** | Jupyter Notebook, Google Colab |
| **Dataset** | Argoverse v1 (Argo AI) |

---

## 📜 Research Paper

A full academic-style paper accompanies this implementation.

📄 **[Read the Research Paper →](./RESEARCH_PAPER.md)**

**Topics covered:**
- Introduction to deep learning for autonomous driving
- Literature review of trajectory prediction methods
- Dataset description (Argoverse v1)
- LSTM and Transformer model architectures
- Experimental results and comparative analysis
- Conclusions and future scope

**Published / Submitted at:** Vellore Institute of Technology – AP, School of Computer Science and Engineering.

---

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome!

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add: your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## 📄 License

This project is for **research and educational purposes only**.  
Dataset usage is subject to the [Argoverse Terms of Use](https://www.argoverse.org/about.html#terms-of-use).

---

<p align="center">Made with ❤️ by <a href="https://github.com/bhavyakeerthi3">Bhavya Keerthi</a></p>
