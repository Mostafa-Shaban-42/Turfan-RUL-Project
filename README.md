<div align="center">

# ✈️ Turfan RUL Project
### Deep Learning & Remaining Useful Life (RUL) Prediction on NASA C-MAPSS (FD001)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Status: Research Grade](https://img.shields.io/badge/Status-Enterprise%20Ready-0F172A?style=for-the-badge)](#)

*An enterprise-grade, end-to-end Machine Learning and Deep Learning pipeline designed to predict the **Remaining Useful Life (RUL)** of turbofan engines using the benchmark **NASA C-MAPSS (FD001)** dataset.*

[Overview](#-overview) • [Pipeline Diagram](#-end-to-end-pipeline-diagram) • [Architecture](#-system-architecture) • [Models](#-methodology--model-benchmarking) • [Quick Start](#-quick-start--installation) • [Artifacts](#-performance--analytical-artifacts)

</div>

---

## 🎯 Overview

Predictive Maintenance (**PdM**) in aerospace requires high-reliability degradation forecasting before catastrophic engine failure occurs. **Turfan RUL Project** benchmarks five state-of-the-art neural architectures—ranging from **Baseline MLPs** and **LSTMs** to **Hybrid CNN-LSTMs**, **Transformers**, and **Attention-augmented networks**—under a rigorous, multi-seed experimental protocol.

### ✨ Key Highlights
- **Zero Data Leakage**: Strict train/test separation with persistent `StandardScaler` artifacts (`.joblib`).
- **Temporal Engineering**: Sliding-window sequence generation (`Window Size = 30`, `RUL Capped = 125`).
- **Statistical Rigor**: Multi-seed evaluation (`Seeds: 42, 123, 2026`) reporting Mean ± Std.
- **Interactive UI**: Real-time Streamlit dashboard for ablation analysis and single-engine inference.

---

## 🔄 End-to-End Pipeline Diagram

```mermaid
flowchart LR
    A[("🛰️ NASA C-MAPSS<br/>FD001 Raw Data")] --> B["⚙️ data_preprocessing.py<br/>Ingestion, Validation,<br/>Variance Filtering & Scaling"]
    B --> C["🪟 rnn_preprocessing.py<br/>Sliding Window = 30<br/>Piecewise RUL Cap = 125"]
    C --> D["🧠 train_evaluate.py<br/>Multi-Seed Training<br/>(Seeds: 42, 123, 2026)"]
    D --> E[("📊 Analytical Artifacts<br/>Tables 4, 5, 6, 7<br/>(.csv & .keras)")]
    E --> F["🖥️ app.py<br/>Streamlit Dashboard &<br/>Real-Time RUL Inference"]

    style A fill:#0F172A,stroke:#38BDF8,stroke-width:2px,color:#F8FAFC
    style B fill:#1E293B,stroke:#60A5FA,stroke-width:2px,color:#F8FAFC
    style C fill:#1E293B,stroke:#818CF8,stroke-width:2px,color:#F8FAFC
    style D fill:#1E293B,stroke:#F59E0B,stroke-width:2px,color:#F8FAFC
    style E fill:#1E293B,stroke:#10B981,stroke-width:2px,color:#F8FAFC
    style F fill:#0F172A,stroke:#F43F5E,stroke-width:2px,color:#F8FAFC
```

---

## 🏗️ System Architecture

```text
Turfan-RUL-Project/
│
├── data_preprocessing.py        # Automated ingestion, validation, variance-based feature selection, and scaling
├── rnn_preprocessing.py         # Temporal sliding-window sequence generation (Window Size = 30, RUL Capped = 125)
├── train_evaluate.py            # Multi-seed training framework (Seeds: 42, 123, 2026) with ablation study & error metrics
├── app.py                       # Interactive Streamlit Research Dashboard & Real-Time Inference Engine
├── requirements.txt             # Python dependencies for team environment setup
├── README.md                    # Comprehensive System Documentation
│
├── data/
│   ├── raw/                     # Raw NASA C-MAPSS FD001 telemetry text files
│   ├── processed/               # Standardized scaled CSVs and experiment metadata (JSON)
│   └── sequences/               # NumPy array tensors (.npy) optimized for rapid training
│
└── models/
    ├── scalers/                 # Persistent sklearn StandardScaler artifacts (.joblib)
    └── trained/                 # Model checkpoints (.keras) and analytical performance reports (.csv)
```

---

## 🔬 Methodology & Model Benchmarking

All architectures are trained under identical hyperparameters and callbacks (`EarlyStopping`, `ModelCheckpoint`, and `ReduceLROnPlateau`) across **3 distinct random seeds (`42`, `123`, `2026`)** to eliminate single-seed bias.

```mermaid
graph TD
    subgraph Architectures ["Benchmarked Neural Architectures"]
        M1["<b>Baseline MLP</b><br/>Fully connected baseline"]
        M2["<b>LSTM</b><br/>Temporal degradation memory"]
        M3["<b>CNN-LSTM</b><br/>1D Conv spatial + LSTM temporal"]
        M4["<b>Transformer</b><br/>Self-attention + positional encoding"]
        M5["<b>CNN-LSTM + Attention</b><br/>Hybrid Conv-Recurrent + Soft Attention"]
    end

    subgraph Eval ["Evaluation Protocol"]
        E1["MAE & RMSE"]
        E2["NASA Asymmetric Scoring"]
        E3["Ablation & Worst-Engine Audit"]
    end

    Architectures --> Eval

    style M1 fill:#334155,stroke:#94A3B8,color:#fff
    style M2 fill:#1E3A8A,stroke:#60A5FA,color:#fff
    style M3 fill:#312E81,stroke:#818CF8,color:#fff
    style M4 fill:#4C1D95,stroke:#A78BFA,color:#fff
    style M5 fill:#065F46,stroke:#34D399,color:#fff
```

| Model Architecture | Core Mechanism | Primary Strength |
| :--- | :--- | :--- |
| **Baseline MLP** | Fully Connected Layers | Fast benchmark establishing lower-bound performance |
| **LSTM** | Recurrent Gated Memory | Captures long-term sequential degradation trends |
| **CNN-LSTM** | 1D Convolution + LSTM | Extracts local sensor patterns before temporal modeling |
| **Transformer** | Multi-Head Self-Attention | Models global long-range sequence dependencies in parallel |
| **CNN-LSTM + Attention** | Conv1D + LSTM + Soft Attention | Dynamically weights critical degradation cycles near failure |

---

## 🚀 Quick Start & Installation

### 1️⃣ Prerequisites & Setup
Ensure **Python 3.10+** is installed on your machine, then clone the repository and install dependencies:

```bash
# Clone the repository
git clone [https://github.com/Mostafa-Shaban-42/Turfan-RUL-Project.git](https://github.com/Mostafa-Shaban-42/Turfan-RUL-Project.git)
cd Turfan-RUL-Project

# Install required packages
pip install -r requirements.txt
```

### 2️⃣ Execute the Training Pipeline
Run the modular scripts sequentially to ingest data, build temporal windows, and train all models:

```bash
# Step 1: Ingest, validate, clean, and scale the NASA FD001 dataset
python3 -u data_preprocessing.py

# Step 2: Generate fixed-length temporal sliding windows (W=30, RUL Cap=125)
python3 rnn_preprocessing.py

# Step 3: Train all models across seeds (42, 123, 2026) and export reports
python3 train_evaluate.py
```

### 3️⃣ Launch the Interactive Dashboard
Start the Streamlit application to explore benchmark charts, ablation studies, and live single-engine RUL predictions:

```bash
streamlit run app.py
```
> 🌐 Access the dashboard locally in your browser at: `http://localhost:8501`

---

## 📊 Performance & Analytical Artifacts

Upon completion, `train_evaluate.py` automatically exports structured, publication-ready evaluation tables into `models/trained/`:

| Artifact | Content & Analytical Focus | Metrics Reported |
| :--- | :--- | :--- |
| **Table 4** | Main Multi-Seed Benchmark Results | `Mean ± Std` for **MAE**, **RMSE**, and **NASA Scoring Metric** |
| **Table 5** | Component Ablation Study | Performance delta upon removing `Conv1D` or `Attention` modules |
| **Table 6** | Worst-Case Error Analysis | Audit of worst-performing engines to assess model robustness |
| **Table 7** | Computational Cost Profile | Parameter count sizing and training runtime benchmarks |

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

<div align="center">
  <sub>Built with precision for Predictive Maintenance & Aerospace Deep Learning Research.</sub>
</div>
