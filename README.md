# 🌡️ Lightweight & Personalized AI-Based Climate Control System in Cars

> Master's Thesis — BMW Group | BTU Cottbus-Senftenberg | Artificial Intelligence | April 2025

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-TFLite-orange.svg)](https://tensorflow.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-ONNX-green.svg)](https://lightgbm.readthedocs.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-yellowgreen.svg)](https://scikit-learn.org)

---

## 📌 Overview

Modern vehicles come equipped with automatic climate control systems, but these systems are **reactive by design** — they respond to real-time sensor inputs using fixed rules, without ever learning who is driving or what that driver actually prefers.

This thesis builds and validates a **personalized, learning-based climate control system** that predicts optimal cabin settings — temperature, fan speed, and airflow mode — based on a driver's historical behavior and current environmental context. The system is designed to run **directly onboard a car's computing unit**, under strict memory and latency constraints.

Three machine learning approaches were developed and compared:

| Model | Predictive Accuracy | Inference Time (RACK) | Model Size | Deployment Verdict |
|---|---|---|---|---|
| Random Forest | ⭐ Best | ❌ Crashed (>400MB) | >400 MB | Not deployable |
| LightGBM (ONNX) | ✅ Competitive | ⚠️ 1787 ms avg | 32.2 MB | Unstable over time |
| **ANN (TFLite)** | ✅ Good | **✅ 2 ms avg** | **3.4 MB** | **✅ Recommended** |

**Key finding:** The ANN model, deployed as a TFLite file, achieves inference in under 5ms on real automotive hardware — making it the practical solution for real-time embedded use, even though Random Forest scored highest on raw predictive metrics.

---

## 🎯 Research Motivation

Current automotive climate systems have three fundamental gaps:

1. **No personalization** — the same rules apply to every driver regardless of individual preferences
2. **Purely reactive** — they respond only to what is happening now, not what a driver typically wants
3. **No learning** — the system never improves or adapts based on driver history

This research directly addresses all three by treating climate control as a **supervised learning problem** over real driver behavior data, and adds a critical fourth dimension: **computational feasibility for deployment on actual automotive ECUs**.

---

## 🏗️ System Architecture & Pipeline

```
┌────────────────────────────────────────────────────────────────────────┐
│                        DATASET                                         │
│  56,362 instances | 13,000+ unique drivers | 1 year of real drives     │
│  Source: Automobile manufacturer's internal telemetry fleet            │
│  Features: driver_id, target_temp, blower_level, air_mode,             │
│            interior_temp, exterior_temp, date, total_occupancy         │
└───────────────────────────┬────────────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     DATA PREPROCESSING                                 │
│                                                                        │
│  ├── Data Cleaning          Remove missing values (Pandas)             │
│  ├── Label Encoding         driver_id, air_mode → numeric              │
│  ├── One-Hot Encoding        Categorical features for ANN              │
│  └── StandardScaler          Normalize numerical features for ANN      │
└───────────────────────────┬────────────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     FEATURE ENGINEERING                                │
│                                                                        │
│  ├── Temporal Decomposition  date → hour + month                       │
│  │    └── Cyclic Encoding (ANN only)                                   │
│  │         hour_sin/cos = sin/cos(2π × hour / 24)                      │
│  │         month_sin/cos = sin/cos(2π × month / 12)                    │
│  │                                                                     │
│  └── Driver Clustering (k-Means, k=4 for temp / k=3 for blower+mode)  │
│       ├── Build per-driver statistical profile                         │
│       │    (mean, median, min, max of temp; frequency of blower/mode)  │
│       ├── Apply k-Means clustering (Silhouette Score for k selection)  │
│       └── Add cluster label as new feature: personalization signal     │
└───────────────────────────┬────────────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     FEATURE SELECTION                                  │
│                                                                        │
│  ├── Correlation Analysis (Heatmap)                                    │
│  │    exterior_temp ↔ interior_temp: 0.65                              │
│  │    target_temp ↔ exterior_temp: −0.41                               │
│  │    blower_level ↔ air_mode: −0.50                                   │
│  │    total_occupancy: negligible → excluded                           │
│  │                                                                     │
│  └── Random Forest Feature Importance                                  │
│       Top predictors: cluster features, exterior_temp, interior_temp   │
└───────────────────────────┬────────────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────────────┐
│                    MODEL TRAINING (3 separate models per target)       │
│                                                                        │
│  Target 1: target_temperature  →  Regression task                     │
│  Target 2: blower_level        →  Multi-class classification           │
│  Target 3: air_mode            →  Multi-class classification (11 cls)  │
│                                                                        │
│  ┌─────────────────────────────────────────────────────────────────┐  │
│  │  Random Forest                                                  │  │
│  │  n_estimators=100, default hyperparams                          │  │
│  │  Cross-validation: k-Fold (regression) / Stratified (clf)       │  │
│  └─────────────────────────────────────────────────────────────────┘  │
│  ┌─────────────────────────────────────────────────────────────────┐  │
│  │  LightGBM                                                       │  │
│  │  Leaf-wise GBDT | GOSS | EFB | Histogram-Based Learning         │  │
│  │  1000 boost rounds | Early stopping @ 50 rounds                 │  │
│  └─────────────────────────────────────────────────────────────────┘  │
│  ┌─────────────────────────────────────────────────────────────────┐  │
│  │  ANN (MLP)                                                      │  │
│  │  Temp:  4 layers [128→256→128→64 ReLU] + Linear output          │  │
│  │  Clf:   3 layers [512→512→256 ReLU] + Softmax output            │  │
│  │  Adam optimizer | Batch Norm + Dropout | Early Stopping         │  │
│  └─────────────────────────────────────────────────────────────────┘  │
└───────────────────────────┬────────────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     MODEL EXPORT & DEPLOYMENT                          │
│                                                                        │
│  Random Forest  →  ONNX  (failed: >400MB, crashes on hardware)        │
│  LightGBM       →  ONNX  (32.2 MB, unstable after ~15 cycles)         │
│  ANN            →  TFLite (3.4 MB, stable, 2ms avg on RACK)           │
└───────────────────────────┬────────────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     HARDWARE EVALUATION                                │
│                                                                        │
│  Emulator  — Simulates automotive ECU constraints                      │
│  RACK      — Real Automotive Computing System (actual in-car hardware) │
│                                                                        │
│  Metrics: Inference time (ms), CPU %, RAM usage (MB), model size (MB) │
│           Stability over 20 consecutive inference cycles               │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Key Results

### Predictive Performance

| Task | Metric | Random Forest | LightGBM | ANN |
|---|---|---|---|---|
| Target Temperature | R² | **0.922** | 0.866 | 0.835 |
| Target Temperature | RMSE | **0.764** | 1.000 | 1.108 |
| Blower Level | Accuracy | **0.898** | 0.895 | 0.808 |
| Blower Level | F1 Score | **0.897** | 0.894 | 0.803 |
| Air Mode | Accuracy | **0.943** | **0.943** | 0.889 |
| Air Mode | F1 Score | **0.943** | **0.943** | 0.886 |

### Computational Efficiency on Real Hardware (RACK)

| Metric | LightGBM (ONNX) | ANN (TFLite) |
|---|---|---|
| Avg inference time | 1787 ms | **2 ms** |
| Max inference time | 3069 ms | 5 ms |
| Model size | 32.2 MB | **3.4 MB** |
| Memory behavior | ↑ Grows to 4.5 GB, never deallocates | ✅ Stable ~164 MB |
| Performance over time | Degrades 50–80% after 15 cycles | ✅ Constant |
| CPU usage per inference | Spikes to ~50% | Low, stable |

> Random Forest exceeded 400MB when exported to ONNX and caused memory errors and system crashes on both the Emulator and RACK — making it entirely unsuitable for embedded deployment despite its best predictive scores.

---

## 🧩 Key Technical Contributions

### 1. Driver Clustering for Personalization
Rather than training a single model for all drivers, k-Means clustering groups drivers by behavioral profiles (temperature preferences, fan speed patterns, air mode habits). The cluster label is injected as a feature, enabling the model to differentiate between driver archetypes:

- **Cluster 0** — High temperature preference, minimal adjustments
- **Cluster 1** — Moderate and stable settings, habitual behavior
- **Cluster 2** — Low temperature / high cooling preference
- **Cluster 3** — Dynamic and adaptive, adjusts with conditions (most relevant for adaptive models)

### 2. Cyclic Temporal Encoding
Raw hour and month values create discontinuities at boundaries (23:00 → 00:00, December → January). For the ANN, these are encoded as sine/cosine pairs to preserve periodicity and enable the model to learn smooth time-of-day and seasonal patterns.

### 3. Real Hardware Validation (RACK)
Unlike most academic work in this domain that tests only in simulation, models were validated on a **Real Automotive Computing System (RACK)** — the actual hardware class used in modern vehicles. This revealed practical failure modes (Random Forest crashing, LightGBM memory leaking) that simulation would not catch.

### 4. Multi-Target Prediction
Most prior work focuses only on temperature. This system simultaneously predicts all three primary climate control variables — temperature (regression), blower level (multi-class), and air distribution mode (11-class classification) — giving a complete and actionable climate setting.

---

## 🛠️ Technology Stack

| Category | Tool | Purpose |
|---|---|---|
| Language | Python 3.9+ | Core implementation |
| Deep Learning | TensorFlow / Keras | ANN training |
| Embedded Inference | TensorFlow Lite (TFLite) | Lightweight ANN deployment |
| Gradient Boosting | LightGBM | Fast tree-based model |
| Cross-platform Inference | ONNX | Model export for RACK/Emulator |
| Ensemble Learning | scikit-learn (Random Forest) | Baseline model |
| Clustering | scikit-learn (k-Means) | Driver personalization |
| Data Processing | Pandas, NumPy | Feature engineering |
| Visualization | Matplotlib, Seaborn | EDA and result plots |
| Evaluation Hardware | Emulator + RACK | Real automotive deployment testing |

---

## 📂 Repository Structure

```
automotive-climate-ai/
│
├── README.md
│
├── notebooks/
│   ├── 01_data_preprocessing.ipynb        # Cleaning, encoding, feature engineering
│   ├── 02_exploratory_data_analysis.ipynb # Distributions, correlations, cluster analysis
│   ├── 03_driver_clustering.ipynb         # k-Means, silhouette scoring, cluster profiling
│   ├── 04_random_forest.ipynb             # RF training + evaluation
│   ├── 05_lightgbm.ipynb                  # LightGBM training + ONNX export
│   └── 06_ann.ipynb                       # ANN training + TFLite export
│
├── src/
│   ├── preprocessing.py                   # Cleaning, encoding, scaling pipeline
│   ├── feature_engineering.py             # Temporal encoding, clustering features
│   ├── train_rf.py                        # Random Forest training script
│   ├── train_lgbm.py                      # LightGBM training script
│   ├── train_ann.py                       # ANN training script
│   └── evaluate.py                        # Metrics and evaluation utilities
│
├── models/
│   ├── ann_target_temperature.tflite      # Trained ANN → TFLite (regression)
│   ├── ann_blower_level.tflite            # Trained ANN → TFLite (classification)
│   ├── ann_air_mode.tflite                # Trained ANN → TFLite (classification)
│   ├── lgbm_target_temperature.onnx       # LightGBM → ONNX
│   ├── lgbm_blower_level.onnx
│   └── lgbm_air_mode.onnx
│
├── results/
│   ├── performance_tables.csv             # All model metrics consolidated
│   └── inference_benchmarks.csv          # RACK + Emulator timing results
│
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Setup & Installation

```bash
git clone https://github.com/yourusername/automotive-climate-ai.git
cd automotive-climate-ai
pip install -r requirements.txt
```

**requirements.txt** includes:
```
tensorflow>=2.10
lightgbm
scikit-learn
pandas
numpy
matplotlib
seaborn
onnx
onnxruntime
```

---

## 🚀 Running Inference with the Deployed ANN

```python
import tensorflow as tf
import numpy as np

# Load the TFLite model
interpreter = tf.lite.Interpreter(model_path="models/ann_target_temperature.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Example input: [exterior_temp, interior_temp, hour_sin, hour_cos,
#                 month_sin, month_cos, cluster_target_temp]
input_data = np.array([[0.3, 0.25, 0.86, 0.5, -0.5, 0.86, 1]], dtype=np.float32)

interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()

predicted_temperature = interpreter.get_tensor(output_details[0]['index'])
print(f"Predicted target temperature: {predicted_temperature[0][0]:.1f}°C")
```

---

## 📈 Data Insights

**From 56,362 real driving records across 13,000+ drivers:**

- Most drivers prefer cabin temperatures between **20°C–22°C**
- Target temperature shows a strong **negative correlation with exterior temperature** (−0.41) — drivers set higher temperatures in cold weather and lower in warm
- Blower level 20 is the dominant choice, with levels 60–100 used rarely
- Air mode 4 accounts for the majority of selections — most drivers rely on a default auto setting
- Seasonal effect: average target temperature peaks in winter (~23°C) and dips in summer (~20°C)
- Time-of-day effect: higher temperatures preferred in early morning and late evening; lowest preferences in afternoon (12:00–16:00)

---

## 🔬 Experimental Setup

### Training Configuration

| Parameter | ANN (Temp) | ANN (Blower/Mode) | LightGBM |
|---|---|---|---|
| Architecture | [128, 256, 128, 64] | [512, 512, 256] | Leaf-wise GBDT |
| Optimizer | Adam (lr=0.005) | Adam (lr=0.001) | GBDT |
| Loss | MSE | Categorical Crossentropy | RMSE / Multi-Logloss |
| Dropout | 0.2 | 0.3 | — |
| Batch Norm | ✅ | ✅ | — |
| Early Stopping | Patience=20 | Patience=20 | 50 rounds |
| Max Epochs/Rounds | 200 | 200 | 1000 |

### Validation Strategy
- Regression tasks: **k-Fold Cross Validation**
- Classification tasks: **Stratified k-Fold** (preserves class distribution)
- Final evaluation on held-out **80/20 train-test split**
- Fixed random seed (42) for reproducibility

---

## 🚧 Limitations

- The dataset originates from a **single manufacturer's fleet** — generalization to other vehicle types or climates requires further validation
- The system is **not adaptive in real-time**: it predicts based on historical cluster assignment. True online learning (updating model weights based on live feedback) is not implemented
- **Total occupancy** was found to have negligible predictive value in this dataset and was excluded — a richer occupancy signal (e.g., individual seat sensors) might yield different results
- LightGBM's ONNX deployment shows **memory leak behavior** over repeated inference cycles, making it unsuitable for long-running automotive processes without a restart mechanism

---

## 🔭 Future Work

- **Online learning**: Allow models to update incrementally from live driver feedback, supporting per-driver fine-tuning post-deployment
- **Additional context features**: Humidity, solar radiation, vehicle speed, driver demographics (age, driving habits) to improve personalization for complex models like ANN
- **Model compression**: Apply quantization, pruning, or knowledge distillation to Random Forest to reduce its 400MB footprint to something deployable
- **Lightweight architectures**: Explore MobileNet-style or TinyML neural network designs for even lower latency and smaller footprint
- **User study validation**: Deploy in a real vehicle and measure perceived thermal comfort ratings to validate whether prediction accuracy translates to driver satisfaction

---

## 📄 Thesis Details

| Field | Detail |
|---|---|
| Title | Lightweight and Personalized AI Based Climate Control System in Cars |
| Author | Minal Bansal |
| Program | M.Sc. Artificial Intelligence |
| University | BTU Cottbus-Senftenberg, Germany |
| Faculty | Institute for Computer Science — Chair of Graphical Systems |
| Supervisor | Prof. Dr. habil. Douglas W. Cunningham |
| Co-Supervisor | Natalie Lugstein |
| Submission | April 2025 |

---

## 📄 License

This project is based on a Master's thesis. Code is available for academic and educational use. The dataset used in this study is proprietary to the automobile manufacturer and is not publicly available.
