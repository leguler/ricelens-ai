<div align="center">

# 🌾 RiceLens AI

### Deep Learning-Based Rice Variety Classification Web Application

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-2.22.0-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras" />
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge" alt="License: MIT" />
</p>

<p align="center">
  <a href="https://ricelens.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀%20Live%20Demo-Streamlit%20Cloud-success?style=for-the-badge" alt="Live Demo" />
  </a>
  <a href="https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset">
    <img src="https://img.shields.io/badge/📊%20Dataset-Kaggle%20Rice%20Images-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Dataset" />
  </a>
</p>

**Classifying 5 distinct rice varieties (`Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`) using Custom CNN & MobileNetV2 Transfer Learning.**

---

</div>

## 📋 Table of Contents

- [🎯 Overview](#-overview)
- [📊 Dataset](#-dataset)
- [⚙️ Data Preprocessing](#️-data-preprocessing)
- [🏗️ Model Architectures](#️-model-architectures)
- [🏆 Performance Comparison](#-performance-comparison)
- [📈 Detailed Per-Class Evaluation](#-detailed-per-class-evaluation)
- [🔍 Error Analysis & Confusion Matrices](#-error-analysis--confusion-matrices)
- [⚖️ Trade-off & Model Selection](#️-trade-off--model-selection)
- [✨ Key Features](#-key-features)
- [🚀 Installation & Local Setup](#-installation--local-setup)
- [💻 Usage Guide](#-usage-guide)
- [📁 Project Structure](#-project-structure)
- [🛠️ Technologies Used](#️-technologies-used)
- [🔮 Future Improvements](#-future-improvements)
- [📚 References](#-references)
- [👨‍💻 Author](#-author)
- [📝 License](#-license)

---

## 🎯 Overview

**RiceLens AI** is an interactive deep learning web application built with **Streamlit** and **TensorFlow/Keras** to classify five rice grain varieties accurately from images. Users can upload a rice grain photo and compare predictions side-by-side between a lightweight **Custom CNN** trained from scratch and a **MobileNetV2** transfer-learning model.

### 🎓 Academic Context

| Attribute | Details |
| :--- | :--- |
| **Developer** | Dewangga |
| **Student ID (NIM)** | `202510370110031` |
| **Course** | Machine Learning (UAP — Final Practical Examination) |
| **Institution** | Universitas Muhammadiyah Malang |
| **Domain / Theme** | Agriculture / Food Technology |
| **Task** | Multi-Class Image Classification (5 Classes) |

### 🌟 Project Highlights

- **Dual-Model Comparison**: Evaluates a lightweight **Custom CNN** against **MobileNetV2** on identical data splits.
- **Top Accuracy**: **98.40%** held-out test accuracy with MobileNetV2 (Macro F1: `0.9840`, Test Loss: `0.0466`).
- **Ultra-Lightweight Baseline**: Custom CNN reaches **98.00%** accuracy with only **111,077 parameters** (`1.34 MB`).
- **Balanced Evaluation**: Trained and tested on **10,000 images** (2,000 per class) with a clean `70 / 15 / 15` stratified split.
- **Live Cloud Deployment**: Accessible publicly via [Streamlit Community Cloud](https://ricelens.streamlit.app/).

---

## 📊 Dataset

This project utilizes a balanced subset of the **Rice Image Dataset** published by Murat KOKLU on Kaggle.

| Attribute | Description |
| :--- | :--- |
| **Dataset Name** | Rice Image Dataset |
| **Source** | [Kaggle — muratkokludataset/rice-image-dataset](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset) |
| **Classes** | 5 (`Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`) |
| **Samples per Class** | 2,000 images |
| **Total Subset Used** | **10,000 images** |
| **Input Resolution** | $160 \times 160 \times 3$ (RGB) |

### Split Distribution

| Variety | Training (70%) | Validation (15%) | Testing (15%) | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Arborio** | 1,400 | 300 | 300 | 2,000 |
| **Basmati** | 1,400 | 300 | 300 | 2,000 |
| **Ipsala** | 1,400 | 300 | 300 | 2,000 |
| **Jasmine** | 1,400 | 300 | 300 | 2,000 |
| **Karacadag** | 1,400 | 300 | 300 | 2,000 |
| **Total** | **7,000** | **1,500** | **1,500** | **10,000** |

```text
Training     70%  ████████████████████████████  7,000 images
Validation   15%  ██████                        1,500 images
Testing      15%  ██████                        1,500 images
```

### 🌾 Rice Varieties Characteristics

| Variety | Visual Characteristics |
| :--- | :--- |
| **Arborio** | Short, plump, and rounded grains. |
| **Basmati** | Very long, slender, and tapered grains. |
| **Ipsala** | Large, long, and relatively thick grains. |
| **Jasmine** | Medium-long grains with slightly pointed ends. |
| **Karacadag** | Short-to-medium grains with a wider aspect ratio. |

---

## ⚙️ Data Preprocessing

```text
Kaggle Rice Image Dataset
        │
        ▼
Balanced Sampling (2,000 images / class)
        │
        ▼
Stratified Split (7,000 Train | 1,500 Val | 1,500 Test)
        │
        ▼
RGB Conversion & Resize (160 × 160)
        │
        ▼
In-Model Rescaling Layer (inputs remain in [0, 255])
        │
        ▼
Model Training, Validation & Held-Out Testing
```

> **Note:** Because the rescaling layer is embedded directly inside both `.keras` model files, the Streamlit app preserves input pixel values in `[0, 255]` during inference for full consistency with training.

---

## 🏗️ Model Architectures

### 1. Custom CNN (Baseline)
- Designed and trained from scratch without pretrained weights.
- **Total Parameters:** `111,077`
- **Training Time:** `387.8 s` (~6.46 min)
- **Model Size:** `1.34 MB` (`cnn_rice.keras`)

### 2. MobileNetV2 (Transfer Learning)
- Built on ImageNet-pretrained **MobileNetV2** using depthwise separable convolutions and inverted residual blocks.
- **Total Parameters:** `2,422,597`
- **Training Time:** `597.5 s` (~9.96 min)
- **Model Size:** `22.61 MB` (`mobilenetv2_rice.keras`)

---

## 🏆 Performance Comparison

Evaluated on the same held-out test set of **1,500 images** (300 images per class):

| Model | Test Accuracy | Macro F1 | Weighted F1 | Test Loss | Parameters | Training Time | File Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** | 98.00% | 0.9800 | 0.9800 | 0.0675 | `111,077` | `387.8 s` (6.46 min) | **1.34 MB** |
| **MobileNetV2** 🥇 | **98.40%** | **0.9840** | **0.9840** | **0.0466** | `2,422,597` | `597.5 s` (9.96 min) | 22.61 MB |

### 📊 Overall Performance Visualization

<p align="center">
  <img src="model_performance_comparison.png" alt="Model Performance Comparison" width="90%" />
</p>

### ⚡ Computational Efficiency & Complexity

<p align="center">
  <img src="model_efficiency_comparison.png" alt="Model Efficiency Comparison" width="95%" />
</p>

### 📈 Training & Validation Curves

<p align="center">
  <img src="training_curves.png" alt="Training Curves" width="90%" />
</p>

---

## 📈 Detailed Per-Class Evaluation

### Custom CNN

| Variety | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Arborio** | 0.9613 | 0.9933 | 0.9770 | 300 |
| **Basmati** | 0.9966 | 0.9633 | 0.9797 | 300 |
| **Ipsala** | 0.9967 | **1.0000** | **0.9983** | 300 |
| **Jasmine** | 0.9518 | 0.9867 | 0.9689 | 300 |
| **Karacadag** | 0.9965 | 0.9567 | 0.9762 | 300 |

### MobileNetV2

| Variety | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Arborio** | 0.9677 | **1.0000** | 0.9836 | 300 |
| **Basmati** | **1.0000** | 0.9633 | 0.9813 | 300 |
| **Ipsala** | 0.9901 | **1.0000** | **0.9950** | 300 |
| **Jasmine** | 0.9636 | 0.9700 | 0.9668 | 300 |
| **Karacadag** | **1.0000** | 0.9867 | 0.9933 | 300 |

---

## 🔍 Error Analysis & Confusion Matrices

<p align="center">
  <img src="confusion_matrices.png" alt="Confusion Matrices" width="90%" />
</p>

| Model | Correct Predictions | Misclassifications | Error Rate |
| :--- | :---: | :---: | :---: |
| **Custom CNN** | 1,470 / 1,500 | 30 | 2.00% |
| **MobileNetV2** | **1,476 / 1,500** | **24** | **1.60%** |

**Key Insights:**
- **Custom CNN** achieved **100% recall** on `Ipsala` (`300/300`). Main confusions occurred between `Basmati` $\rightarrow$ `Jasmine` (10) and `Karacadag` $\rightarrow$ `Arborio` (9).
- **MobileNetV2** achieved **100% recall** on both `Arborio` and `Ipsala`, and **100% precision** on `Basmati` and `Karacadag`. The dominant remaining error was `Basmati` $\rightarrow$ `Jasmine` (11), reflecting their similar elongated visual morphology.

---

## ⚖️ Trade-off & Model Selection

| Model | Strengths | Weaknesses | Best Use Case |
| :--- | :--- | :--- | :--- |
| **Custom CNN** | Ultra-compact (**1.34 MB**), fast training (**387.8 s**), zero pretrained dependency | Slightly lower accuracy (98.00%), 6 more test errors | Edge devices, mobile, low-memory deployment |
| **MobileNetV2** | Highest accuracy (**98.40%**), lowest loss (**0.0466**), fewest errors (**24**) | ~16.9× larger file size (22.61 MB), longer training (**597.5 s**) | Default accuracy-prioritized classification |

---

## ✨ Key Features

The Streamlit application (`app.py`) provides three clean, interactive tabs:

1. **Prediksi Gambar (Image Prediction)**
   - Supports `JPG`, `JPEG`, and `PNG` uploads.
   - Choose between **Custom CNN**, **MobileNetV2**, or **Bandingkan Keduanya** (side-by-side comparison).
   - Displays predicted class, confidence percentage, interactive bar chart, and probability table for all 5 varieties.
2. **Evaluasi & Perbandingan (Evaluation & Comparison)**
   - Full comparison table for accuracy, F1-score, loss, parameters, training time, and file size.
   - Interactive per-class metric explorer (`Precision`, `Recall`, `F1-Score`, `Support`).
   - Built-in visualization of `training_curves.png` and `confusion_matrices.png`.
3. **Info Varietas (Variety Info)**
   - Quick reference guide covering physical traits of each rice variety and dataset citation.

---

## 🚀 Installation & Local Setup

### Prerequisites
- Python **3.10+** (trained with TensorFlow `2.22.0`)
- Git & `pip`

### Step-by-Step

```bash
# 1. Clone the repository
git clone https://github.com/leguler/ricelens-ai.git
cd ricelens-ai

# 2. Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py
```

The application will open automatically in your browser at `http://localhost:8501`.

---

## 💻 Usage Guide

1. Open the app locally or visit **[ricelens.streamlit.app](https://ricelens.streamlit.app/)**.
2. In the sidebar, pick **Bandingkan Keduanya**, **Custom CNN**, or **MobileNetV2**.
3. Upload a clear image of a rice grain on a plain background in the **Prediksi Gambar** tab.
4. Inspect the predicted variety and confidence breakdown immediately.
5. Switch to **Evaluasi & Perbandingan** to explore test metrics and model plots.

---

## 📁 Project Structure

```text
ricelens-ai/
├── .gitignore                        # Excludes local environments & raw datasets
├── LICENSE                           # MIT License
├── README.md                         # Project documentation
├── app.py                            # Main Streamlit web application
├── cnn_rice.keras                    # Trained Custom CNN model (1.34 MB)
├── mobilenetv2_rice.keras            # Trained MobileNetV2 model (22.61 MB)
├── metadata.json                     # Metrics, class names, & dataset metadata
├── confusion_matrices.png            # Combined test-set confusion matrices
├── training_curves.png               # Combined accuracy & loss curves
├── model_performance_comparison.png  # Performance bar chart (Acc, Prec, Rec, F1)
├── model_efficiency_comparison.png   # Efficiency chart (Time, Params, Size)
├── pyproject.toml                    # Project configuration
└── requirements.txt                  # Python dependencies
```

---

## 🛠️ Technologies Used

| Category | Tools |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Deep Learning** | TensorFlow `2.22.0`, Keras |
| **Web Framework** | Streamlit |
| **Data Processing** | NumPy, Pandas, Pillow |
| **Visualization** | Matplotlib |
| **Deployment** | Streamlit Community Cloud, GitHub |

---

## 🔮 Future Improvements

- [ ] Multi-grain object detection & automatic counting in a single photo.
- [ ] Real-time webcam scanning mode.
- [ ] Expand dataset to include local Indonesian rice varieties (e.g., *Pandan Wangi*, *Rojolele*, *IR64*).
- [ ] Model quantization (TensorFlow Lite) for lightweight Android/iOS inference.

---

## 📚 References

- Koklu, M., Cinar, I., & Taspinar, Y. S. (2021). *Classification of rice varieties with deep learning methods*. Computers and Electronics in Agriculture. [Kaggle Dataset](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset)
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR. [arXiv:1801.04381](https://arxiv.org/abs/1801.04381)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 👨‍💻 Author

- **Dewangga** — [@leguler](https://github.com/leguler)
- **NIM:** `202510370110031`
- **Universitas Muhammadiyah Malang** — Informatics Engineering / Machine Learning UAP

---

## 📝 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.  
*The Rice Image Dataset remains subject to its original publisher's license on Kaggle.*

---

<div align="center">

### 📊 Quick Stats

| Best Accuracy | Best Macro F1 | Lowest Loss | Models | Classes | Test Split |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **98.40%** | **0.9840** | **0.0466** | 2 | 5 | 1,500 images |

<sub>Built with ❤️ for Machine Learning UAP — Universitas Muhammadiyah Malang</sub>

</div>