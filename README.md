# 🌾 RiceLens AI
### Deep Learning-Based Rice Variety Classification Web Application

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ricelens.streamlit.app/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow 2.22](https://img.shields.io/badge/TensorFlow-2.22.0-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-API-red?logo=keras&logoColor=white)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Rice%20Image-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset)

<div align="center">
  <img src="https://img.shields.io/badge/Test%20Accuracy-98.40%25-brightgreen" alt="Best test accuracy">
  <img src="https://img.shields.io/badge/Models-2-blue" alt="Two models">
  <img src="https://img.shields.io/badge/Classes-5-purple" alt="5 classes">
  <img src="https://img.shields.io/badge/Dataset-10%2C000%20Images%20Used-8B5CF6" alt="10,000 images used">
</div>

<div align="center">
  <h3>Smart grain recognition, empowering agricultural technology.</h3>
  <p>Identify · Classify · Evaluate</p>
</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Data Preprocessing](#-data-preprocessing)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Detailed Per-Class Performance](#-detailed-per-class-performance)
- [Error Analysis](#-error-analysis)
- [Comprehensive Model Comparison](#-comprehensive-model-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Contributors](#-contributors)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

**RiceLens AI** is a deep learning-based web application built with Streamlit to classify five different varieties of rice grains (`Arborio`, `Basmati`, `Ipsala`, `Jasmine`, and `Karacadag`). It allows users to upload rice images and compare predictions side by side between a lightweight **Custom CNN** trained from scratch and a **MobileNetV2** transfer-learning model.

### 🎓 Academic Context

- **Developer:** Dewangga
- **Student ID (NIM):** 202510370110031
- **Course:** Machine Learning
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Practical Examination (UAP)
- **Theme:** Agriculture / Food Tech
- **Data Type:** Image Classification

### 🌟 Project Highlights

- Compares two deep learning models: **Custom CNN** and **MobileNetV2**.
- Balanced subset of **10,000 images** (2,000 images per class) across 5 rice varieties.
- Reproducible split: **7,000 train / 1,500 val / 1,500 test**.
- Best held-out testing accuracy of **98.40%** with MobileNetV2 (Macro F1: `0.984`, Test Loss: `0.0466`).
- Lightweight baseline with Custom CNN achieving **98.00%** accuracy (Macro F1: `0.980`, Test Loss: `0.0675`) at only **1.34 MB**.
- Deployed live on Streamlit Community Cloud.

---

## 📊 Dataset

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset | Rice Image Dataset |
| Source | [Kaggle — Rice Image Dataset](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset) |
| Dataset Publisher | Murat KOKLU |
| Classes | 5 (`Arborio`, `Basmati`, `Ipsala`, `Jasmine`, `Karacadag`) |
| Samples per Class | 2,000 |
| Total Images Used | 10,000 |
| Model Input Dimensions | $160 \times 160 \times 3$ (RGB) |
| Dataset Distribution | Balanced |

### Class Distribution

| Class (Variety) | Training (70%) | Validation (15%) | Testing (15%) | Total |
|---|---:|---:|---:|---:|
| Arborio | 1,400 | 300 | 300 | 2,000 |
| Basmati | 1,400 | 300 | 300 | 2,000 |
| Ipsala | 1,400 | 300 | 300 | 2,000 |
| Jasmine | 1,400 | 300 | 300 | 2,000 |
| Karacadag | 1,400 | 300 | 300 | 2,000 |
| **Total (5 classes)** | **7,000** | **1,500** | **1,500** | **10,000** |

### 📈 Data Distribution Visualization

```text
Training     70%  ████████████████████████████  7,000
Validation   15%  ██████                        1,500
Testing      15%  ██████                        1,500
```

### 🌾 Rice Varieties

| Variety | General Characteristics |
|---|---|
| **Arborio** | Short, plump, and tends to be round. |
| **Basmati** | Very long and slender grains. |
| **Ipsala** | Large, long, and relatively thick grains. |
| **Jasmine** | Medium-long grains with slightly pointed ends. |
| **Karacadag** | Short-medium grains with a larger width ratio. |

---

## ⚙️ Data Preprocessing

```text
Kaggle Rice Image Dataset (muratkoklu/rice-image-dataset)
    ↓
Balanced Sampling (2,000 images / class)
    ↓
Stratified Split (7,000 Train / 1,500 Val / 1,500 Test)
    ↓
RGB Conversion & Resize (160 × 160)
    ↓
In-Model Rescaling Layer (input remains in [0, 255])
    ↓
Training / Validation / Held-out Testing
```

Because the rescaling layer is embedded directly inside both saved `.keras` models, the Streamlit app keeps input pixel values in `[0, 255]` during inference for consistent results.

---

## 🏗️ Models Architecture

### 1️⃣ Custom CNN (Baseline)
- Trained from scratch on the rice image dataset without pretrained weights.
- **Total Parameters:** `111,077`
- **Saved File Size:** `1.34 MB` (`cnn_rice.keras`)
- **Training Time:** `387.8 s` (~6.46 min)

### 2️⃣ MobileNetV2 (Transfer Learning)
- Built on the efficient ImageNet-pretrained MobileNetV2 architecture using depthwise separable convolutions and inverted residual blocks.
- **Total Parameters:** `2,422,597`
- **Saved File Size:** `22.61 MB` (`mobilenetv2_rice.keras`)
- **Training Time:** `597.5 s` (~9.96 min)

---

## 📊 Performance Comparison

### 🏆 Overall Model Performance

Evaluated on the same held-out test set of **1,500 images** (300 per class):

| Model | Test Accuracy | Macro F1 | Weighted F1 | Test Loss | Parameters | Training Time | Saved Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 98.00% | 0.9800 | 0.9800 | 0.0675 | 111,077 | 387.8 s (6.46 min) | **1.34 MB** |
| **MobileNetV2** | **98.40%** | **0.9840** | **0.9840** | **0.0466** | 2,422,597 | 597.5 s (9.96 min) | 22.61 MB |

### 📈 Visual Accuracy Comparison

```text
MobileNetV2   ████████████████████████████████████████  98.40%
Custom CNN    ███████████████████████████████████████▋  98.00%
```

### 💻 Training Curves (Accuracy & Loss)

![Training Curves](training_curves.png)

---

## 🎯 Detailed Per-Class Performance

### Custom CNN

| Variety | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Arborio | 0.9613 | 0.9933 | 0.9770 | 300 |
| Basmati | 0.9966 | 0.9633 | 0.9797 | 300 |
| Ipsala | 0.9967 | **1.0000** | **0.9983** | 300 |
| Jasmine | 0.9518 | 0.9867 | 0.9689 | 300 |
| Karacadag | 0.9965 | 0.9567 | 0.9762 | 300 |

### MobileNetV2

| Variety | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Arborio | 0.9677 | **1.0000** | 0.9836 | 300 |
| Basmati | **1.0000** | 0.9633 | 0.9813 | 300 |
| Ipsala | 0.9901 | **1.0000** | **0.9950** | 300 |
| Jasmine | 0.9636 | 0.9700 | 0.9668 | 300 |
| Karacadag | **1.0000** | 0.9867 | 0.9933 | 300 |

---

## 🔍 Error Analysis

Calculated directly from the held-out test set of **1,500 images**:

| Model | Correct Predictions | Incorrect Predictions |
|---|---:|---:|
| Custom CNN | 1,470 | 30 |
| **MobileNetV2** | **1,476** | **24** |

### Confusion Matrices

![Confusion Matrices](confusion_matrices.png)

- **Custom CNN** achieved **100% recall** on `Ipsala` (300/300 correct). Most errors occurred between `Basmati` → `Jasmine` (10) and `Karacadag` → `Arborio` (9).
- **MobileNetV2** achieved **100% recall** on both `Arborio` (300/300) and `Ipsala` (300/300), and **100% precision** on `Basmati` and `Karacadag`. The main remaining confusion was `Basmati` → `Jasmine` (11).

---

## ⚖️ Comprehensive Model Comparison

| Model | Strengths | Weaknesses | Suggested Use |
|---|---|---|---|
| **Custom CNN** | Very compact (**1.34 MB**); only 111k params; faster training (**387.8 s**); no pretrained dependency | Slightly lower accuracy (98.00%) and 6 more errors than MobileNetV2 | Lightweight deployment & edge devices |
| **MobileNetV2** | Highest test accuracy (**98.40%**), lowest test loss (**0.0466**), fewest errors (**24**) | Larger file size (22.61 MB, ~16.9× larger) and longer training (**597.5 s**) | Default accuracy-oriented classification |

---

## 🎨 Key Features

The Streamlit application (`app.py`) is organized into three interactive tabs:

1. **Prediksi Gambar**
   - Upload JPG, JPEG, or PNG rice images.
   - Predict using **Custom CNN**, **MobileNetV2**, or **Bandingkan Keduanya** side by side.
   - Displays predicted variety, confidence score, bar chart, and probability table for all 5 classes.

2. **Evaluasi & Perbandingan**
   - Summary comparison table across both models (Accuracy, Macro F1, Weighted F1, Loss, Parameters, Training Time, Size).
   - Interactive per-class metric viewer (Precision, Recall, F1-Score, Support).
   - Built-in display for `training_curves.png` and `confusion_matrices.png`.

3. **Info Varietas**
   - Reference table describing physical characteristics of the 5 rice varieties and dataset source link.

---

## 🚀 Installation

### Prerequisites
- Python 3.10+ (trained with TensorFlow `2.22.0`)
- Git and pip

### 1. Clone Repository
```bash
git clone https://github.com/leguler/ricelens-ai.git
cd ricelens-ai
```

### 2. Create & Activate Virtual Environment (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Streamlit App
```powershell
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

---

## 💻 Usage

1. Open the app locally or via the live demo URL.
2. In the sidebar, choose **Bandingkan Keduanya**, **Custom CNN**, or **MobileNetV2**.
3. Go to the **Prediksi Gambar** tab and upload a clear photo of rice grain(s) on a plain background.
4. View the predicted variety and confidence chart immediately.
5. Switch to **Evaluasi & Perbandingan** to explore test metrics, training curves, and confusion matrices.

---

## 🌐 Live Demo

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ricelens.streamlit.app/)

- **Live Web App:** [https://ricelens.streamlit.app/](https://ricelens.streamlit.app/)
- **GitHub Repository:** [https://github.com/leguler/ricelens-ai](https://github.com/leguler/ricelens-ai)

---

## 📁 Project Structure

```text
ricelens-ai/
├── .gitignore                 # Excludes local env and raw datasets
├── app.py                     # Main Streamlit web application
├── cnn_rice.keras             # Trained Custom CNN model (1.34 MB)
├── mobilenetv2_rice.keras     # Trained MobileNetV2 model (22.61 MB)
├── metadata.json              # Model metrics, class names, and dataset config
├── confusion_matrices.png     # Test set confusion matrix plots
├── training_curves.png        # Accuracy & loss curves
├── pyproject.toml             # Project metadata & dependencies
├── requirements.txt           # Python dependencies for deployment
└── README.md                  # Project documentation
```

---

## 🛠️ Technologies Used

![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22.0-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-red?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-Image%20Processing-blue)
![GitHub](https://img.shields.io/badge/GitHub-Version%20Control-181717?logo=github&logoColor=white)

---

## 📈 Future Improvements

1. Support multi-grain segmentation and counting in a single photo.
2. Add webcam capture for real-time rice variety scanning.
3. Expand dataset coverage to include local Indonesian rice varieties.
4. Apply model quantization (TFLite) for mobile deployment.

---

## 📚 References

- Koklu, M., Cinar, I., & Taspinar, Y. S. (2021). *Classification of rice varieties with deep learning methods*. Computers and Electronics in Agriculture. [Dataset on Kaggle](https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset)
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR. [Paper](https://arxiv.org/abs/1801.04381)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 👨‍💻 Contributors

- **Developer:** Dewangga — [@leguler](https://github.com/leguler)
- **NIM:** 202510370110031
- **Institution:** Universitas Muhammadiyah Malang
- **Course:** Machine Learning (UAP)

---

## 📝 License

Created for academic and educational purposes (UAP Machine Learning — Universitas Muhammadiyah Malang). The Rice Image Dataset remains subject to its original publisher's license on Kaggle.

---

## 🙏 Acknowledgments

- Murat KOKLU and Kaggle for providing the Rice Image Dataset.
- TensorFlow, Keras, and Streamlit open-source communities.
- Machine Learning course & Informatics Laboratory at Universitas Muhammadiyah Malang.

---

## 📊 Quick Stats

| Metric | Value |
|---|---|
| Best Test Accuracy | **98.40%** (MobileNetV2) |
| Best Macro F1-Score | **0.9840** (MobileNetV2) |
| Lowest Test Loss | **0.0466** (MobileNetV2) |
| Models Trained | 2 (Custom CNN & MobileNetV2) |
| Rice Varieties | 5 Classes |
| Total Images Used | 10,000 (2,000 / class) |
| Held-out Test Images | 1,500 |
| Smallest Model | **1.34 MB** (Custom CNN) |
| Fastest Training Time | **387.8 s** (Custom CNN) |