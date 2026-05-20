# DeepFake Detection Framework using XceptionNet, SVM, and Autoencoder Fusion

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?style=for-the-badge">
  <img src="https://img.shields.io/badge/scikit--learn-ML-yellow?style=for-the-badge">
  <img src="https://img.shields.io/badge/Status-Research%20Project-success?style=for-the-badge">
</p>

---

# Overview

This project presents a **hybrid DeepFake image detection framework** that combines deep learning, machine learning, and anomaly detection techniques to identify manipulated facial images with improved robustness and reliability.

The system integrates:

- **XceptionNet** for deep feature extraction
- **Support Vector Machine (SVM)** for classification
- **Autoencoder-based anomaly detection (AGAN-inspired approach)**
- **Fusion-based hybrid prediction mechanism**

Unlike traditional single-model approaches, this framework combines discriminative classification and reconstruction-error analysis to improve DeepFake detection performance.

---

# Key Features

- DeepFake vs Real image classification
- Transfer learning using pretrained XceptionNet
- SVM-based classification pipeline
- Autoencoder anomaly scoring
- Hybrid fusion evaluation strategy
- Modular and scalable architecture
- Research-oriented implementation
- Clean and reproducible workflow

---

# Project Objectives

- Develop a reliable DeepFake detection workflow
- Extract meaningful image embeddings using transfer learning
- Train and optimize SVM classification models
- Detect anomalous patterns using reconstruction loss
- Combine multiple detection strategies for improved robustness
- Evaluate performance using standard ML metrics

---

# Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Machine Learning | scikit-learn |
| Computer Vision | OpenCV |
| Data Processing | NumPy |
| Visualization | Matplotlib, Seaborn |
| Dataset Access | Kaggle API |

---

# Dataset

### Dataset Used
**DeepFake and Real Images Dataset** from Kaggle.

The dataset contains both authentic and manipulated facial images used for binary image classification tasks.

### Dataset Characteristics

- Real and fake facial image categories
- Suitable for DeepFake binary classification
- Used for feature extraction and anomaly analysis
- Supports transfer learning workflows

---

# System Architecture

```text
Input Images
      ↓
Data Preprocessing
      ↓
XceptionNet Feature Extraction
      ↓
 ┌───────────────────────────┐
 │                           │
 ↓                           ↓
SVM Classification      Autoencoder Training
 │                           │
 ↓                           ↓
Prediction Scores      Reconstruction Error
 └────────────┬──────────────┘
              ↓
      Hybrid Fusion Logic
              ↓
        Final Prediction
```

---

# Repository Structure

```text
src/
│
├── config.py                  # Configuration and hyperparameters
├── data_setup.py              # Dataset download and preprocessing
├── feature_extraction.py      # XceptionNet feature extraction
├── train_svm.py               # SVM training and evaluation
├── train_autoencoder.py       # Autoencoder training
├── evaluate_hybrid.py         # Hybrid model evaluation
└── utils.py                   # Shared helper functions

outputs/                       # Generated outputs/artifacts
requirements.txt               # Dependency list
.env.example                   # Kaggle API credential template
README.md                      # Project documentation
```

---

# Installation and Setup

## 1. Clone the Repository

```bash
git clone <your_repository_link>
cd <repository_name>
```

---

## 2. Create Virtual Environment

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

---

## 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

---

## 4. Configure Kaggle Credentials

Create a `.env` file using `.env.example` and add:

```env
KAGGLE_USERNAME=your_username
KAGGLE_KEY=your_api_key
```

---

## 5. Run the Complete Pipeline

```powershell
python src/data_setup.py
python src/feature_extraction.py
python src/train_svm.py
python src/train_autoencoder.py
python src/evaluate_hybrid.py
```

---

# Workflow Explanation

## Step 1 — Dataset Preparation
- Download and preprocess DeepFake dataset
- Organize image directories
- Normalize image inputs

## Step 2 — Feature Extraction
- Use pretrained XceptionNet to generate deep visual embeddings
- Extract high-level semantic image representations

## Step 3 — SVM Training
- Train Support Vector Machine classifier
- Optimize classification performance using extracted features

## Step 4 — Autoencoder Training
- Train autoencoder primarily on real-image feature distributions
- Learn reconstruction behavior of authentic images

## Step 5 — Hybrid Evaluation
- Combine SVM confidence scores with reconstruction anomaly scores
- Generate final prediction using weighted fusion strategy

---

# Model Performance

| Metric | Score |
|---|---|
| Validation Accuracy | 99.65% |
| Test Accuracy | 93.18% |

### Evaluation Metrics Used
- Accuracy
- Precision
- Recall
- F1-Score
- Reconstruction Loss Analysis

The hybrid framework demonstrated strong classification performance and improved robustness by combining classification and anomaly-based detection methods.

---

# Security and Repository Hygiene

- Sensitive files such as `.env`, `kaggle.json`, datasets, and trained models are excluded using `.gitignore`
- API credentials should never be uploaded publicly
- Local artifacts and environment files are ignored for repository cleanliness

---

# Research Publication

### Paper Title
**Detecting Deep Fake Images using Deep Learning and Generative Adversarial Networks**

### Conference
**5th International Conference on Soft Computing for Security Applications (ICSCSA-2025)**

### Organized By
Dhirajlal Gandhi College of Technology, Salem, Tamil Nadu

### Date
4th – 6th August 2025

---

# Collaboration Note

This repository represents a **collaborative academic research project** developed as part of a team initiative focused on DeepFake detection and AI-based image analysis.

---

# Team Members

- Surya Laharisha
- Sreeperumbudru Akshit
- Solipeta Srishanth Reddy
- Yadunandan Inala

---

# Future Enhancements

- Real-time inference API deployment
- Experiment tracking integration
- Improved calibration strategies
- Advanced robustness evaluation
- Multi-dataset benchmarking
- Explainable AI visualization modules
- Web-based prediction dashboard

---

# Why This Project Matters

DeepFake content poses serious challenges in areas such as:
- Digital media authenticity
- Cybersecurity
- Social misinformation
- Identity manipulation
- AI-generated media verification

This project explores how hybrid AI systems can improve manipulated media detection reliability using both classification and anomaly-detection strategies.

---

# License

This project is intended for:
- Academic Research
- Educational Purposes
- AI/ML Learning
- Experimental DeepFake Detection Studies
