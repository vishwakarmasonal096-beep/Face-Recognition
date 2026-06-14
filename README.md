# 📊 Face Data Classifier & Protein Expression Analysis

An end-to-end Machine Learning pipeline and interactive web application designed to classify structured data using classical machine learning algorithms, class-balancing techniques, and Deep Learning (CNN). 

The repository features an experimentation notebook (`Facial Recognition.ipynb`) alongside a production-ready user interface (`streamlit_app.py`) for live classification testing.

---

## 🚀 Features

* **Data Preprocessing:** Automated feature scaling and feature-target separation.
* **Class Imbalance Resolution:** Integrated **SMOTE** (Synthetic Minority Over-sampling Technique) adjustments for handling uneven data classes.
* **Multi-Model Benchmark:** Comparative performance metrics inside the notebook for Random Forest, XGBoost, SVM, and a Convolutional Neural Network (CNN) via TensorFlow/Keras.
* **Interactive Dashboard:** A **Streamlit** application allowing users to upload a custom CSV dataset, retrain the model on the fly, view real-time metrics, and inspect feature importance graphs.

---

## 🛠️ Repository Structure

```text
├── Facial Recognition.ipynb     # Model prototyping, hyperparameter tuning & evaluation
├── streamlit_app.py             # Main code for the interactive Streamlit dashboard
├── requirements.txt             # Project runtime dependencies
└── README.md                    # Project documentation

📊 Model Performance Summary
Based on the experimentation dataset, both classical ensemble techniques and deep neural architectures achieved high baseline predictive metrics:
Model,Validation Accuracy,Key Observations
Random Forest,81.58%,High precision on major classes
XGBoost,81.58%,Best balance across minor target weights
CNN (TensorFlow),81.58%,Stable convergence over 50 epochs
SVM,78.95%,Struggled slightly with high feature dimensionality
