# 🇵🇰 Pakistan Multi-City Air Quality Prediction System

\<p align="center">   \<strong>An AI-powered air quality classification system for multiple cities in Pakistan.\</strong> \</p>

\<p align="center">   \<a href="[https://pakistan-air-quality-prediction-9stgawsldve7uqkutvwnfb.streamlit.app/](https://pakistan-air-quality-prediction-9stgawsldve7uqkutvwnfb.streamlit.app/)">     \<strong>🚀 Live Demo\</strong>   \</a>   \&nbsp; | \&nbsp;   \<a href="[https://github.com/LovishMALHI/Pakistan-Air-Quality-Prediction](https://github.com/LovishMALHI/Pakistan-Air-Quality-Prediction)">     \<strong>💻 GitHub Repository\</strong>   \</a> \</p>

---

## 📌 Overview

The **Pakistan Multi-City Air Quality Prediction System** is a machine learning and deep learning project designed to classify air quality conditions across 10 cities in Pakistan.

The project compares seven predictive models, ranging from traditional Machine Learning algorithms to Artificial Neural Networks, LSTM, and Transformer architectures.

It provides an interactive Streamlit dashboard where users can select a city, generate air quality predictions, compare model performance, and explore prediction history.

## 🎯 Objectives

- Develop a multi-city air quality classification system.
- Compare traditional Machine Learning and Deep Learning approaches.
- Evaluate sequential models, including LSTM and Transformer.
- Explore how historical air quality patterns influence classification.
- Deploy an interactive application for practical demonstration.

## 🌍 Dataset Information

| Attribute                | Description                         |
| ------------------------ | ----------------------------------- |
| Dataset                  | Pakistan Air Quality Dataset        |
| Total records            | 21,840                              |
| Cities                   | 10                                  |
| Records per city         | 2,184                               |
| Raw columns              | 26                                  |
| Date range               | November 6, 2025 – February 4, 2026 |
| Time interval            | Hourly                              |
| Sequence window          | 24 hours                            |
| Processed model features | 31                                  |
| Target classes           | 6                                   |

### Air Quality Categories

The system classifies air quality into six categories:

1. Good
2. Moderate
3. Unhealthy for Sensitive Groups
4. Unhealthy
5. Very Unhealthy
6. Hazardous

**Important:** The classification labels are derived from PM2.5 thresholds in the project dataset. They should not be interpreted as independently verified official AQI measurements.

## 🤖 Machine Learning & Deep Learning Models

Seven models are implemented and compared:

| Model                           | Category         |
| ------------------------------- | ---------------- |
| Logistic Regression             | Machine Learning |
| Linear SVM                      | Machine Learning |
| Random Forest                   | Machine Learning |
| Extra Trees                     | Machine Learning |
| Artificial Neural Network (ANN) | Deep Learning    |
| Long Short-Term Memory (LSTM)   | Deep Learning    |
| Transformer                     | Deep Learning    |

### Model Comparison Highlights

Based on the project's evaluation results:

- **Transformer:** Highest overall accuracy and weighted F1-score.
- **Random Forest:** Highest macro F1-score.
- **LSTM:** Highest macro recall.

These differences demonstrate why multiple evaluation metrics are important when comparing classification models.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Air Quality Dataset] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[24-Hour Sequence Preparation]
    D --> E[Model Training and Evaluation]

    E --> F[Machine Learning Models]
    E --> G[Deep Learning Models]

    F --> H[Model Comparison]
    G --> H

    H --> I[Saved Trained Models]
    I --> J[Streamlit Application]
    J --> K[Air Quality Prediction]
    J --> L[Model Comparison Dashboard]
    J --> M[Prediction History]
```

### Input Processing

- Sequential models use an input shape of `(24, 31)`.
- Traditional ML models and ANN use flattened 744-feature inputs.
- The application uses the preceding 24-hour historical window for classification.

## ✨ Application Features

The Streamlit application contains five main sections:

### 1. Home Dashboard

An overview of the project and its air quality prediction capabilities.

### 2. AQI Prediction

Select a supported city and generate predictions using the trained models.

### 3. Model Comparison

Explore and compare the performance of Machine Learning and Deep Learning models.

### 4. Prediction History

Review predictions generated during the current application session.

### 5. About Project

Explore project information, methodology, and implementation details.

## 🛠️ Technology Stack

- **Programming Language:** Python
- **Frontend / Dashboard:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Deep Learning:** PyTorch
- **Model Serialization:** Joblib, Pickle
- **Visualization:** Plotly
- **Version Control:** Git & GitHub
- **Deployment:** Streamlit Community Cloud
- **Large File Management:** Git LFS

## 📂 Project Structure

```text
Pakistan-Air-Quality-Prediction/
│
├── app.py
├── requirements.txt
├── .gitignore
├── .gitattributes
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── pak_air_quality_final_clean_v2.csv
│   └── prepared/
│
├── models/
│   ├── ann_model.pth
│   ├── lstm_model.pth
│   ├── transformer_model.pth
│   ├── random_forest.pkl
│   ├── extra_trees.pkl
│   ├── logistic_regression.pkl
│   ├── linear_svm.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
│
├── notebooks/
├── graphs/
└── results/
```

*Note: The structure above highlights the main project components; individual folders may contain additional files.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/LovishMALHI/Pakistan-Air-Quality-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Pakistan-Air-Quality-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🚀 Live Deployment

The project is deployed using Streamlit Community Cloud.

**Live Application:**

[https://pakistan-air-quality-prediction-9stgawsldve7uqkutvwnfb.streamlit.app/](https://pakistan-air-quality-prediction-9stgawsldve7uqkutvwnfb.streamlit.app/)

## 📊 Evaluation and Limitations

The project evaluates classification performance using multiple metrics, including accuracy, precision, recall, and F1-score.

Important considerations:

- Predictions are based on historical dataset windows, not live sensor readings.
- PM2.5-derived labels are not independently verified official AQI measurements.
- The prediction history is session-based.
- Linear SVM does not provide calibrated probability estimates.
- Model performance on the available dataset does not guarantee performance on future real-world measurements.

## 🔮 Future Improvements

- Integrate live air quality monitoring APIs and sensor data.
- Expand the dataset with additional cities and longer historical periods.
- Introduce real-time forecasting.
- Improve model generalization using additional environmental variables.
- Add persistent user prediction history.
- Explore explainable AI techniques for model interpretation.

## 👨‍💻 Author

**Lovish Kumar**

BS Artificial Intelligence Student
Sindh Madressatul Islam University, Karachi, Pakistan

**GitHub:** [https://github.com/LovishMALHI](https://github.com/LovishMALHI)

---

## 📜 License

This repository is available for educational and research purposes. Add a formal open-source license if you intend to grant specific reuse and distribution permissions.

---

\<p align="center">
&#x20; \<strong>Built with Python, Machine Learning, Deep Learning, and Streamlit 🇵🇰\</strong>
\</p>
