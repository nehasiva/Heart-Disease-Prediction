# ❤️ Heart Disease Prediction System

An AI-powered Heart Disease Prediction System built using Machine Learning and Gradio. The application analyzes patient health parameters and predicts the likelihood of heart disease using a trained Logistic Regression model.

## 📌 Project Overview

Heart disease is one of the major health challenges worldwide. Early risk assessment can help people understand potential warning signs and seek appropriate medical evaluation.

This project demonstrates how Machine Learning can be used to analyze health-related data and build an interactive prediction application.

Users can enter patient health parameters through a web dashboard and receive a model-generated prediction.

## 🎯 Project Objectives

- Develop a Machine Learning model for heart disease prediction.
- Perform data cleaning and preprocessing.
- Explore health-related features through data visualization.
- Train and evaluate a classification model.
- Build an interactive web application using Gradio.
- Demonstrate an end-to-end Machine Learning workflow.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Gradio
- Joblib

## 📂 Project Structure

```text
Heart-Disease-Prediction/
│
├── screenshots/
│
├── processed.cleveland.data
├── app.py
├── data_preprocessing.py
├── eda.py
├── train_model.py
├── heart_disease_pipeline.pkl
├── heart_disease_model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## 📊 Dataset
**Dataset Source:** [UCI Machine Learning Repository – Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)

The project uses the Cleveland Heart Disease dataset from the UCI Machine Learning Repository.

- Total records: 303
- Total columns: 14
- Input features: 13
- Target variable: Heart disease presence

The original target values were converted into a binary classification:

- `0` – No heart disease
- `1` – Heart disease present

Missing values were handled during preprocessing.

## ⚙️ Machine Learning Workflow

1. Data collection
2. Data loading and inspection
3. Data cleaning and preprocessing
4. Missing-value treatment
5. Exploratory Data Analysis
6. Feature and target separation
7. Train-test splitting
8. Logistic Regression model training
9. Model evaluation
10. Model serialization using Joblib
11. Gradio application development
12. Interactive prediction

## 🤖 Model Performance

The project uses Logistic Regression for binary classification.

**Test accuracy: 86.89%**

### Classification Report

| Metric | Class 0 | Class 1 |
|---|---:|---:|
| Precision | 0.93 | 0.81 |
| Recall | 0.82 | 0.93 |
| F1-score | 0.87 | 0.87 |

Overall test accuracy: **86.89%**
### Confusion Matrix

| | Predicted: No Disease | Predicted: Disease |
|---|---:|---:|
| Actual: No Disease | 27 | 6 |
| Actual: Disease | 2 | 26 |
These results represent performance on the project's test split and should not be interpreted as clinical validation.

## 🖥️ Application Features

- Interactive Gradio dashboard
- Patient health parameter input
- Machine Learning-based prediction
- Prediction analysis display
- Confidence information
- Professional Charcoal & Gold interface


## 📸 Application Screenshots

### HeartCare AI Dashboard

![HeartCare AI Dashboard](dashboard.png)

### Patient Input Interface

![Patient Input](patient_input.png)

### Prediction Result

![Prediction Result](prediction_result.png)

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/nehasiva/Heart-Disease-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Heart-Disease-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

Open the local URL displayed in the terminal to access the dashboard.

## 🔮 Future Improvements

- Compare multiple classification algorithms.
- Perform hyperparameter tuning.
- Improve model evaluation using cross-validation.
- Add feature importance analysis.
- Improve application deployment.
- Expand evaluation using larger and more diverse datasets.

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes only. It is not a medical diagnostic tool and must not be used to diagnose, treat, or make medical decisions. Always consult a qualified healthcare professional for medical advice.

## 👩‍💻 Author

**Neha Siva**

AI & Machine Learning Project

GitHub: [@nehasiva](https://github.com/nehasiva)
