# 💧 JalRakshak – Smart Water Quality Monitoring and Prediction System

🚀 **Live Demo:** https://jalrakshak-shrishtika.streamlit.app/

## 📌 Project Overview

JalRakshak is a Machine Learning-based web application designed to predict water potability using nine water-quality parameters.

The application allows users to enter water-quality measurements and receive a machine-learning prediction indicating whether the sample belongs to the potable or non-potable class.

It also provides model performance metrics, prediction history, and downloadable prediction records through an interactive Streamlit dashboard.

## 🎯 Objectives

- Predict water potability using Machine Learning.
- Analyze important water-quality parameters.
- Provide an interactive and user-friendly dashboard.
- Maintain prediction history.
- Evaluate and compare machine-learning models.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Web Framework:** Streamlit
- **Numerical Computing:** NumPy
- **Data Analysis:** Pandas
- **Data Visualization:** Plotly
- **Machine Learning:** NumPy-based Logistic Regression and Decision Tree

## 📊 Dataset

The project uses a Water Potability dataset containing 3,276 observations and 10 columns.

### Input Features

1. pH
2. Hardness
3. Solids
4. Chloramines
5. Sulfate
6. Conductivity
7. Organic Carbon
8. Trihalomethanes
9. Turbidity

### Target Variable

- **0:** Not Potable
- **1:** Potable

## 🤖 Machine Learning Approach

The project uses two candidate algorithms:

- Logistic Regression
- Decision Tree

The models are compared using a validation split. The selected model is evaluated on a separate test split.

The selected model in the current version is:

**NumPy Decision Tree (depth=7)**

## 📈 Model Performance

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 63.26% |
| Balanced Accuracy | 56.66% |

### Class-wise Performance

| Metric | Class 0 | Class 1 |
|---|---:|---:|
| Precision | 0.65 | 0.56 |
| Recall | 0.87 | 0.27 |
| F1-score | 0.74 | 0.36 |

**Note:** The model has limited recall for the potable class. Its predictions are educational estimates and must not be used as a substitute for laboratory water-quality testing.

## ✨ Key Features

- Interactive water-quality prediction.
- Nine water-quality input parameters.
- Potability and non-potability probabilities.
- Model performance evaluation.
- Prediction history tracking.
- CSV download functionality.
- Interactive dashboard and visualizations.

## 📁 Project Structure

```text
JalRakshak/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── data/
│   └── water_potability.csv
│
├── models/
│   └── water_model.pkl
│
└── reports/
```

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd JalRakshak
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train_model.py
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

## 🔮 Future Scope

- Improve model accuracy and class-wise recall.
- Add more advanced machine-learning algorithms.
- Integrate real-time water-quality sensors.
- Develop a mobile-friendly interface.
- Add downloadable model evaluation reports.

## ⚠️ Disclaimer

JalRakshak is an educational machine-learning project. Its predictions are not certified water-safety assessments. Always use appropriate laboratory testing to determine whether water is safe for drinking.

## 👩‍💻 Project Information

**Project Name:** JalRakshak – Smart Water Quality Monitoring and Prediction System

**Domain:** Machine Learning | Data Science | Web Development

**Status:** Under Development
## 📸 Project Screenshots

### 1. Home Dashboard
![Home Dashboard](screenshots/Screenshot%202026-12-27%20130818.png)

### 2. Water Quality Prediction
![Water Quality Prediction](screenshots/Screenshot%202026-12-27%20130920.png)

### 3. Prediction Results
![Prediction Results](screenshots/Screenshot%202026-12-27%20130935.png)

### 4. Model Performance
![Model Performance](screenshots/Screenshot%202026-12-27%20131000.png)

### 5. Prediction History
![Prediction History](screenshots/Screenshot%202026-12-27%20131049.png)

### 6. About JalRakshak
![About JalRakshak](screenshots/Screenshot%202026-12-27%20131120.png)