# Air Quality Index (AQI) Analyzer

## Overview

The Air Quality Index (AQI) Analyzer is a Machine Learning-based classification system designed to predict air quality categories using environmental pollutant measurements. The project leverages advanced preprocessing techniques, feature engineering, and ensemble learning algorithms to provide accurate AQI classification and environmental insights.
This project was developed to demonstrate the working of multiple supervised Machine Learning Classification algorithm.
---

## Objectives

* Analyze air quality data using Machine Learning techniques.
* Classify AQI levels based on pollutant concentrations.
* Compare multiple classification algorithms.
* Identify the most influential environmental factors affecting air quality.
* Build an efficient and scalable predictive analytics system.

---

## 🛠 Technologies Used

### Programming Language

* Python

### Machine Learning Libraries

* Scikit-Learn
* XGBoost

### Data Analysis

* Pandas
* NumPy

### Data Visualization

* Matplotlib
* Seaborn

### Model Persistence

* Joblib

### GUI Development

* Tkinter

---

## 📊 Dataset

The dataset contains environmental measurements collected from multiple monitoring stations, including pollutant concentration levels and corresponding AQI classifications. It was downloaded from the Kaggle. It is also pushed in this repository.

### Features

Examples of monitored pollutants include:

* PM2.5
* PM10
* NO₂
* SO₂
* CO
* O₃

The dataset contains more than 10,000 samples used for training and evaluation.

---

## 🔄 Project Workflow

### 1. Data Collection

Environmental air quality measurements were collected and organized into a structured dataset.

### 2. Data Preprocessing

The following preprocessing techniques were applied:

* Missing value handling
* Data cleaning
* Label encoding
* Feature scaling using StandardScaler
* Outlier analysis

### 3. Model Training

Multiple Machine Learning algorithms were trained and evaluated:

* Logistic Regression
* Random Forest Classifier
* K-Nearest Neighbors (KNN)
* Support Vector Machine (Linear SVC)
* Multi-Layer Perceptron (MLP)
* XGBoost Classifier

### 4. Hyperparameter Optimization

Model parameters were tuned to improve classification performance and generalization capability.

### 5. Evaluation

Models were evaluated using:

* Accuracy Score
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Cross Validation

---

## 📈 Results

### Best Performing Model

🏆 XGBoost Classifier

### Performance Metrics

* F1 score: 97%
* High Precision and Recall
* Strong Generalization Performance
* Robust Cross-Validation Results

The XGBoost model outperformed traditional machine learning algorithms and demonstrated excellent predictive capability for AQI classification.

---

## 📉 Feature Importance Analysis

Feature importance analysis was performed using XGBoost to identify the pollutants with the highest impact on air quality prediction.

Key findings indicated that:

* PM2.5
* NO₂

were among the most significant contributors to AQI classification.

---

## Graphical User Interface

A user-friendly GUI was developed using Tkinter, allowing users to:

* Enter pollutant values
* Generate AQI predictions
* View classification results
* Interact with the trained model without requiring programming knowledge

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/0xKhadijaa/AQI-Analyzer.git
```

Navigate to the project directory:

```bash
cd AQI-Analyzer
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python main.py
```
