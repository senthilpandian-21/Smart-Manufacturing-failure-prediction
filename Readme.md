# Smart Manufacturing Failure Prediction System

An end-to-end Machine Learning based predictive maintenance system that predicts machine failures before breakdown occurs in industrial manufacturing environments.

Designed for smart factories and Industry 4.0 manufacturing systems.

---

## Project Overview

Manufacturing industries depend heavily on continuous machine operation.

Unexpected machine failures cause:

- Production downtime
- Revenue loss
- High maintenance cost
- Reduced operational efficiency
- Supply chain delays

This project predicts machine failures early using Machine Learning models and provides maintenance alerts.

---

## Problem Statement

Traditional maintenance systems wait until a machine fails.

This causes:

- Unexpected shutdowns
- Increased repair costs
- Delayed production cycles

Goal:

Build an intelligent system that predicts machine failure before breakdown.

---

## Business Use Case

Applicable for manufacturing companies such as:

- Toyota production systems
- Fanuc industrial robots
- Mitsubishi industrial automation
- Hitachi manufacturing plants

System helps industries reduce unexpected downtime and optimize maintenance schedules.

---

## Features

The system performs:

### 1. Machine Failure Prediction

Predict whether machine is:

- Healthy
- Needs maintenance soon
- High failure probability

### 2. Anomaly Detection

Detect unusual machine behavior using unsupervised learning.

Examples:

- Sudden temperature spike
- Torque anomaly
- Rotational speed abnormality

### 3. Machine Behavior Clustering

Group machines based on operational patterns.

Clusters:

- Normal machine
- Overloaded machine
- High wear risk machine

### 4. Maintenance Alert System

Generate intelligent alerts.

Example:

ALERT: Immediate maintenance required.

### 5. Real Time API System

Accept sensor data and return predictions.

### 6. Interactive Dashboard

Live machine monitoring dashboard.

---

## Machine Learning Models Used

### Supervised Learning

- Random Forest
- Decision Tree
- Logistic Regression

### Ensemble Learning

- XGBoost
- AdaBoost
- Gradient Boosting

### Unsupervised Learning

- K-Means Clustering
- Isolation Forest

---

## Dataset Features

Input features:

- Machine Type
- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear

Target:

- Machine Failure

---

## Project Architecture

Sensors / IoT Device
        ↓
Data Collection
        ↓
Preprocessing Pipeline
        ↓
ML Model Training
        ↓
Failure Prediction
        ↓
Anomaly Detection
        ↓
Behavior Clustering
        ↓
FastAPI Backend
        ↓
Streamlit Dashboard
        ↓
Maintenance Alert System

---

## Folder Structure

smart-manufacturing-project/

data/
    machine_data.csv

notebooks/
    EDA.ipynb

src/
    preprocess.py
    train.py
    predict.py
    anomaly.py
    clustering.py

app/
    dashboard.py
    api.py

models/
    best_model.pkl
    scaler.pkl
    anomaly_model.pkl
    clustering_model.pkl

results/
    model_results.csv

requirements.txt

README.md

---

## Tech Stack

Language:

- Python

Libraries:

- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

Deployment:

- FastAPI
- Streamlit

Visualization:

- Matplotlib
- Jupyter Notebook

---

## Installation

Clone repository

git clone <your repository>

Install dependencies

pip install -r requirements.txt

Train models

python train.py

Run dashboard

streamlit run dashboard.py

Run API

uvicorn api:app --reload

---

## Example Prediction Output

Input:

Machine Type = 1  
Air Temperature = 302  
Process Temperature = 311  
RPM = 2500  
Torque = 72  
Tool Wear = 180

Output:

Machine Health = High Failure Probability

Anomaly Detection = Abnormal Behavior Detected

Behavior Cluster = High Wear Risk Machine

Maintenance Alert = Immediate Maintenance Required

---

## Future Improvements

Possible improvements:

- Deep Learning based failure prediction
- IoT sensor integration
- Edge device deployment
- Real-time MQTT streaming
- Digital twin simulation
- Remaining Useful Life prediction

---

## Research Applications

Can be applied in:

- Smart Manufacturing
- Predictive Maintenance
- Industrial AI
- Industry 4.0
- Industrial IoT systems

---

## Author

Built as a Machine Learning project focused on industrial predictive maintenance and smart manufacturing automation.