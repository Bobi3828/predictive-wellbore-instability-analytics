# Predictive Wellbore Instability Analytics

## Overview

Predictive Wellbore Instability Analytics is a machine learning project developed to identify drilling conditions associated with wellbore instability events before major operational problems occur.

The project combines drilling engineering knowledge with data science techniques to simulate and analyze instability risk using key drilling parameters such as mud weight, fluid loss, rate of penetration (ROP), torque, and formation reactivity.

The objective is to demonstrate how predictive analytics can support proactive drilling decisions, reduce non-productive time (NPT), and improve well delivery performance.

---

## Business Problem

Wellbore instability remains one of the leading causes of drilling challenges, including:

* Stuck pipe incidents.
* Excessive torque and drag.
* Poor hole cleaning.
* Lost circulation.
* Increased drilling costs.
* Non-productive time (NPT).

Traditional monitoring relies heavily on engineering judgment and manual interpretation of drilling data. This project explores how machine learning can assist engineers by identifying instability risk patterns earlier and more consistently.

---

## Project Objectives

* Build a complete end-to-end data science workflow.
* Simulate realistic drilling and mud system data.
* Engineer domain-specific drilling features.
* Develop predictive machine learning models.
* Evaluate model performance using industry-standard metrics.
* Demonstrate practical oil and gas analytics applications.

---

## Dataset

A synthetic drilling dataset containing 2,500 observations was generated to represent realistic drilling operations.

### Variables

| Variable             | Description                     |
| -------------------- | ------------------------------- |
| Mud Weight           | Drilling fluid density (ppg)    |
| PV                   | Plastic Viscosity               |
| YP                   | Yield Point                     |
| Fluid Loss           | API Fluid Loss                  |
| ECD                  | Equivalent Circulating Density  |
| ROP                  | Rate of Penetration             |
| Torque               | Surface Torque                  |
| RPM                  | Rotary Speed                    |
| Depth                | Measured Depth                  |
| Formation Reactivity | Geological reactivity indicator |
| Instability Event    | Target variable                 |

---

## Feature Engineering

Additional drilling-performance features were created:

### Yield Point to Plastic Viscosity Ratio

- Measures rheological efficiency.

### Hydraulic Efficiency

- Evaluates drilling performance relative to circulating density.

### Depth-Normalized Torque

- Standardizes torque across different drilling depths.

---

## Project Workflow


Raw Drilling Data
        ↓
Data Cleaning
        ↓
Feature Engineering
        ↓
Exploratory Data Analysis
        ↓
Model Training
        ↓
Model Evaluation
        ↓
Business Insights


---

## Machine Learning Models

Three classification algorithms were evaluated:

### Logistic Regression

- Baseline linear classification model.

### Random Forest

- Ensemble learning model for capturing non-linear relationships.

### XGBoost

- Gradient boosting algorithm optimized for predictive performance.

---

## Results

| Model               | Accuracy | ROC-AUC |
| ------------------- | -------: | ------: |
| Logistic Regression |    83.2% |   0.921 |
| Random Forest       |    88.6% |   0.957 |
| XGBoost             |    89.2% |   0.961 |

### Best Model

**XGBoost**

* Accuracy: 89.2%
* ROC-AUC: 0.961

---

## Key Findings

The analysis identified several factors associated with increased instability risk:

* Elevated fluid loss.
* Increased rate of penetration.
* Higher formation reactivity.
* Reduced mud weight.
* Increased torque levels.

These findings align with common drilling challenges observed during well construction operations.

---

## Technologies Used

### Programming

* Python

### Data Analysis

* Pandas
* NumPy

### Machine Learning

* Scikit-Learn
* XGBoost

### Visualization

* Matplotlib

---

## Repository Structure


Predictive-Wellbore-Instability-Analytics/

│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── evaluation.py
│   └── visualization.py
│
├── outputs/
│   ├── figures/
│   └── model_results/
│
├── generate_dataset.py
├── main.py
├── requirements.txt
└── README.md


---

## Future Improvements

Planned enhancements include:

* Real-time drilling data integration.
* Hyperparameter optimization.
* Model explainability using SHAP.
* Power BI operational dashboard.
* Time-series prediction capabilities.
* Deployment using Streamlit.

---

## Author

Obua Innocent

Drilling & Completion Fluids Engineer | Data Analytics Professional

Background in drilling engineering, wellbore stability, and operational data analysis with a growing focus on machine learning applications for oil and gas operations.

---

## Disclaimer

This project uses a synthetic dataset created for educational and portfolio purposes. It is intended to demonstrate machine learning workflows and drilling analytics concepts rather than serve as a production-ready wellbore stability prediction system.
