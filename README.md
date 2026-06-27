# 💳 Credit Card Default Prediction System

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.103%2B-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-1.27%2B-FF4B4B)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E)

An end-to-end Machine Learning pipeline and web application designed to predict the probability of a client defaulting on their credit card payment next month. 

This project uses the **UCI Credit Card Default Dataset** to train a Random Forest Classifier and serves the predictions via a **FastAPI** backend. It includes two frontend options: a Python-based **Streamlit** dashboard and a lightweight **Vanilla HTML/JS** interface.

## ✨ Features
* **Machine Learning Model:** Random Forest Classifier optimized for class imbalance.
* **RESTful API:** Lightning-fast backend built with FastAPI and Pydantic for data validation.
* **Interactive Dashboards:** * A rich, Python-native UI built with Streamlit.
  * A lightweight, dependency-free Vanilla HTML/CSS/JS frontend.
* **Exploratory Data Analysis (EDA):** Jupyter Notebook/Python script detailing feature importance and demographic distributions.

## 🛠️ Tech Stack
* **Data Science & ML:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
* **Backend:** `FastAPI`, `uvicorn`, `pydantic`, `joblib`
* **Frontend:** `Streamlit`, HTML5, CSS3, Vanilla JavaScript

## 📂 Project Structure
```text
├── credit_model.pkl       # Serialized Machine Learning model & features list
├── main.py                # FastAPI backend server
├── ui.py                  # Streamlit frontend dashboard
├── index.html             # Vanilla HTML/JS frontend dashboard
├── model_training.py      # Script containing EDA and Model Training pipeline
├── UCI_Credit_Card.csv    # Dataset (or place in /data folder)
└── README.md              # Project documentation
