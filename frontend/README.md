# Smart Used Vehicle Resale Price Prediction and Market Intelligence System Using Machine Learning

A machine learning-powered web platform that estimates used vehicle resale prices and provides market insights with explainable AI.

## 🌐 Live Project

- **Website:** https://used-vehicle-intelligence-frontend.onrender.com
- **Backend API:** https://used-vehicle-intelligence.onrender.com
- **API Documentation:** https://used-vehicle-intelligence.onrender.com/docs

## 📌 Project Overview

Buying and selling used vehicles can be challenging because resale prices depend on several factors, including vehicle age, kilometres driven, fuel type, engine capacity, mileage, and maximum power.

This project addresses that problem by developing a machine learning-based vehicle price prediction system. Users can enter vehicle specifications and receive an estimated resale price, an estimated price range, and an explanation of the factors influencing the prediction.

The platform also provides market intelligence through interactive visualisations and model performance metrics.

## 🎯 Objectives

- Predict used vehicle resale prices using machine learning.
- Analyse the relationship between vehicle specifications and resale value.
- Compare machine learning models and select a suitable model.
- Provide explainable predictions through feature-level analysis.
- Present market trends through an interactive web dashboard.

## ✨ Key Features

### 1. Vehicle Price Prediction
- Accepts vehicle specifications through an interactive form.
- Predicts the estimated resale price.
- Displays an estimated price range.

### 2. Explainable AI
- Uses Local Reference-Profile Feature Ablation.
- Displays feature-wise estimated influence on the prediction.
- Identifies positive, negative, and neutral influences.
- Helps users understand how the prediction changes relative to reference profiles.

### 3. Market Intelligence Dashboard
- Brand-wise price comparison.
- Fuel-type comparison.
- Transmission-wise price analysis.
- Vehicle age trends.
- Driven-distance comparison.

### 4. Model Performance
- Displays MAE, RMSE, and R².
- Compares Random Forest and Extra Trees.
- Presents training and testing dataset information.

## 🧠 Machine Learning Methodology

The project follows these stages:

1. Dataset collection.
2. Data cleaning and preprocessing.
3. Exploratory data analysis.
4. Feature preparation.
5. Model training.
6. Model evaluation and comparison.
7. Model selection.
8. Prediction API development.
9. Explainable AI integration.
10. Frontend and backend deployment.

### Models Evaluated

- Random Forest Regressor
- Extra Trees Regressor

**Selected Model: Extra Trees Regressor**

Extra Trees was selected because it achieved a lower Mean Absolute Error in the model comparison.

### Model Evaluation Results

| Metric | Extra Trees |
|---|---:|
| MAE | 78,045.22 |
| RMSE | 152,330.12 |
| R² Score | 0.9276 |

The R² score indicates that the model explains approximately 92.76% of the variance in the test dataset. It should not be interpreted as prediction accuracy.

## 🔍 Explainable AI Approach

The project implements **Local Reference-Profile Feature Ablation**.

This approach evaluates how the model prediction changes when individual input features are replaced with reference-profile values.

The system presents the resulting differences as:
- Increasing influence
- Decreasing influence
- Neutral influence

These values represent model sensitivity relative to the selected reference profile. They do not establish causal relationships between vehicle features and resale prices.

## 🛠️ Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | HTML, CSS, JavaScript |
| Backend | FastAPI |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Storage | Joblib |
| API Communication | REST API |
| Version Control | Git, GitHub |
| Deployment | Render |

## 🏗️ System Architecture

```text
          USER
            |
            v
    FRONTEND WEBSITE
     HTML, CSS, JS
            |
            v
       FASTAPI BACKEND
            |
       +----+-----+
       |          |
       v          v
  ML MODEL    DASHBOARD
 Extra Trees   ANALYTICS
       |
       v
  PRICE PREDICTION
       |
       v
  EXPLAINABLE AI
       |
       v
 PREDICTION + FEATURE
     INFLUENCES
       |
       v
   USER INTERFACE
```

## 📂 Project Structure

```text
used-vehicle-intelligence/
│
├── backend/
│   ├── __init__.py
│   ├── main.py
│   └── train_model.py
│
├── dataset/
│   └── Car details v3.csv
│
├── models/
│   ├── vehicle_model.pkl
│   └── model_metrics.json
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── script.js
│   └── README.md
│
├── requirements.txt
└── README.md
```

## 🚀 Running the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/Shivarakkshana-07/used-vehicle-intelligence.git
```

### 2. Navigate to the Project

```bash
cd used-vehicle-intelligence
```

### 3. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the Backend

```bash
python -m uvicorn backend.main:app --reload
```

### 6. Open the Frontend

Open `frontend/index.html` using VS Code Live Server.

## 📊 Dataset

The project uses the CarDekho used-car dataset (`Car details v3.csv`) for model development and evaluation.

The dataset contains vehicle-related attributes such as:
- Vehicle name and year
- Selling price
- Kilometres driven
- Fuel type
- Seller type
- Transmission
- Ownership
- Mileage
- Engine capacity
- Maximum power
- Seating capacity

## 🔮 Future Enhancements

- Integrate updated used-vehicle market listings.
- Expand the dataset with additional vehicle brands and models.
- Improve prediction explanations with additional explainability techniques.
- Introduce location-based resale price analysis.
- Develop more detailed market trend comparisons.

## 👩‍💻 Developer

**Shivarakkshana S**

BE Computer Science and Engineering Student

GitHub: https://github.com/Shivarakkshana-07

## 📜 Project Note

This project was developed as a machine learning and data science project to explore used vehicle price prediction, market intelligence, and explainable AI.

