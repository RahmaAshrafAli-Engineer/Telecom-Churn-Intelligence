# 📡 Telecom Churn Intelligence
### AI-Powered Customer Churn Prediction & Explainable Analytics

<p align="center">
  <strong>Turning Customer Data into Predictive Insights</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-XGBoost-orange" />
  <img src="https://img.shields.io/badge/Explainable%20AI-SHAP-purple" />
  <img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

---

## 🚀 Project Overview

**Telecom Churn Intelligence** is an end-to-end Machine Learning application designed to predict customer churn in the telecommunications industry.

Customer churn is a major challenge for telecom companies, as losing existing customers can negatively affect revenue and long-term business growth.

This project leverages predictive analytics and Explainable AI to identify customers who are more likely to discontinue their subscriptions, understand the factors influencing churn predictions, and support data-driven customer retention strategies.

The system combines a trained **XGBoost classification model**, optimized decision threshold, **SHAP-based model explainability**, and an interactive **Streamlit dashboard**.

## 🎯 Project Objectives

- Predict whether a customer is likely to churn.
- Identify high-risk customers before they leave.
- Analyze customer behavior and subscription patterns.
- Understand the most influential factors behind churn.
- Evaluate and compare multiple Machine Learning algorithms.
- Translate model predictions into actionable retention insights.
- Deploy the trained model through an interactive web application.

## 📊 Dataset Overview

The project uses a telecom customer churn dataset containing:

| Attribute | Value |
|---|---:|
| Total Records | 7,043 |
| Original Columns | 16 |
| Input Features | 15 |
| Target Variable | Churn |
| Non-Churn Customers | 5,174 (73.46%) |
| Churn Customers | 1,869 (26.54%) |

### Feature Categories

**Customer Information**
- Gender
- Senior Citizen
- Partner
- Dependents

**Account Information**
- Tenure
- Contract
- Payment Method
- Paperless Billing

**Services Information**
- Phone Service
- Multiple Lines
- Internet Service
- Online Security
- Online Backup
- Device Protection
- Tech Support
- Streaming TV
- Streaming Movies

**Financial Information**
- Monthly Charges
- Total Charges

*Note: The deployed model uses 15 selected input features. Customer ID is treated as an identifier, not a predictive feature.*

## 🧠 Machine Learning Workflow

The project follows a structured Machine Learning pipeline:

1. **Data Understanding & EDA**
   - Dataset inspection and statistical analysis.
   - Churn distribution analysis.
   - Customer behavior exploration.
   - Missing-value investigation.
   - Feature relationship analysis.

2. **Data Preprocessing**
   - Missing-value handling.
   - Numerical data conversion.
   - Categorical feature encoding.
   - Numerical feature scaling.
   - Train-test splitting using stratification.

3. **Model Development**
   - Logistic Regression
   - Random Forest
   - XGBoost
   - CatBoost

4. **Model Evaluation**
   - Cross-validation.
   - Precision and Recall analysis.
   - F1-score comparison.
   - ROC-AUC and PR-AUC evaluation.

5. **Model Optimization**
   - Hyperparameter tuning.
   - Out-of-fold prediction analysis.
   - Classification threshold optimization.

6. **Explainable AI**
   - Global feature importance analysis using SHAP.
   - Identification of influential churn indicators.
   - Business interpretation of model behavior.

7. **Deployment**
   - Model pipeline serialization.
   - Interactive Streamlit application.
   - Real-time customer risk prediction.

## 🏆 Final Model: XGBoost Classifier

After evaluating multiple classification algorithms, **XGBoost** was selected as the final model.

The classification threshold was optimized to **0.54** using out-of-fold training predictions.

### Final Test Performance

Evaluated on a held-out test set of 1,409 customers.

| Metric | Score |
|---|---:|
| Accuracy | 75.51% |
| Precision | 52.65% |
| Recall | 77.01% |
| F1-Score | 62.54% |
| ROC-AUC | 84.61% |
| PR-AUC | 66.17% |

### Confusion Matrix

| | Predicted: No Churn | Predicted: Churn |
|---|---:|---:|
| Actual: No Churn | 776 | 259 |
| Actual: Churn | 86 | 288 |

**Performance Interpretation**

- **77.01% Recall:** The model identifies a substantial proportion of actual churn customers.
- **84.61% ROC-AUC:** The model demonstrates good discrimination between churn and non-churn customers.
- **52.65% Precision:** There is room to reduce false-positive churn predictions.
- **66.17% PR-AUC:** Measures precision-recall performance under the imbalanced target distribution.

These results highlight the model's potential as a customer retention decision-support tool.

## 🔍 Explainable AI – SHAP Analysis

Predictive performance alone is not enough. Understanding why a model makes a prediction is essential for business applications.

SHAP (SHapley Additive exPlanations) was used to analyze global feature importance and identify the strongest contributors to the model's predictions.

### Top Influential Features

| Feature | Importance |
|---|---:|
| Contract | 29.83% |
| Tenure | 14.10% |
| Internet Service | 11.42% |
| Online Security | 9.95% |
| Payment Method | 7.73% |
| Monthly Charges | 6.65% |
| Total Charges | 5.31% |

The four most influential features account for approximately **65.30%** of the reported global SHAP importance.

**Key Insight:** Contract type, customer tenure, and service-related characteristics play important roles in the model's churn predictions.

*Note: SHAP importance represents model contribution patterns, not causal relationships. The reported global feature importance is based on the model analysis and is not recalculated for every customer inside the application.*

## 🖥️ Interactive Streamlit Application

The project includes a multi-page dashboard that makes the trained model accessible through an interactive interface.

### Application Modules

| Module | Description |
|---|---|
| Executive Dashboard | Overview of customer churn patterns and key business metrics. |
| Customer Prediction | Interactive customer inputs and churn probability estimation. |
| Model Performance | Evaluation metrics, model comparisons, and confusion matrix. |
| Explainable AI | SHAP-based global feature importance insights. |
| About Project | Project methodology, technical details, and development information. |

### Prediction Capabilities

- Customer-level churn probability.
- Risk classification.
- Interactive prediction results.
- Customer retention recommendations.
- Explainable model insights.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost, CatBoost |
| Explainable AI | SHAP |
| Deployment | Streamlit |
| Model Persistence | Joblib |

## 📂 Project Structure

```text
Telecom-Churn-Intelligence/
│
├── app_churn_redesign (1).py
│
├── artifacts/
│   ├── churn_xgboost_pipeline.pkl
│   └── churn_threshold.pkl
│
├── assets/
│
├── pages/
│
├── utils/
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

*The structure above represents the intended deployment layout. Keep the actual filenames and folders consistent with your repository.*

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd Telecom-Churn-Intelligence
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run "app_churn_redesign (1).py"
```

Open the local URL provided by Streamlit in your browser.

## 💡 Business Value

The system demonstrates how Machine Learning can support telecom customer retention by:

- Detecting customers with elevated churn risk.
- Helping retention teams prioritize customer outreach.
- Identifying influential customer and service characteristics.
- Supporting targeted retention campaigns.
- Improving the use of customer analytics in business decisions.

The application is intended as a decision-support system, not an automated replacement for business judgment.

## 🔮 Future Improvements

Potential next development steps include:

- Further feature engineering and feature selection.
- Additional model optimization and benchmarking.
- Precision and recall optimization based on business costs.
- More advanced customer segmentation.
- Individual-level SHAP explanations.
- Model monitoring and drift detection.
- Integration with live customer data sources.
- Cloud deployment.

## 👩‍💻 Author

**Rahma Ashraf Ali Faragallah**

AI & Machine Learning Developer

Focused on building intelligent, data-driven solutions through Machine Learning, predictive analytics, and Explainable AI.

- **GitHub:** [RahmaAshrafAli-Engineer](https://github.com/RahmaAshrafAli-Engineer)
- **LinkedIn:** [Rahma Faragallah](https://linkedin.com/in/rahma-faragallah-22b132321)

---

<p align="center">
  <strong>Telecom Churn Intelligence</strong><br/>
  Turning Data into Decisions. Predicting Churn. Enabling Retention.
</p>
