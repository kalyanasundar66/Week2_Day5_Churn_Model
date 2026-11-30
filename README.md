# Customer Churn Prediction Using Machine Learning

## Project Overview

This project predicts customer churn using machine learning techniques on the IBM Telco Customer Churn dataset.

The objective is to identify customers who are likely to discontinue their services and understand the factors associated with churn.

## Dataset

- Dataset: IBM Telco Customer Churn
- Records: 7,043
- Features: 21
- Training samples: 5,634
- Testing samples: 1,409

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Jupyter Notebook
- Joblib

## Project Workflow

1. Data loading and exploratory data analysis
2. Data cleaning and preprocessing
3. Feature engineering
4. Baseline model development
5. XGBoost model training and tuning
6. Model comparison and evaluation
7. Threshold selection
8. SHAP explainability
9. Customer churn prediction

## Model Performance

Final XGBoost test results:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8424 |
| Accuracy | 76.22% |
| Precision | 53.71% |
| Recall | 75.40% |
| F1-score | 62.74% |
| Classification threshold | 0.53 |

Confusion matrix:

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 792 | 243 |
| Actual Churn | 92 | 282 |

## SHAP Explainability

SHAP was used to explain predictions for three individual customers:

- Low-risk customer: 0.07% predicted churn probability
- Medium-risk customer: 34.63%
- High-risk customer: 97.83%

The individual waterfall plots and customer summary are available in `outputs/shap/`.

SHAP explains model behaviour and learned associations. It does not establish causation.

## Repository Structure

```text
Week2_Day5_Churn_Model/
├── models/
│   └── xgboost_churn_model.joblib
├── notebooks/
│   ├── 01_Data_and_EDA.ipynb
│   ├── 02_Features_and_Baseline_Models.ipynb
│   └── 03_XGBoost_Tuning_and_Comparison.ipynb
├── outputs/
│   ├── shap/
│   ├── predictions.csv
│   ├── model_comparison_results.csv
│   ├── baseline_model_results.csv
│   └── evaluation charts and feature importance files
├── presentations/
│   └── Customer_Churn_Prediction_Presentation.pptx
├── reports/
│   └── churn_prediction_report.md
├── scripts/
│   └── predict_new.py
├── src/
│   └── features.py
└── .gitignore
```

## How to Run

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies.
4. Download the IBM Telco Customer Churn dataset and place it in the expected data location.
5. Open the notebooks in Jupyter or VS Code.
6. Run the notebooks in numerical order.

## Model Prediction

The trained model is saved at:

`models/xgboost_churn_model.joblib`

The prediction script is:

`scripts/predict_new.py`

## Limitations

- The model is trained on a specific Telco customer dataset.
- Model performance may change on new customer populations.
- False positive predictions may lead to unnecessary retention campaigns.
- SHAP explanations describe model associations, not causal relationships.

## Author

Kalyana Sundar

GitHub: https://github.com/kalyanasundar66
