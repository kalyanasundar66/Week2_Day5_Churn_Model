# Customer Churn Prediction – Final Project Report

## 1. Problem
Customer churn affects business revenue and customer retention. The objective of this project is to predict customers who are likely to leave a telecommunications service so that the business can take preventive retention actions.

## 2. Data
The project uses the IBM Telco Customer Churn dataset containing 7,043 customer records and 21 columns. Customer information includes demographics, subscribed services, contract details, tenure and billing information. The data was divided into 80% training data and 20% testing data.

## 3. Method
Data cleaning, exploratory data analysis and feature engineering were performed. Logistic Regression, Random Forest and XGBoost models were compared. RandomizedSearchCV was used to tune the two selected baseline models. XGBoost was selected for deployment based on its F1 score. Class imbalance was handled using `scale_pos_weight`. A decision threshold of 0.53 was selected to target at least 75% churn recall. The complete preprocessing and prediction pipeline was saved using joblib.

## 4. Results
The final XGBoost model achieved the following results on the held-out test dataset:

- ROC-AUC: 0.8424
- F1-score: 0.6274
- Recall: 75.40%
- Precision: 53.71%
- Accuracy: 76.22%

The model was saved as `xgboost_churn_model.joblib`. A prediction script was developed to process new customer CSV files and generate churn probabilities and predictions.

## 5. Limitations
The model's predictions are not guaranteed to identify every customer who will churn. The selected threshold produces false positives as well as false negatives. Model performance may change when customer behaviour, pricing or services change. The model's feature importance values show associations, not causation.

## 6. Recommendations
The business can use churn probabilities to prioritize customer-retention activities. Customers identified as high risk can be contacted with relevant service support, contract options or retention offers. Model performance should be monitored regularly and retrained when new customer data becomes available.

**Conclusion:** The project developed an end-to-end customer churn prediction pipeline, from data analysis and model development to saving the model and generating predictions for new customers.