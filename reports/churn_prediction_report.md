# Customer Churn Prediction – Final Project Report

## 1. Problem
Customer churn affects business revenue and customer retention. The objective of this project is to predict customers who are likely to leave a telecommunications service so that the business can take preventive retention actions.

## 2. Data
The project uses the IBM Telco Customer Churn dataset containing 7,043 customer records and 21 columns. Customer information includes demographics, subscribed services, contract details, tenure and billing information. The data was divided into 80% training data and 20% testing data.

## 3. Method
Data cleaning, exploratory data analysis and feature engineering were performed. Logistic Regression, Random Forest and XGBoost models were compared. RandomizedSearchCV was used to tune the two selected baseline models. XGBoost was selected for deployment based on its F1 score. Class imbalance was handled using `scale_pos_weight`. A decision threshold of 0.53 was selected to target at least 75% churn recall. The complete preprocessing and prediction pipeline was saved using joblib.

## 4. Results

The selected XGBoost model was evaluated once on the held-out test dataset containing 1,409 customer records. A decision threshold of 0.53 was used to classify customers as likely to churn or not churn.

### Model Performance

| Evaluation Metric | Result |
|---|---:|
| ROC-AUC | 0.8424 |
| Accuracy | 76.22% |
| Precision | 53.71% |
| Recall | 75.40% |
| F1-score | 62.74% |
| Decision Threshold | 0.53 |

### Confusion Matrix

| Actual / Predicted | Not Churn | Churn |
|---|---:|---:|
| Not Churn | 792 | 243 |
| Churn | 92 | 282 |

![XGBoost Test Confusion Matrix](../outputs/xgboost_test_confusion_matrix.png)

### Interpretation

- **True Negatives (792):** Correctly identified customers who did not churn.
- **False Positives (243):** Customers predicted to churn who actually did not churn.
- **False Negatives (92):** Actual churners incorrectly predicted as not churning.
- **True Positives (282):** Correctly identified customers who churned.

The model achieved 75.40% recall, identifying approximately 75% of actual churners in the test dataset. The ROC-AUC of 0.8424 indicates good ability to distinguish between churn and non-churn customers.

### Feature Importance – Top Five

The XGBoost feature importance analysis identified the following important predictors of customer churn:

1. **Month-to-month contract:** Customers without long-term contracts may be more likely to leave. The business can consider suitable long-term contract offers.

2. **Fiber optic internet:** Internet service type is an important predictor. The business should review service quality and pricing.

3. **No online security:** Customers without online security may have different service requirements. Consider relevant service recommendations.

4. **No technical support:** Lack of technical support may be associated with customer dissatisfaction. Improve support availability and response times.

5. **DSL internet:** Internet service type contributes to churn predictions. Review customer satisfaction and service expectations.

These features show associations learned by the model. They do not prove that these factors directly cause customer churn.

## 5. Limitations
The model's predictions are not guaranteed to identify every customer who will churn. The selected threshold produces false positives as well as false negatives. Model performance may change when customer behaviour, pricing or services change. The model's feature importance values show associations, not causation.

## 6. Recommendations
The business can use churn probabilities to prioritize customer-retention activities. Customers identified as high risk can be contacted with relevant service support, contract options or retention offers. Model performance should be monitored regularly and retrained when new customer data becomes available.

**Conclusion:** The project developed an end-to-end customer churn prediction pipeline, from data analysis and model development to saving the model and generating predictions for new customers.