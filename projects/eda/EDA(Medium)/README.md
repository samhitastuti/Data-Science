# Telecom Customer Churn Prediction

## Project overview

This project builds machine-learning models to identify telecom
customers who are likely to churn. The business objective is to help a
telecom retention team prioritize customers for retention calls while
balancing two types of mistakes:

-   **False negative (FN):** A customer is predicted not to churn but
    actually churns. The retention team may miss an opportunity to
    retain that customer.
-   **False positive (FP):** A customer is predicted to churn but
    actually stays. The team may spend time and resources on an
    unnecessary retention call.

The dataset contains 7,043 customer records and 21 columns, with `Churn`
as the target variable.

## Dataset and preprocessing

### Dataset overview

  Item                            Result
  --------------------- ----------------
  Total records                    7,043
  Total columns                       21
  Non-churn customers     5,174 (73.46%)
  Churn customers         1,869 (26.54%)
  Duplicate rows                       0
  Training records           5,634 (80%)
  Test records               1,409 (20%)

The data was split using an 80/20 stratified train-test split with
`random_state=42`. Stratification preserved the churn distribution in
both sets.

### Handling `TotalCharges`

`TotalCharges` was initially stored as an object/string column. There
were 11 blank string values, although pandas did not initially report
them as null values.

Inspection showed that all 11 records had: - `tenure = 0` -
`Churn = No` - A positive `MonthlyCharges` value

These records represent customers with zero tenure and no accumulated
total charges. The blank values were converted to numeric values and
filled with `0`, rather than using mean or median imputation.

The `customerID` column was removed because it is an identifier rather
than a useful predictive feature. The target was encoded as `No = 0` and
`Yes = 1`.

### Preprocessing pipeline

-   Numeric features: median imputation followed by standardization.
-   Categorical features: most-frequent imputation followed by one-hot
    encoding.
-   Unknown categorical values are ignored by the encoder.
-   Preprocessing is included inside each scikit-learn pipeline, so it
    is fitted separately within each cross-validation training fold.

## Baseline model

A majority-class `DummyClassifier` predicted `No Churn` for every
customer.

  Metric                      Baseline result
  ------------------------- -----------------
  Accuracy                             73.46%
  Precision (churn class)                0.00
  Recall (churn class)                   0.00
  F1 (churn class)                       0.00

Confusion matrix:

                 Predicted No   Predicted Yes
  ------------ -------------- ---------------
  Actual No             1,035               0
  Actual Yes              374               0

The baseline achieves 73.46% accuracy simply because non-churners are
the majority class. However, it detects none of the churners. This
demonstrates why accuracy alone is not sufficient for this imbalanced
classification problem.

## Models evaluated

Ten configurations were evaluated: six model families/configurations
represented by default and class-weighted versions of Logistic
Regression, Decision Tree, Random Forest, SVM, and XGBoost (five model
families, ten configurations).

The models were evaluated using: - Accuracy - Precision - Recall -
F1-score - ROC-AUC - Confusion matrix

Five-fold stratified cross-validation was performed on the training set.
The final test metrics below were calculated on the held-out test set.

### Test-set model comparison

  -----------------------------------------------------------------------------
  Model            Accuracy    Precision       Recall           F1      ROC-AUC
  ------------ ------------ ------------ ------------ ------------ ------------
  Logistic           0.8055       0.6572       0.5588       0.6040       0.8421
  Regression                                                       
  Default                                                          

  Logistic           0.7381       0.5043       0.7834       0.6136       0.8416
  Regression                                                       
  Weighted                                                         

  Decision           0.7211       0.4755       0.4920       0.4836       0.6477
  Tree Default                                                     

  Decision           0.7431       0.5168       0.4947       0.5055       0.6640
  Tree                                                             
  Weighted                                                         

  Random             0.7821       0.6143       0.4813       0.5397       0.8195
  Forest                                                           
  Default                                                          

  Random             0.7708       0.5606       0.6310       0.5937       0.8220
  Forest                                                           
  Weighted                                                         

  SVM Default        0.7913       0.6418       0.4840       0.5518       0.7902

  SVM Weighted       0.7438       0.5115       0.7727       0.6155       0.8210

  XGBoost            0.8013       0.6599       0.5187       0.5808       0.8403
  Default                                                          

  XGBoost            0.7551       0.5261       0.7807       0.6286       0.8394
  Weighted                                                         
  -----------------------------------------------------------------------------

Class weighting generally increased churn recall while reducing accuracy
and precision. This is expected because the models are penalized more
heavily for misclassifying the minority churn class.

### Cross-validation results

The two highest mean cross-validation F1 scores before tuning were:

  Model                            CV F1 mean   CV F1 std   CV recall mean
  ------------------------------ ------------ ----------- ----------------
  XGBoost Weighted                     0.6301      0.0160           0.7726
  Logistic Regression Weighted         0.6283      0.0232           0.8013

The F1 difference between these two models was only 0.0018, which is
small compared with their fold-to-fold standard deviations. Both were
therefore selected for hyperparameter tuning.

## Hyperparameter tuning

`RandomizedSearchCV` with five-fold stratified cross-validation was used
to tune the two strongest candidates. The optimization metric was
F1-score.

### Tuning comparison

  Model                            Best CV F1
  ------------------------------ ------------
  Logistic Regression Weighted         0.6295
  XGBoost Weighted                 **0.6403**

The selected model was **Tuned XGBoost Weighted**.

Best XGBoost parameters:

  Parameter              Value
  -------------------- -------
  `n_estimators`           500
  `max_depth`                2
  `learning_rate`         0.03
  `subsample`              0.8
  `colsample_bytree`       0.7
  `min_child_weight`         3
  `scale_pos_weight`         2

The tuned XGBoost CV F1 increased from 0.6301 to 0.6403, an improvement
of approximately 0.0102. The original XGBoost Weighted CV F1 standard
deviation was 0.0160. Since the improvement is smaller than that
standard deviation, the gain is promising but should not be described as
conclusive evidence of a large, stable improvement.

## Final tuned model evaluation

The tuned XGBoost Weighted model was evaluated on the held-out test set.

  Metric            Result
  ----------- ------------
  Accuracy          77.00%
  Precision         54.96%
  Recall            74.06%
  F1-score      **63.10%**
  ROC-AUC       **0.8461**

Confusion matrix:

                 Predicted No   Predicted Yes
  ------------ -------------- ---------------
  Actual No               808             227
  Actual Yes               97             277

Interpretation: - **277 true positives:** churners correctly
identified. - **97 false negatives:** churners missed by the model. -
**227 false positives:** non-churners incorrectly flagged as churn
risks. - **808 true negatives:** non-churners correctly identified.

Compared with the untuned weighted XGBoost model, the tuned model
reduced false positives from 263 to 227, while false negatives increased
from 82 to 97. Its test F1 increased slightly from 0.6286 to 0.6310, and
ROC-AUC increased from 0.8394 to 0.8461.

This model is a reasonable choice when the business wants a balance
between identifying churners and limiting unnecessary retention calls.
If missing a churner is substantially more expensive than making an
unnecessary call, the original weighted XGBoost model or a lower
classification threshold may be preferable.

## Feature importance and interpretation

Feature importance was extracted from the tuned XGBoost model. The top
20 features were:

    Rank Feature                                  Importance
  ------ -------------------------------------- ------------
       1 `Contract_Month-to-month`                  0.278626
       2 `TechSupport_No`                           0.134081
       3 `OnlineSecurity_No`                        0.114671
       4 `InternetService_Fiber optic`              0.073944
       5 `OnlineBackup_No internet service`         0.053108
       6 `Contract_Two year`                        0.042625
       7 `PaymentMethod_Electronic check`           0.038652
       8 `tenure`                                   0.019849
       9 `OnlineSecurity_No internet service`       0.018374
      10 `PaperlessBilling_No`                      0.017675
      11 `InternetService_No`                       0.017549
      12 `StreamingTV_Yes`                          0.014928
      13 `PaperlessBilling_Yes`                     0.014230
      14 `OnlineBackup_No`                          0.013367
      15 `StreamingMovies_Yes`                      0.013085
      16 `MonthlyCharges`                           0.010498
      17 `Contract_One year`                        0.009700
      18 `TotalCharges`                             0.009255
      19 `MultipleLines_No`                         0.008086
      20 `Dependents_No`                            0.007490

The most important feature was the month-to-month contract, followed by
lack of technical support and lack of online security. Contract type and
support/security services were prominent in the model's predictions.

These are model-based importance scores. They indicate how useful
features were to the model's tree-splitting decisions; they do **not**
show whether a feature increases or decreases churn, and they do not
establish causation. Further analysis such as SHAP values or partial
dependence would be needed to examine the direction and shape of
individual feature effects.

## Business findings and recommendations

1.  **Prioritize month-to-month customers for further churn-risk
    assessment.** Contract type was the most important feature in the
    fitted model. Retention teams could evaluate suitable longer-term
    plans, while avoiding assumptions that every month-to-month customer
    will churn.
2.  **Review support and security engagement.** Lack of technical
    support and online security were highly ranked. Consider whether
    customers understand and can access these services, and whether
    relevant support or service options could improve their experience.
3.  **Use a balanced retention shortlist.** The tuned model identifies
    277 of 374 churners, but also flags 227 customers who do not churn.
    The business should compare the cost of unnecessary calls with the
    expected value of retaining a customer.
4.  **Choose the decision threshold based on call capacity and business
    costs.** The reported classification metrics use the model's default
    prediction threshold. If the team can call only a fixed number of
    customers each month, rank customers by predicted churn probability
    and select the highest-risk group.
5.  **Monitor model performance over time.** Customer behavior, pricing,
    and service conditions can change. Track recall, precision, F1,
    ROC-AUC, and the number of false positives and false negatives on
    newer customer data.

## Answers to the project questions

### 1. What accuracy is achieved by predicting No Churn for everyone?

The majority-class baseline accuracy is 73.46%, because 5,174 of 7,043
customers (73.46%) did not churn. However, the baseline has zero recall
for churn and fails to identify all 1,869 churners in the full dataset.
On the test set, it misses all 374 actual churners.

### 2. Why can a weighted model be better despite lower accuracy?

Class weighting increases the penalty for incorrectly classifying
churners. This can improve churn recall, even if more non-churners are
incorrectly flagged and overall accuracy falls. For a retention team,
detecting more customers at risk may be more valuable than maximizing
accuracy, depending on the cost of missed churn and the cost of a
retention call.

### 3. If a model's improvement is smaller than fold-to-fold variation, which model should be selected?

A small improvement relative to fold-to-fold variation is not strong
evidence that one model is consistently better. Prefer the model with
the more suitable business trade-off, lower complexity, and more stable
performance, and validate the choice on additional data if possible. In
this project, tuned XGBoost has the best tuned mean CV F1, but its gain
over the original weighted XGBoost CV F1 is smaller than the original
model's CV standard deviation.

### 4. What do false negatives and false positives mean for the retention team?

-   **False negative:** The model predicts that a customer will stay,
    but the customer churns. This is a missed retention opportunity and
    may mean lost recurring revenue.
-   **False positive:** The model predicts that a customer will churn,
    but the customer stays. The team may spend time or offer incentives
    unnecessarily.

The preferred balance depends on the relative costs of missed churn and
unnecessary retention activity.

## Project outputs

The scripts in `src/` generate the following outputs:

``` text
outputs/
├── best_model.joblib
├── model_results.csv
├── cv_results.csv
├── tuning_results.csv
├── feature_importance.csv
├── confusion_matrices/
└── plots/
    └── feature_importance.png
```

The saved `best_model.joblib` contains the fitted preprocessing and
tuned XGBoost pipeline.

## Running the project

Run commands from the project root directory (the directory containing
`src/` and `data/`).

Install dependencies:

``` powershell
pip install -r requirements.txt
```

Run the workflow:

``` powershell
python -m src.data_loading
python -m src.preprocessing
python -m src.baseline
python -m src.train_models
python -m src.tuning
python -m src.explainability
```

Ensure the dataset is located at:

``` text
data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## Conclusion

The project demonstrates that accuracy alone can hide poor churn
detection on an imbalanced dataset. Class weighting substantially
improves churn recall. After tuning, XGBoost Weighted achieved a test
F1-score of 0.6310, recall of 0.7406, and ROC-AUC of 0.8461. Contract
type, technical support, and online security were the leading model
features.

The tuned model offers a useful balance for customer-retention
targeting, but the final operating threshold should be selected using
the retention team's call capacity and the business costs of false
negatives and false positives.
