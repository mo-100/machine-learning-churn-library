# Predict Customer Churn

- Project **Predict Customer Churn** of ML DevOps Engineer Nanodegree (Udacity)

---

## Project Description

- Problem the project solves: Predicts whether a bank customer is likely to churn (leave the bank).
- Machine learning pipeline: Loads and explores customer data, encodes categorical features, splits the data, trains and evaluates classification models, and saves model artifacts and visualizations.
- Models used: Logistic Regression (with feature scaling) and Random Forest (with hyperparameter tuning using RandomizedSearchCV).

---

## Installation

Run the following command

```bash
pip install -r requirements.txt
```

## Files and Data Description

### Main Files

- `churn_library.py`  
  Contains the reusable machine learning pipeline, including data importing, EDA, categorical encoding, feature engineering, model training, evaluation, and saving models and visualizations.
- `churn_script_logging_and_tests.py`  
  Contains automated tests for the main library functions, validating data importing, EDA, encoding, feature engineering, and model training. Logs test results and errors.

- `churn_notebook.ipynb`  
  Jupyter Notebook used for exploratory data analysis, experimentation, visualization, and developing the machine learning approach before implementing it in the reusable Python module.

---

### Data

- `data/bank_data.csv`  
  Contains bank customer records with demographic, account, credit, and transaction-related features. The target variable is `Churn`, derived from `Attrition_Flag`, indicating whether a customer has churned.

---

### Output Directories

After running the project, outputs will be saved to:

- EDA images → `images/eda/`
- Model results → `images/results/`
- Models → `models/`
- Logs → `logs/churn_library.log`

---

## Running the Files

### 1. Run the Pipeline

```bash
python churn_library.py
```

The script executes the complete machine learning pipeline:

1. Creates the required output directories.
2. Loads the bank customer dataset.
3. Encodes categorical variables using churn rates.
4. Generates exploratory data analysis (EDA) visualizations.
5. Selects relevant features and splits the data into training and testing sets.
6. Trains Logistic Regression and tunes a Random Forest using `RandomizedSearchCV`.
7. Saves both trained models.
8. Generates ROC curves, classification reports, and SHAP feature importance visualizations.
9. Exits with status code 0 upon successful completion.

---

### 2. Run Tests and Logging

```bash
python churn_script_logging_and_tests.py
```

The test script validates the main functions in `churn_library.py`:

- `test_import`: Verifies that the dataset loads successfully and contains records and columns.
- `test_eda`: Verifies that all expected EDA visualizations are generated.
- `test_encoder_helper`: Checks that categorical encoding works correctly.
- `test_perform_feature_engineering`: Checks that the train/test splits are created successfully.
- `test_train_models`: Verifies that models and ROC visualizations are saved.

Uses Python's built-in logging module to record test execution, successful operations, and errors in `logs/churn_library.log`. Errors are logged and re-raised so test failures are not silently ignored.

---

## Expected Outputs

expected outputs:

- Models:
  - `models/rfc_model.pkl`
  - `models/logistic_model.pkl`

- Images:

  - EDA plots in `images/eda/`
    - `churn_dist.png`
    - `customer_age_dist.png`
    - `marital_status_bar.png`
    - `total_trans_hist.png`
    - `heatmap.png`

  - Model evaluation plots in `images/results/`
    - `roc_curve.png`
    - `classification_report_Random Forest.png`
    - `classification_report_Logistic Regression.png`
    - `rfc_shap.png`

- Logs:
  - `logs/churn_library.log`

---

## Repository Platform

[GitHub repo](https://github.com/mo-100/machine-learning-churn-library)

---

## Notes

- Feature leakage: Categorical churn-rate encoding is currently calculated using the entire dataset before splitting. This introduces target leakage because test-set information influences training features. Ideally, encoding statistics should be learned from training data only.
