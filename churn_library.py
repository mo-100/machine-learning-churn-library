"""
- Purpose of this file: Reusable module for training models on the churn bank data
- Author: Mohammed
- Date created: 2026-12-03
"""

import os
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, classification_report
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

os.environ["QT_QPA_PLATFORM"] = "offscreen"

EDA_DIR = "./images/eda"
RESULTS_DIR = "./images/results"
MODELS_DIR = "./models"
DATA_PATH = "./data/bank_data.csv"


def create_output_directories():
    """
    Create output directories used by the project.

    input:
            None
    output:
            None
    """
    os.makedirs(EDA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def import_data(pth):
    """
    Return a dataframe for the csv found at pth.

    input:
            pth: a path to the csv
    output:
            df: pandas dataframe
    """
    df = pd.read_csv(pth)
    return df


def perform_eda(df):
    """
    Perform EDA on df and save figures.

    input:
            df: pandas dataframe
    output:
            None
    """
    create_output_directories()

    fig = plt.figure(figsize=(20, 10))
    ax = df["Churn"].hist()
    fig.add_axes(ax)
    fig.savefig(f"{EDA_DIR}/churn_dist.png")
    plt.close()

    fig = plt.figure(figsize=(20, 10))
    ax = df["Customer_Age"].hist()
    fig.add_axes(ax)
    fig.savefig(f"{EDA_DIR}/customer_age_dist.png")
    plt.close()

    fig = plt.figure(figsize=(20, 10))
    ax = df.Marital_Status.value_counts("normalize").plot(kind="bar")
    fig.add_axes(ax)
    fig.savefig(f"{EDA_DIR}/marital_status_bar.png")
    plt.close()

    fig = plt.figure(figsize=(20, 10))
    ax = sns.histplot(df["Total_Trans_Ct"], stat="density", kde=True)
    fig.add_axes(ax)
    fig.savefig(f"{EDA_DIR}/total_trans_hist.png")
    plt.close()

    fig = plt.figure(figsize=(20, 10))
    corr = df.select_dtypes(include="number").corr()
    ax = sns.heatmap(corr, annot=False, cmap="Dark2_r", linewidths=2)
    fig.add_axes(ax)
    fig.savefig(f"{EDA_DIR}/heatmap.png")
    plt.close()


def encoder_helper(df, category_lst, y_col, response):
    """
    Encode categorical features.

    input:
            df: pandas dataframe
            category_lst: list of categorical columns
            y_col: original target column, such as Attrition_Flag
            response: response column name
    output:
            df: updated dataframe
    """
    for c in category_lst:
        df[c] = df[c].astype("category")
    df[response] = df[y_col].apply(lambda val: 0 if val == "Existing Customer" else 1)

    for c in category_lst:
        df[f"{c}_{response}"] = df.groupby(c, observed=False)[response].transform("mean")

    return df


def perform_feature_engineering(df, response):
    """
    Split dataset into train and test sets.

    input:
              df: pandas dataframe
              response: response column name
    output:
              x_train, x_test, y_train, y_test
    """

    x = df.drop(response, axis=1)
    y = df[response]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
    return x_train, x_test, y_train, y_test


def classification_report_image(
    y_train,
    y_test,
    y_train_preds,
    y_test_preds,
    model_name,
):
    """
    Save classification reports as images.

    input:
            y_train: training set responses
            y_test: testing set responses
            y_train_preds: training set predictions
            y_test_preds: testing set predictions
            model_name: the name of the model such as "Random Forest"
    output:
            None
    """
    create_output_directories()
    fig, ax = plt.subplots(figsize=(5, 5))

    ax.text(0.01, 0.6, f"{model_name} Test", fontsize=10, fontproperties="monospace")
    ax.text(
        0.01,
        0.05,
        str(classification_report(y_test, y_test_preds)),
        fontsize=10,
        fontproperties="monospace",
    )
    ax.text(0.01, 1.25, f"{model_name} Train", fontsize=10, fontproperties="monospace")
    ax.text(
        0.01,
        0.7,
        str(classification_report(y_train, y_train_preds)),
        fontsize=10,
        fontproperties="monospace",
    )

    ax.axis("off")

    fig.savefig(f"{RESULTS_DIR}/classification_report_{model_name}.png")
    plt.close(fig)


def feature_importance_plot(model, x_test, output_pth):
    """
    Save feature importance plot.

    input:
            model: the model to draw plots on
            x_test: test data
            output_pth: output path for the plot
    output:
            None
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_test)

    shap_list = [shap_values[:, :, 0], shap_values[:, :, 1]]
    fig, ax = plt.subplots(figsize=(10, 6))

    # plot
    shap.summary_plot(shap_list, x_test, plot_type="bar", show=False)

    ax = plt.gca()
    ax.set_xlabel("Mean |SHAP value| (feature importance)")
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles, ["Non-Churn (0)", "Churn (1)"], loc="lower right")
    plt.tight_layout()
    fig.savefig(output_pth)
    plt.close(fig)


def train_models(x_train, x_test, y_train, y_test):
    """
    Train models and save ROC curves and models.

    input:
            x_train: training set inputs
            x_test: testing set inputs
            y_train: training set responses
            y_test: testing set responses
    output:
            None
    """
    create_output_directories()

    rfc = RandomForestClassifier(random_state=42)
    # Use a different solver if the default 'lbfgs' fails to converge
    # Reference: https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
    # lrc = LogisticRegression(solver='lbfgs', max_iter=3000)
    lrc = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=3000))])

    param_dist = {
        "n_estimators": [200, 300],
        "max_features": ["sqrt"],
        "max_depth": [5, 8, 10],
        "min_samples_split": [5, 10],
        "min_samples_leaf": [2, 4],
        "criterion": ["gini"],
    }

    cv_rfc = RandomizedSearchCV(
        estimator=rfc,
        param_distributions=param_dist,
        n_iter=12,
        cv=3,
        random_state=42,
        n_jobs=-1,
        error_score="raise",
    )

    cv_rfc.fit(x_train, y_train)
    lrc.fit(x_train, y_train)

    # save to models
    joblib.dump(cv_rfc.best_estimator_, f"{MODELS_DIR}/rfc_model.pkl")
    joblib.dump(lrc, f"{MODELS_DIR}/logistic_model.pkl")

    fig, ax = plt.subplots(figsize=(15, 8))

    RocCurveDisplay.from_estimator(lrc, x_test, y_test, ax=ax)
    RocCurveDisplay.from_estimator(cv_rfc.best_estimator_, x_test, y_test, ax=ax)

    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/roc_curve.png")
    plt.close(fig)


def main():
    """
    Main entrypoint of the script
    input:
        None
    output:
        None
    """

    create_output_directories()

    df = import_data(DATA_PATH)

    category_columns = [
        "Gender",
        "Education_Level",
        "Marital_Status",
        "Income_Category",
        "Card_Category",
    ]

    df = encoder_helper(df, category_columns, "Attrition_Flag", "Churn")
    perform_eda(df)

    keep_cols = [
        "Customer_Age",
        "Dependent_count",
        "Months_on_book",
        "Total_Relationship_Count",
        "Months_Inactive_12_mon",
        "Contacts_Count_12_mon",
        "Credit_Limit",
        "Total_Revolving_Bal",
        "Avg_Open_To_Buy",
        "Total_Amt_Chng_Q4_Q1",
        "Total_Trans_Amt",
        "Total_Trans_Ct",
        "Total_Ct_Chng_Q4_Q1",
        "Avg_Utilization_Ratio",
        "Gender_Churn",
        "Education_Level_Churn",
        "Marital_Status_Churn",
        "Income_Category_Churn",
        "Card_Category_Churn",
        "Churn",
    ]
    x_train, x_test, y_train, y_test = perform_feature_engineering(df[keep_cols], "Churn")
    train_models(x_train, x_test, y_train, y_test)

    # Load models
    rfc_model = joblib.load("./models/rfc_model.pkl")
    lr_model = joblib.load("./models/logistic_model.pkl")

    feature_importance_plot(rfc_model, x_test, f"{RESULTS_DIR}/rfc_shap.png")
    y_train_preds_rf = rfc_model.predict(x_train)
    y_test_preds_rf = rfc_model.predict(x_test)
    classification_report_image(
        y_train,
        y_test,
        y_train_preds_rf,
        y_test_preds_rf,
        "Random Forest",
    )
    y_train_preds_lr = lr_model.predict(x_train)
    y_test_preds_lr = lr_model.predict(x_test)
    classification_report_image(
        y_train,
        y_test,
        y_train_preds_lr,
        y_test_preds_lr,
        "Logistic Regression",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
