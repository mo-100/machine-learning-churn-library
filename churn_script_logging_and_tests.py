"""
- Purpose of this file: Testing for the churn module
- Author: Mohammed
- Date created: 2026-12-03
"""

import logging
import os
import sys

import joblib
import pandas as pd

import churn_library as cls

LOGS_DIR = "./logs"
LOG_FILE = os.path.join(LOGS_DIR, "churn_library.log")
DATA_PATH = "./data/bank_data.csv"
EDA_DIR = "./images/eda"
RESULTS_DIR = "./images/results"
MODELS_DIR = "./models"

os.makedirs(LOGS_DIR, exist_ok=True)
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    filemode="a",
)
logger = logging.getLogger(__name__)


def test_import(import_data):
    """
    Load the bank CSV and check that the dataframe is not empty.

    input:
            import_data: function that reads the CSV path
    output:
            None
    """
    try:
        logger.info("testing import_data")
        df = import_data(DATA_PATH)

        logger.info("SUCCESS - File found, df.shape=%s", df.shape)

    except FileNotFoundError as err:
        logger.error("File not found in test_import, Exception: %s", err)

        raise err

    try:
        assert df.shape[0] > 0
        assert df.shape[1] > 0

    except AssertionError as err:
        logger.error("import_data failed, df shape is zero in one of the axis, df.shape=%s", df.shape)
        raise err


def test_eda(perform_eda):
    """
    Test EDA and check EDA image paths is not empty.

    input:
            perform_eda: function that preforms eda on df
    output:
            None
    """
    try:
        logger.info("testing perform_eda")
        df = cls.import_data(DATA_PATH)

        category_columns = [
            "Gender",
            "Education_Level",
            "Marital_Status",
            "Income_Category",
            "Card_Category",
        ]

        df = cls.encoder_helper(df, category_columns, "Attrition_Flag", "Churn")
        perform_eda(df)

        assert os.path.isfile(f"{EDA_DIR}/churn_dist.png")
        assert os.path.isfile(f"{EDA_DIR}/customer_age_dist.png")
        assert os.path.isfile(f"{EDA_DIR}/marital_status_bar.png")
        assert os.path.isfile(f"{EDA_DIR}/total_trans_hist.png")
        assert os.path.isfile(f"{EDA_DIR}/heatmap.png")

        logger.info("SUCCESS - EDA written successfully")

    except Exception as err:
        logger.error("perform_eda failed, Exception: %s", err)
        raise err


def test_encoder_helper(encoder_helper):
    """
    Test encoding and assert added columns exist.

    input:
            encoder_helper: function that preforms encoding on df
    output:
            None
    """
    try:
        logger.info("testing encoder_helper")
        df = cls.import_data(DATA_PATH)

        category_columns = [
            "Gender",
            "Education_Level",
            "Marital_Status",
            "Income_Category",
            "Card_Category",
        ]

        encoded = encoder_helper(df, category_columns, "Attrition_Flag", "Churn")

        assert "Gender_Churn" in encoded.columns
        for column in [f"{c}_Churn" for c in category_columns]:
            print(column, encoded[column].dtype)
            assert pd.api.types.is_numeric_dtype(encoded[column]), f"{column} not numeric"
            assert encoded[column].between(0, 1).all(), f"{column} outside [0, 1]"

        logger.info("SUCCESS - Encoder works")

    except Exception as err:
        logger.error("encoder_helper failed, Exception: %s", err)
        raise err


def test_perform_feature_engineering(perform_feature_engineering):
    """
    Test feature engineering and asserts outputs are non-empty.

    input:
            perform_feature_engineering: function that preforms feature engineering on df
    output:
            None
    """
    try:
        logger.info("testing perform_feature_engineering")
        df = cls.import_data(DATA_PATH)
        category_columns = [
            "Gender",
            "Education_Level",
            "Marital_Status",
            "Income_Category",
            "Card_Category",
        ]
        df = cls.encoder_helper(df, category_columns, "Attrition_Flag", "Churn")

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

        for matrix in [x_train, x_test, y_train, y_test]:
            assert matrix.shape[0] > 0
            if len(matrix.shape) > 1:
                assert matrix.shape[1] > 0

        logger.info("SUCCESS - Feature engineering works")

    except Exception as err:
        logger.error("perform_feature_engineering failed, Exception: %s", err)
        raise err


def test_train_models(train_models):
    """
    Test model training and assert model output path exists.

    input:
            train_models: function that trains the model
    output:
            None
    """
    try:
        logger.info("testing train_models")
        df = cls.import_data(DATA_PATH)
        df = cls.import_data(DATA_PATH)
        category_columns = [
            "Gender",
            "Education_Level",
            "Marital_Status",
            "Income_Category",
            "Card_Category",
        ]
        df = cls.encoder_helper(df, category_columns, "Attrition_Flag", "Churn")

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
        x_train, x_test, y_train, y_test = cls.perform_feature_engineering(df[keep_cols], "Churn")

        train_models(x_train, x_test, y_train, y_test)

        assert os.path.isfile(f"{MODELS_DIR}/rfc_model.pkl")
        assert os.path.isfile(f"{MODELS_DIR}/logistic_model.pkl")
        assert os.path.isfile(f"{RESULTS_DIR}/roc_curve.png")

        logger.info("SUCCESS - model training works")

    except Exception as err:
        logger.error("train_models failed, Exception: %s", err)
        raise err


def test_classification_report_image(classification_report_image):
    """
    Test classification report image output paths exist.

    input:
            classification_report_image: function that writes the classification report image
    output:
            None
    """
    try:
        logger.info("testing classification_report_image")

        df = cls.import_data(DATA_PATH)
        category_columns = [
            "Gender",
            "Education_Level",
            "Marital_Status",
            "Income_Category",
            "Card_Category",
        ]
        df = cls.encoder_helper(df, category_columns, "Attrition_Flag", "Churn")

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
        x_train, x_test, y_train, y_test = cls.perform_feature_engineering(df[keep_cols], "Churn")

        # Depends on test_train_models having written these (main() already orders it that way)
        rfc_model = joblib.load(f"{MODELS_DIR}/rfc_model.pkl")
        lr_model = joblib.load(f"{MODELS_DIR}/logistic_model.pkl")

        for model, model_name in [
            (rfc_model, "Random Forest"),
            (lr_model, "Logistic Regression"),
        ]:
            classification_report_image(
                y_train,
                y_test,
                model.predict(x_train),
                model.predict(x_test),
                model_name,
            )

            image_path = f"{RESULTS_DIR}/classification_report_{model_name}.png"
            assert os.path.isfile(image_path), f"missing {image_path}"
            assert os.path.getsize(image_path) > 0, f"empty {image_path}"

        logger.info("SUCCESS - classification report images written")

    except Exception as err:
        logger.error("classification_report_image failed, Exception: %s", err)
        raise err


def test_feature_importance_plot(feature_importance_plot):
    """
    Test feature importance plot and assert output paths exist.

    input:
            feature_importance_plot: function that writes the feature importance plot
    output:
            None
    """
    try:
        logger.info("testing feature_importance_plot")

        df = cls.import_data(DATA_PATH)
        category_columns = [
            "Gender",
            "Education_Level",
            "Marital_Status",
            "Income_Category",
            "Card_Category",
        ]
        df = cls.encoder_helper(df, category_columns, "Attrition_Flag", "Churn")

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
        _, x_test, _, _ = cls.perform_feature_engineering(df[keep_cols], "Churn")

        rfc_model = joblib.load(f"{MODELS_DIR}/rfc_model.pkl")
        output_pth = f"{RESULTS_DIR}/rfc_shap.png"

        # shap on the full test split is slow; a slice still exercises the code path
        feature_importance_plot(rfc_model, x_test.head(100), output_pth)

        assert os.path.isfile(output_pth), f"missing {output_pth}"
        assert os.path.getsize(output_pth) > 0, f"empty {output_pth}"

        logger.info("SUCCESS - feature importance plot written")

    except Exception as err:
        logger.error("feature_importance_plot failed, Exception: %s", err)
        raise err


def main():
    """
    Main entrypoint of the script.

    input:
        None
    output:
        None
    """

    test_import(cls.import_data)
    test_eda(cls.perform_eda)
    test_encoder_helper(cls.encoder_helper)
    test_perform_feature_engineering(cls.perform_feature_engineering)
    test_train_models(cls.train_models)
    test_classification_report_image(cls.classification_report_image)
    test_feature_importance_plot(cls.feature_importance_plot)

    print("Tests completed. Check logs for details.")


if __name__ == "__main__":
    sys.exit(main())
