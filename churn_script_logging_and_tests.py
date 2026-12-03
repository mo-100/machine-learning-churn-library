"""
- Purpose of this file: Testing for the churn module
- Author: Mohammed
- Date created: 2026-12-03
"""

import logging
import os
import sys

import churn_library as cls

LOGS_DIR = "./logs"
LOG_FILE = os.path.join(LOGS_DIR, "churn_library.log")
DATA_PATH = "./data/bank_data.csv"
EDA_DIR = "./images/eda"
RESULTS_DIR = "./images/results"
MODELS_DIR = "./models"


def test_import(import_data):
    """Test data import."""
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
        logger.error("import failed, df shape is zero in one of the axis, df.shape=%s", df.shape)
        raise err


def test_eda(perform_eda):
    """Test EDA."""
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
        logger.error("EDA failed, Exception: %s", err)
        raise err


def test_encoder_helper(encoder_helper):
    """Test encoding."""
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

        logger.info("SUCCESS - Encoder works")

    except Exception as err:
        logger.error("Encoder failed, Exception: %s", err)
        raise err


def test_perform_feature_engineering(perform_feature_engineering):
    """Test feature engineering."""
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
        logger.error("Feature engineering failed, Exception: %s", err)
        raise err


def test_train_models(train_models):
    """Test model training."""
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
        logger.error("training failed, Exception: %s", err)
        raise err


def main():
    """
    Main entrypoint of the script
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

    print("Tests completed. Check logs for details.")


if __name__ == "__main__":
    os.makedirs(LOGS_DIR, exist_ok=True)
    logging.basicConfig(
        filename=LOG_FILE,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        filemode="a",
    )
    logger = logging.getLogger(__name__)
    sys.exit(main())
