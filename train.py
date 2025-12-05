import os
import warnings
import sys

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from urllib.parse import urlparse
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
import matplotlib.pyplot as plt

import logging

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # Read the wine-quality csv file from the URL
    csv_url = (
        "http://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    )
    try:
        data = pd.read_csv(csv_url, sep=";")
    except Exception as e:
        logger.exception(
            "Unable to download training & test CSV, check your internet connection. Error: %s", e
        )

    # Split the data into training and test sets. (0.75, 0.25) split.
    train, test = train_test_split(data)

    # The predicted column is "quality" which is a scalar from [3, 9]
    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train[["quality"]]
    test_y = test[["quality"]]

    # Parse and clean parameters, handling potential shell/encoding issues
    def safe_float(value, default=0.5):
        """Safely convert string to float, stripping whitespace and invalid characters."""
        if value is None:
            return default
        # Strip whitespace and common problematic characters
        cleaned = str(value).strip().rstrip('~').strip()
        try:
            return float(cleaned)
        except (ValueError, TypeError):
            logger.warning(f"Could not convert '{value}' to float, using default {default}")
            return default
    
    alpha = safe_float(sys.argv[1] if len(sys.argv) > 1 else None, 0.5)
    l1_ratio = safe_float(sys.argv[2] if len(sys.argv) > 2 else None, 0.5)

    # Configure MLflow to use SQLite as backend store
    # This enables Model Registry functionality and better performance
    # Using absolute path to avoid issues with relative paths
    db_path = os.path.join(os.path.dirname(__file__), "mlflow.db")
    tracking_uri = f"sqlite:///{db_path}"
    
    # Check if database exists and has migration issues
    # If alembic_version table has an invalid revision, recreate the database
    if os.path.exists(db_path):
        try:
            import sqlite3
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='alembic_version';")
            if cursor.fetchone():
                # Database exists, check if we can initialize MLflow with it
                # If there's a migration issue, it will fail when we try to set_experiment
                pass
            conn.close()
        except Exception as e:
            logger.warning(f"Database check failed: {e}. Will attempt to recreate if needed.")
    
    mlflow.set_tracking_uri(tracking_uri)
    
    # Set the experiment name - this will trigger database initialization/migration
    # If migration fails, we'll catch it and recreate the database
    try:
        mlflow.set_experiment("WineQuality_ElasticNet")
    except Exception as e:
        error_msg = str(e)
        if "revision" in error_msg.lower() or "alembic" in error_msg.lower() or "migration" in error_msg.lower():
            logger.warning(f"Database migration error detected: {e}")
            logger.warning("Recreating database to fix migration issues...")
            if os.path.exists(db_path):
                os.remove(db_path)
            # Retry after recreating database
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment("WineQuality_ElasticNet")
        else:
            raise

    with mlflow.start_run():
        lr = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        lr.fit(train_x, train_y)

        predicted_qualities = lr.predict(test_x)

        (rmse, mae, r2) = eval_metrics(test_y, predicted_qualities)

        print("Elasticnet model (alpha=%f, l1_ratio=%f):" % (alpha, l1_ratio))
        print("  RMSE: %s" % rmse)
        print("  MAE: %s" % mae)
        print("  R2: %s" % r2)

        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("mae", mae)

        # Create and log a residuals plot
        residuals = test_y - predicted_qualities.reshape(-1, 1)
        plt.figure(figsize=(10, 6))
        plt.scatter(test_y, residuals)
        plt.axhline(0, color='red', linestyle='--')
        plt.xlabel('Actual Quality')
        plt.ylabel('Residuals')
        plt.title('Residuals Plot')
        plt.savefig("residuals_plot.png")
        mlflow.log_artifact("residuals_plot.png")

        # Infer signature and create input example
        signature = infer_signature(train_x, lr.predict(train_x))
        input_example = train_x.head(1)

        # Register the model with Model Registry
        # SQLite backend supports Model Registry functionality
        # There are other ways to use the Model Registry, which depends on the use case,
        # please refer to the doc for more information:
        # https://mlflow.org/docs/latest/model-registry.html#api-workflow
        mlflow.sklearn.log_model(
            lr, 
            "model", 
            registered_model_name="ElasticnetWineModel",
            signature=signature,
            input_example=input_example
        )
