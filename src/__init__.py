"""Mobile Addiction MLOps Source Package."""

from .data_ingestion import data_ingestion
from .data_validation import DataValidation
from .data_preprocessing import DataPreprocessor
from .feature_engineering import engineer_features, SELECTED_FEATURES
from .model_loader import load_or_train_champion_model, train_champion_model
from .model_training import ModelTrainer
from .model_evaluation import ModelEvaluator
from .monitor_drift import (
    FEATURE_COLUMNS,
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    generate_alert_markdown,
    generate_sample_inferences,
    load_inference_logs,
    log_inference,
    send_drift_alert,
)

__all__ = [
    "data_ingestion",
    "DataValidation",
    "DataPreprocessor",
    "engineer_features",
    "SELECTED_FEATURES",
    "load_or_train_champion_model",
    "train_champion_model",
    "ModelTrainer",
    "ModelEvaluator",
    "FEATURE_COLUMNS",
    "INFERENCE_LOG_PATH",
    "REFERENCE_DATA_PATH",
    "analyze_drift",
    "generate_alert_markdown",
    "generate_sample_inferences",
    "load_inference_logs",
    "log_inference",
    "send_drift_alert",
]
