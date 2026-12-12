"""Resilient champion model loading and cross-version fallback training."""
import json
import logging
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from src.feature_engineering import SELECTED_FEATURES, engineer_features

logger = logging.getLogger(__name__)

DEFAULT_CHAMPION_PARAMS = {
    "n_estimators": 600,
    "learning_rate": 0.06955325730232478,
    "max_depth": 6,
    "min_samples_split": 10,
    "min_samples_leaf": 10,
    "subsample": 0.832830598835963,
    "random_state": 42,
}


def _load_champion_params(selection_path: Path) -> dict:
    """Load champion hyperparameters from model_selection.json, falling back to defaults."""
    params = dict(DEFAULT_CHAMPION_PARAMS)
    if selection_path.exists():
        try:
            with open(selection_path, "r", encoding="utf-8") as f:
                selection = json.load(f)
            best_params = selection.get("champion", {}).get("best_params", {})
            if isinstance(best_params, dict) and best_params:
                loaded_params = {k: v for k, v in best_params.items() if k != "scaler_type"}
                loaded_params.setdefault("random_state", 42)
                params = loaded_params
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            logger.warning("Could not parse champion params from %s: %s", selection_path, exc)
    return params


def _load_training_data(project_root: Path):
    """Load processed training split, or derive features from raw dataset as fallback."""
    x_train_path = project_root / "data" / "processed" / "X_train.csv"
    y_train_path = project_root / "data" / "processed" / "y_train.csv"
    if x_train_path.exists() and y_train_path.exists():
        X_tr = pd.read_csv(x_train_path)[SELECTED_FEATURES]
        y_tr = pd.read_csv(y_train_path).iloc[:, 0].values
        return X_tr, y_tr

    raw_path = project_root / "data" / "raw" / "phone_addiction_dataset.csv"
    if raw_path.exists():
        df_raw = pd.read_csv(raw_path)
        df_raw.columns = [c.lower() for c in df_raw.columns]
        df_eng = engineer_features(df_raw)
        X_tr = df_eng[SELECTED_FEATURES]
        y_tr = df_raw["addiction_level"].values
        return X_tr, y_tr

    return None, None


def train_champion_model(project_root: Path, model_path: Optional[Path] = None):
    """Train the champion GradientBoostingRegressor using the active runtime's scikit-learn."""
    X_tr, y_tr = _load_training_data(project_root)
    if X_tr is None or y_tr is None:
        return None

    params = _load_champion_params(project_root / "reports" / "model_selection.json")
    model = GradientBoostingRegressor(**params)
    model.fit(X_tr, y_tr)

    if model_path is not None:
        try:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, model_path)
        except OSError as exc:
            logger.warning("Could not persist rebuilt model to %s: %s", model_path, exc)

    return model


def load_or_train_champion_model(project_root: Path, model_path: Optional[Path] = None):
    """Load the champion model artifact, rebuilding it on cross-version unpickle failures."""
    target_path = model_path or (project_root / "models" / "model.pkl")

    if target_path.exists():
        try:
            model = joblib.load(target_path)
            if hasattr(model, "predict"):
                return model
            logger.warning("Loaded artifact at %s has no predict method; rebuilding.", target_path)
        except Exception as exc:
            # Cross-version Python/NumPy/scikit-learn mismatches (e.g. Tree.__cinit__ TypeError)
            # raise unpickling errors at load time; rebuild cleanly in the active runtime.
            logger.warning(
                "Failed to unpickle model at %s (%s: %s). Rebuilding champion model in current runtime.",
                target_path,
                type(exc).__name__,
                exc,
            )

    return train_champion_model(project_root, target_path)
