"""Anti-leakage splitting, model training, evaluation, and serialization."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    BEST_MODEL_PATH,
    FEATURE_COLS,
    GROUP_COL,
    METRICS_JSON_PATH,
    RANDOM_SEED,
    TARGET_COL,
    TEST_SIZE,
)


class ClippedRegressor(BaseEstimator, RegressorMixin):
    """Wrap any scikit-learn regressor to guarantee predictions in [0, 1]."""

    def __init__(self, estimator: BaseEstimator):
        self.estimator = estimator

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray) -> "ClippedRegressor":
        self.estimator.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        preds = self.estimator.predict(X)
        return np.clip(preds, 0.0, 1.0)


class HalfLifeRegressor(BaseEstimator, RegressorMixin):
    """Duolingo-style Half-Life Regression (inspired by Settles & Meeder, 2016).

    Models memory recall probability as an exponential decay curve:
        p_hat = 2 ^ (-(delta_days + delta_0) / h)
    where memory half-life `h` (in days) is predicted from practice history:
        h = 2 ^ (w . x_history + b)
    and `delta_0 = exp(gamma)` is a learned positive baseline offset capturing
    non-zero slip/difficulty even immediately after practice (`delta_days ~ 0`).

    Parameters are fit by minimizing L2-regularized squared error between
    predicted recall probability and observed `p_recall` via L-BFGS-B.
    """

    HISTORY_FEATURES = [
        "log_history_seen",
        "log_history_correct",
        "log_history_wrong",
        "history_accuracy",
    ]

    def __init__(self, alpha: float = 1e-3, max_iter: int = 250):
        self.alpha = alpha
        self.max_iter = max_iter

    def _extract_arrays(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        delta = np.maximum(X["delta_days"].to_numpy(dtype=np.float64), 0.0)
        hist = X[self.HISTORY_FEATURES].to_numpy(dtype=np.float64)
        return delta, hist

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "HalfLifeRegressor":
        delta, hist = self._extract_arrays(X)
        y_arr = np.asarray(y, dtype=np.float64)

        self.scaler_ = StandardScaler()
        hist_scaled = self.scaler_.fit_transform(hist)
        n_samples, n_features = hist_scaled.shape
        ln2 = np.log(2.0)

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[:-2]
            b = params[-2]
            gamma = float(np.clip(params[-1], -10.0, 10.0))
            delta_0 = np.exp(gamma)

            theta = np.clip(hist_scaled @ w + b, -15.0, 20.0)
            half_life = np.exp2(theta)
            eff_delta = delta + delta_0
            exponent = -eff_delta / half_life
            p_hat = np.exp2(np.clip(exponent, -50.0, 0.0))

            diff = p_hat - y_arr
            mse = float(np.mean(diff ** 2))
            reg = 0.5 * self.alpha * float(np.dot(w, w))
            loss = mse + reg

            dloss_dp = (2.0 / n_samples) * diff
            dp_dtheta = p_hat * (ln2 ** 2) * (eff_delta / half_life)
            dloss_dtheta = dloss_dp * dp_dtheta

            dp_dgamma = -p_hat * ln2 * (delta_0 / half_life)
            grad_w = hist_scaled.T @ dloss_dtheta + self.alpha * w
            grad_b = float(np.sum(dloss_dtheta))
            grad_gamma = float(np.sum(dloss_dp * dp_dgamma))

            grad = np.concatenate([grad_w, [grad_b, grad_gamma]])
            return loss, grad

        # Initialize half-life ~ 2^7 = 128 days and delta_0 ~ exp(2.5) ~ 12 days
        init_params = np.zeros(n_features + 2, dtype=np.float64)
        init_params[-2] = 7.0
        init_params[-1] = 2.5

        result = minimize(
            loss_and_grad,
            init_params,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter},
        )
        self.coef_ = result.x[:-2]
        self.intercept_ = float(result.x[-2])
        self.delta_0_ = float(np.exp(np.clip(result.x[-1], -10.0, 10.0)))
        self.n_iter_ = int(result.nit)
        return self

    def predict_half_life(self, X: pd.DataFrame) -> np.ndarray:
        """Predict estimated memory half-life in days."""
        _, hist = self._extract_arrays(X)
        hist_scaled = self.scaler_.transform(hist)
        theta = np.clip(hist_scaled @ self.coef_ + self.intercept_, -15.0, 20.0)
        return np.exp2(theta)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        delta, _ = self._extract_arrays(X)
        half_life = self.predict_half_life(X)
        exponent = np.clip(-(delta + self.delta_0_) / half_life, -50.0, 0.0)
        p_hat = np.exp2(exponent)
        return np.clip(p_hat, 0.0, 1.0)


def split_by_user(
    df: pd.DataFrame,
    group_col: str = GROUP_COL,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Perform strict anti-leakage 80/20 GroupShuffleSplit grouped by user_id."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, groups=df[group_col]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Strict anti-leakage verification
    overlap = set(train_df[group_col]).intersection(set(test_df[group_col]))
    if overlap:
        raise RuntimeError(f"User leakage detected! {len(overlap)} users appear in both train and test.")

    return train_df, test_df


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_true_binary: np.ndarray,
) -> Dict[str, float]:
    """Compute regression (MAE, RMSE, R2) and binary recall classification metrics."""
    y_pred_clipped = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, 1.0)
    y_pred_binary = (y_pred_clipped >= 0.5).astype(int)

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred_clipped)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred_clipped)),
        "R2": float(r2_score(y_true, y_pred_clipped)),
        "Binary_ROC_AUC": float(roc_auc_score(y_true_binary, y_pred_clipped)),
        "Binary_Accuracy": float(accuracy_score(y_true_binary, y_pred_binary)),
        "Binary_Brier": float(brier_score_loss(y_true_binary, y_pred_clipped)),
    }


def train_and_evaluate_models(
    df_features: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    target_col: str = TARGET_COL,
    save_model_path: Path = BEST_MODEL_PATH,
    save_metrics_path: Path = METRICS_JSON_PATH,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Split by user_id, train 3 models + binary Logistic Regression intuition, compare, and save best."""
    train_df, test_df = split_by_user(df_features)

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].to_numpy(dtype=np.float64)
    X_test = test_df[feature_cols]
    y_test = test_df[target_col].to_numpy(dtype=np.float64)

    y_train_bin = (y_train == 1.0).astype(int)
    y_test_bin = (y_test == 1.0).astype(int)

    if verbose:
        print("=" * 72)
        print("ANTI-LEAKAGE TRAIN / TEST SPLIT (GroupShuffleSplit by user_id)")
        print("=" * 72)
        print(f"Train rows: {len(train_df):,} ({len(train_df)/len(df_features)*100:.1f}%) | Unique train users: {train_df[GROUP_COL].nunique():,}")
        print(f"Test  rows: {len(test_df):,} ({len(test_df)/len(df_features)*100:.1f}%) | Unique test  users: {test_df[GROUP_COL].nunique():,}")
        print("Overlapping users between train and test: 0 (verified!)")
        print(f"Binary target balance (p_recall == 1.0): Train={y_train_bin.mean()*100:.2f}% | Test={y_test_bin.mean()*100:.2f}%")
        print()

    # Reference benchmark: Simple Mean Predictor (for extra context)
    mean_pred = np.full_like(y_test, fill_value=float(np.mean(y_train)))
    mean_metrics = evaluate_predictions(y_test, mean_pred, y_test_bin)

    # 3 primary models to train and compare
    models: Dict[str, BaseEstimator] = {
        "Linear Regression (Baseline)": ClippedRegressor(
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("reg", LinearRegression()),
                ]
            )
        ),
        "Half-Life Regression (HLR)": HalfLifeRegressor(alpha=1e-3, max_iter=200),
        "HistGradientBoostingRegressor": ClippedRegressor(
            HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=0.05,
                max_iter=300,
                max_leaf_nodes=31,
                min_samples_leaf=100,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            )
        ),
    }

    results_rows = []
    fitted_models: Dict[str, BaseEstimator] = {}
    predictions: Dict[str, np.ndarray] = {}

    for name, model in models.items():
        if verbose:
            print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred, y_test_bin)
        results_rows.append({"Model": name, **metrics})
        fitted_models[name] = model
        predictions[name] = y_pred

    # Auxiliary Binary Classifier: Logistic Regression on (p_recall == 1.0 vs < 1.0)
    if verbose:
        print("Training Logistic Regression (Binary Recall Classifier for intuition)...")
    logreg_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, random_state=RANDOM_SEED)),
        ]
    )
    logreg_clf.fit(X_train, y_train_bin)
    logreg_proba = logreg_clf.predict_proba(X_test)[:, 1]
    logreg_metrics = evaluate_predictions(y_test, logreg_proba, y_test_bin)

    results_df = pd.DataFrame(results_rows).sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    best_model_name = str(results_df.iloc[0]["Model"])
    best_model = fitted_models[best_model_name]

    if verbose:
        print()
        print("=" * 72)
        print("MODEL COMPARISON SUMMARY (Evaluated on Held-Out Users)")
        print("=" * 72)
        display_cols = ["Model", "MAE", "RMSE", "R2", "Binary_ROC_AUC", "Binary_Accuracy"]
        print(results_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        print()
        print(f"Reference — Simple Mean Predictor:  MAE={mean_metrics['MAE']:.5f} | RMSE={mean_metrics['RMSE']:.5f}")
        print(
            f"Reference — Logistic Regression (Binary p==1.0): "
            f"ROC-AUC={logreg_metrics['Binary_ROC_AUC']:.5f} | Accuracy={logreg_metrics['Binary_Accuracy']:.5f} | "
            f"MAE(vs p_recall)={logreg_metrics['MAE']:.5f} | RMSE(vs p_recall)={logreg_metrics['RMSE']:.5f}"
        )
        print(f"\nBest Model Selected: {best_model_name}")
        print("=" * 72)

    # Save best model bundle for Phase 2 inference
    save_model_path = Path(save_model_path)
    save_model_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": best_model,
        "model_name": best_model_name,
        "feature_cols": list(feature_cols),
        "metrics": results_df.iloc[0].to_dict(),
        "random_seed": RANDOM_SEED,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_users": int(train_df[GROUP_COL].nunique()),
        "test_users": int(test_df[GROUP_COL].nunique()),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(artifact, save_model_path)

    # Persist all metrics to JSON for reproducibility & documentation
    save_metrics_path = Path(save_metrics_path)
    save_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "best_model": best_model_name,
        "split": {
            "method": "GroupShuffleSplit",
            "group_col": GROUP_COL,
            "test_size": TEST_SIZE,
            "random_seed": RANDOM_SEED,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_users": int(train_df[GROUP_COL].nunique()),
            "test_users": int(test_df[GROUP_COL].nunique()),
            "overlapping_users": 0,
            "train_perfect_recall_pct": round(float(y_train_bin.mean() * 100), 2),
            "test_perfect_recall_pct": round(float(y_test_bin.mean() * 100), 2),
        },
        "models": results_df.to_dict(orient="records"),
        "reference_mean_predictor": mean_metrics,
        "reference_binary_logistic_regression": logreg_metrics,
    }
    save_metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    if verbose:
        print(f"Saved best model bundle to: {save_model_path}")
        print(f"Saved evaluation metrics to: {save_metrics_path}")

    return {
        "results_df": results_df,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "fitted_models": fitted_models,
        "binary_logreg": logreg_clf,
        "binary_logreg_metrics": logreg_metrics,
        "mean_predictor_metrics": mean_metrics,
        "split_info": metrics_payload["split"],
        "predictions": predictions,
        "y_test": y_test,
        "y_test_bin": y_test_bin,
    }
