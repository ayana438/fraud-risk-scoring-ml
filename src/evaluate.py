import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import COST_FN, COST_FP


def compute_business_cost(y_true: np.ndarray, y_pred: np.ndarray, cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fn * cost_fn + fp * cost_fp)


def find_best_threshold(y_true: np.ndarray, y_proba: np.ndarray, cost_fn: float = COST_FN, cost_fp: float = COST_FP) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 91)
    best_th = 0.5
    best_cost = float("inf")

    for th in thresholds:
        preds = (y_proba >= th).astype(int)
        cost = compute_business_cost(y_true, preds, cost_fn=cost_fn, cost_fp=cost_fp)
        if cost < best_cost:
            best_cost = cost
            best_th = float(th)

    return best_th, best_cost


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    cost_fn: float = COST_FN,
    cost_fp: float = COST_FP,
) -> dict:
    """Оценивает модель на тесте. Порог подбирается заранее, на обучающей части."""
    y_arr = np.asarray(y_true).astype(int)
    roc_auc = float(roc_auc_score(y_arr, y_proba))
    gini = float(2.0 * roc_auc - 1.0)
    pr_auc = float(average_precision_score(y_arr, y_proba))

    default_pred = (y_proba >= 0.5).astype(int)
    baseline_cost = compute_business_cost(y_arr, default_pred, cost_fn, cost_fp)

    opt_pred = (y_proba >= threshold).astype(int)
    optimal_cost = compute_business_cost(y_arr, opt_pred, cost_fn, cost_fp)

    tn, fp, fn, tp = confusion_matrix(y_arr, opt_pred, labels=[0, 1]).ravel()

    return {
        "roc_auc": round(roc_auc, 4),
        "gini": round(gini, 4),
        "pr_auc": round(pr_auc, 4),
        "threshold_05": {
            "precision": round(float(precision_score(y_arr, default_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_arr, default_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_arr, default_pred, zero_division=0)), 4),
            "cost": round(baseline_cost, 2),
        },
        "optimal_threshold": {
            "threshold": round(threshold, 3),
            "precision": round(float(precision_score(y_arr, opt_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_arr, opt_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_arr, opt_pred, zero_division=0)), 4),
            "cost": round(optimal_cost, 2),
            "savings_vs_05": round(baseline_cost - optimal_cost, 2),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
    }


def extract_top_features(fitted_pipeline, top_n: int = 10) -> list[dict]:
    """Возвращает топ-N признаков для интерпретации (работает для LogisticRegression)."""
    model = fitted_pipeline.named_steps.get("model")
    prep = fitted_pipeline.named_steps.get("prep")
    if model is None or prep is None or not hasattr(model, "coef_"):
        return []

    feature_names = prep.get_feature_names_out()
    weights = model.coef_[0]
    order = np.argsort(np.abs(weights))[::-1][:top_n]
    return [
        {"feature": str(feature_names[i]), "coef": round(float(weights[i]), 4)}
        for i in order
    ]


def save_metrics(metrics: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)