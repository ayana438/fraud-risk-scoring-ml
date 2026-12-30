import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    CHURN_COST_FN,
    CHURN_COST_FP,
    CHURN_CSV_PATH,
    CHURN_METRICS_PATH,
    CHURN_MODEL_PATH,
    COST_FN,
    COST_FP,
    DEFAULT_CSV_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.dataset import load_churn_dataset, load_csv_dataset, load_postgres_telecom_dataset
from src.evaluate import evaluate_predictions, extract_top_features, find_best_threshold, save_metrics
from src.features import build_preprocessor


def split_data(X: pd.DataFrame, y: pd.Series, time_col: str | None = None):
    if time_col and time_col in X.columns:
        order = pd.to_datetime(X[time_col], errors="coerce").argsort()
        X_sorted = X.iloc[order].drop(columns=[time_col])
        y_sorted = y.iloc[order]
        split_idx = int(len(X_sorted) * (1.0 - TEST_SIZE))
        return (
            X_sorted.iloc[:split_idx],
            X_sorted.iloc[split_idx:],
            y_sorted.iloc[:split_idx],
            y_sorted.iloc[split_idx:],
        )

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение скоринговой модели риска.")
    parser.add_argument("--source", choices=("postgres", "csv", "churn"), default="postgres")
    parser.add_argument("--csv-path", type=Path, default=None)
    parser.add_argument("--target-col", type=str, default=None)
    parser.add_argument("--time-col", type=str, default=None)
    args = parser.parse_args()

    model_path, metrics_path = DEFAULT_MODEL_PATH, DEFAULT_METRICS_PATH
    cost_fn, cost_fp = COST_FN, COST_FP
    if args.source == "postgres":
        X, y, target = load_postgres_telecom_dataset()
    elif args.source == "churn":
        X, y, target = load_churn_dataset(args.csv_path or CHURN_CSV_PATH)
        model_path, metrics_path = CHURN_MODEL_PATH, CHURN_METRICS_PATH
        cost_fn, cost_fp = CHURN_COST_FN, CHURN_COST_FP
    else:
        X, y, target = load_csv_dataset(args.csv_path or DEFAULT_CSV_PATH, args.target_col)

    X_train, X_test, y_train, y_test = split_data(X, y, time_col=args.time_col)
    preprocessor = build_preprocessor(X_train)

    candidates = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    report: dict[str, dict] = {"target": target, "rows_total": int(len(y)), "positive_rate": round(float(y.mean()), 4), "models": {}}

    best_name = None
    best_score = -1.0
    best_pipe = None

    for name, clf in candidates.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("model", clf)])
        # Прогнозы вне обучения: по ним выбираем и модель, и порог, не заглядывая в тест
        oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        cv_pr_auc = np.mean(
            [average_precision_score(y_train.iloc[idx], oof[idx]) for _, idx in cv.split(X_train, y_train)]
        )
        threshold, _ = find_best_threshold(y_train.to_numpy(), oof, cost_fn, cost_fp)

        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, proba, threshold, cost_fn, cost_fp)
        metrics["cv_pr_auc_mean"] = round(float(cv_pr_auc), 4)
        if name == "logistic_regression":
            metrics["top_features"] = extract_top_features(pipe, top_n=10)

        report["models"][name] = metrics
        print(f"[{name}] PR-AUC={metrics['pr_auc']} | ROC-AUC={metrics['roc_auc']} | Gini={metrics['gini']} | OptCost={metrics['optimal_threshold']['cost']}")

        if cv_pr_auc > best_score:
            best_score = cv_pr_auc
            best_name = name
            best_pipe = pipe

    report["best_model"] = best_name
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, model_path)
    save_metrics(report, metrics_path)
    print(f"Saved best model ({best_name}) -> {model_path}")
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()