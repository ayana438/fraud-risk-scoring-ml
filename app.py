import json

import joblib
import pandas as pd
import streamlit as st

from src.config import (
    CHURN_COST_FN,
    CHURN_COST_FP,
    CHURN_METRICS_PATH,
    CHURN_MODEL_PATH,
    COST_FN,
    COST_FP,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
)
from src.dataset import load_churn_dataset, load_postgres_telecom_dataset
from src.train import split_data

MODES = {
    "Отток клиентов (Telco Customer Churn)": {
        "key": "churn",
        "model": CHURN_MODEL_PATH,
        "metrics": CHURN_METRICS_PATH,
        "cost_fn": CHURN_COST_FN,
        "cost_fp": CHURN_COST_FP,
        "train_cmd": "python -m src.train --source churn",
    },
    "Фрод (PostgreSQL telecom_analytics)": {
        "key": "fraud",
        "model": DEFAULT_MODEL_PATH,
        "metrics": DEFAULT_METRICS_PATH,
        "cost_fn": COST_FN,
        "cost_fp": COST_FP,
        "train_cmd": "python -m src.train --source postgres",
    },
}


@st.cache_data(show_spinner="Загружаю данные...")
def load_data(key: str) -> tuple[pd.DataFrame, pd.Series]:
    if key == "churn":
        X, y, _ = load_churn_dataset()
        # Только тестовая часть: этих клиентов модель не видела при обучении
        _, X, _, y = split_data(X, y)
    else:
        X, y, _ = load_postgres_telecom_dataset()
    return X, y


st.set_page_config(page_title="Скоринг клиентов", layout="wide")
st.title("Скоринг клиентов: отток и фрод")

mode = MODES[st.sidebar.radio("Задача", list(MODES))]
key = mode["key"]

if not mode["model"].exists() or not mode["metrics"].exists():
    st.error(f"Модель ещё не обучена. Сначала запусти: {mode['train_cmd']}")
    st.stop()

pipe = joblib.load(mode["model"])
metrics = json.loads(mode["metrics"].read_text(encoding="utf-8"))
best = metrics["models"][metrics["best_model"]]
best_threshold = best["optimal_threshold"]["threshold"]

st.subheader("Качество моделей на тестовой выборке")
st.dataframe(
    pd.DataFrame(
        [
            {
                "Модель": name,
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
                "Порог": m["optimal_threshold"]["threshold"],
                "Precision": m["optimal_threshold"]["precision"],
                "Recall": m["optimal_threshold"]["recall"],
                "Потери": m["optimal_threshold"]["cost"],
            }
            for name, m in metrics["models"].items()
        ]
    ),
    width="stretch",
    hide_index=True,
)
st.caption(
    f"Используется {metrics['best_model']}. Эта таблица посчитана при обучении и от настроек ниже не зависит."
)

st.subheader("Подбор порога")
threshold = st.slider(
    "Порог: клиент попадает в список, если risk_score не ниже этого значения",
    min_value=0.05,
    max_value=0.95,
    value=float(best_threshold),
    step=0.01,
    key=f"threshold_{key}",
)
col_fn, col_fp = st.columns(2)
cost_fn = col_fn.number_input(
    "Стоимость FN (пропустили)", min_value=0.0, value=mode["cost_fn"], step=50.0, key=f"fn_{key}"
)
cost_fp = col_fp.number_input(
    "Стоимость FP (ложная тревога)", min_value=0.0, value=mode["cost_fp"], step=50.0, key=f"fp_{key}"
)

try:
    X, y = load_data(key)
except Exception as exc:
    st.warning(f"Не удалось загрузить данные: {exc}")
    st.stop()

scores = pipe.predict_proba(X)[:, 1]
flagged = scores >= threshold
actual = y.to_numpy() == 1
tp = int((flagged & actual).sum())
fp = int((flagged & ~actual).sum())
fn = int((~flagged & actual).sum())
tn = int((~flagged & ~actual).sum())

row1 = st.columns(4)
row1[0].metric("TP (нашли)", tp)
row1[1].metric("FP (ложные)", fp)
row1[2].metric("FN (пропустили)", fn)
row1[3].metric("TN (верно не тронули)", tn)
row2 = st.columns(4)
row2[0].metric("Precision", f"{tp / (tp + fp):.2f}" if tp + fp else "—")
row2[1].metric("Recall", f"{tp / (tp + fn):.2f}" if tp + fn else "—")
row2[2].metric("Потери", f"{fn * cost_fn + fp * cost_fp:,.0f}")
row2[3].metric("Потери без модели", f"{(tp + fn) * cost_fn:,.0f}")

st.subheader(f"Клиенты в списке: {tp + fp} из {len(X)}")
st.caption("Список меняется вместе с порогом. Стоимость ошибок влияет только на потери.")
table = X.copy()
table.insert(0, "risk_score", scores.round(4))
table.insert(1, "actual", y.to_numpy())
st.dataframe(table[flagged].sort_values("risk_score", ascending=False), width="stretch")
