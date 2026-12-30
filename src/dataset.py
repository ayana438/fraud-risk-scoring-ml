from pathlib import Path
import pandas as pd

from src.config import CHURN_CSV_PATH, DEFAULT_CSV_PATH, PG_DSN, TARGET_CANDIDATES


def detect_target_column(df: pd.DataFrame, target_col: str | None = None) -> str:
    if target_col and target_col in df.columns:
        return target_col
    for col in TARGET_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(
        f"Не найдена целевая колонка. Ожидались: {TARGET_CANDIDATES}, "
        f"доступны: {list(df.columns)}"
    )


def load_csv_dataset(
    csv_path: Path = DEFAULT_CSV_PATH, target_col: str | None = None
) -> tuple[pd.DataFrame, pd.Series, str]:
    df = pd.read_csv(csv_path)
    target = detect_target_column(df, target_col)
    y = df[target].astype(int)
    X = df.drop(columns=[target])
    return X, y, target


def load_churn_dataset(csv_path: Path = CHURN_CSV_PATH) -> tuple[pd.DataFrame, pd.Series, str]:
    """Загружает Telco Customer Churn. customerID становится индексом, а не признаком."""
    df = pd.read_csv(csv_path, index_col="customerID")
    # У новых клиентов (tenure = 0) TotalCharges пустой: им ещё ничего не начислили
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    y = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    return df.drop(columns=["Churn"]), y, "Churn"


def load_postgres_telecom_dataset(dsn: str = PG_DSN) -> tuple[pd.DataFrame, pd.Series, str]:
    """Собирает витрину признаков по абонентам из telecom_analytics."""
    query = """
    WITH cdr_agg AS (
        SELECT
            subscriber_id,
            COUNT(*) AS events_cnt,
            SUM(CASE WHEN event_type = 'call' THEN 1 ELSE 0 END) AS calls_cnt,
            SUM(CASE WHEN event_type = 'sms' THEN 1 ELSE 0 END) AS sms_cnt,
            SUM(CASE WHEN event_type = 'data' THEN 1 ELSE 0 END) AS data_cnt,
            COALESCE(SUM(cost_amount), 0) AS total_cdr_cost,
            COALESCE(AVG(cost_amount), 0) AS avg_event_cost,
            COUNT(DISTINCT counterparty_hash) AS unique_targets,
            SUM(CASE WHEN EXTRACT(HOUR FROM event_ts) BETWEEN 0 AND 5 THEN 1 ELSE 0 END) AS night_events_cnt
        FROM cdr_events
        GROUP BY subscriber_id
    ),
    topup_agg AS (
        SELECT
            subscriber_id,
            COUNT(*) AS topups_cnt,
            COALESCE(SUM(amount), 0) AS total_topup_amount,
            COALESCE(AVG(amount), 0) AS avg_topup_amount,
            SUM(CASE WHEN status <> 'success' THEN 1 ELSE 0 END) AS failed_topups_cnt
        FROM topups
        GROUP BY subscriber_id
    ),
    alert_agg AS (
        SELECT
            subscriber_id,
            COUNT(*) AS alerts_cnt,
            COALESCE(MAX(risk_score), 0) AS max_risk_score
        FROM fraud_alerts
        GROUP BY subscriber_id
    )
    SELECT
        s.subscriber_id,
        t.name AS tariff_name,
        t.monthly_fee,
        COALESCE(c.events_cnt, 0) AS events_cnt,
        COALESCE(c.calls_cnt, 0) AS calls_cnt,
        COALESCE(c.sms_cnt, 0) AS sms_cnt,
        COALESCE(c.data_cnt, 0) AS data_cnt,
        COALESCE(c.total_cdr_cost, 0) AS total_cdr_cost,
        COALESCE(c.avg_event_cost, 0) AS avg_event_cost,
        COALESCE(c.unique_targets, 0) AS unique_targets,
        COALESCE(c.night_events_cnt, 0) AS night_events_cnt,
        COALESCE(p.topups_cnt, 0) AS topups_cnt,
        COALESCE(p.total_topup_amount, 0) AS total_topup_amount,
        COALESCE(p.avg_topup_amount, 0) AS avg_topup_amount,
        COALESCE(p.failed_topups_cnt, 0) AS failed_topups_cnt,
        CASE WHEN COALESCE(a.alerts_cnt, 0) > 0 THEN 1 ELSE 0 END AS is_fraud_risk
    FROM subscribers s
    JOIN tariffs t ON t.tariff_id = s.tariff_id
    LEFT JOIN cdr_agg c ON c.subscriber_id = s.subscriber_id
    LEFT JOIN topup_agg p ON p.subscriber_id = s.subscriber_id
    LEFT JOIN alert_agg a ON a.subscriber_id = s.subscriber_id
    """
    import psycopg2  # нужен только для PostgreSQL, отток работает без него

    conn = psycopg2.connect(dsn)
    try:
        with conn.cursor() as cur:
            cur.execute(query)
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
        df = pd.DataFrame(rows, columns=cols)
    finally:
        conn.close()

    numeric_float_cols = [
        "monthly_fee",
        "events_cnt",
        "calls_cnt",
        "sms_cnt",
        "data_cnt",
        "total_cdr_cost",
        "avg_event_cost",
        "unique_targets",
        "night_events_cnt",
        "topups_cnt",
        "total_topup_amount",
        "avg_topup_amount",
        "failed_topups_cnt",
    ]
    for col in numeric_float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    target = "is_fraud_risk"
    y = df[target].astype(int)
    drop_cols = [target, "subscriber_id"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return X, y, target