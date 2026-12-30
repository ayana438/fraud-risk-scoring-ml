import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DEFAULT_CSV_PATH = DATA_DIR / "dataset.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "risk_scoring_model.joblib"
DEFAULT_METRICS_PATH = REPORTS_DIR / "metrics.json"

# Отток: публичный датасет IBM Telco Customer Churn
CHURN_CSV_PATH = DATA_DIR / "telco_churn.csv"
CHURN_MODEL_PATH = MODELS_DIR / "churn_model.joblib"
CHURN_METRICS_PATH = REPORTS_DIR / "churn_metrics.json"

# Подключение к локальному PostgreSQL (витрина из 2-го проекта)
# Берётся из переменной окружения PG_DSN или из файла .env (образец: .env.example)
def _read_pg_dsn() -> str:
    if os.environ.get("PG_DSN"):
        return os.environ["PG_DSN"]
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "PG_DSN":
                return value.strip()
    return "postgresql://postgres@localhost:5432/telecom_analytics"


PG_DSN = _read_pg_dsn()

# Возможные названия целевой колонки при автоопределении
TARGET_CANDIDATES = ("target", "label", "is_fraud", "fraud", "Class", "churn", "Exited")

# Бизнес-стоимость ошибок (в у.е.): пропуск риска дороже ложного срабатывания
COST_FN = 5000.0  # пропущенный фрод / дефолт / ушедший клиент
COST_FP = 200.0   # ложная блокировка / лишний звонок / удержание

# Для оттока (условное допущение, в реальной компании берётся из её данных)
CHURN_COST_FN = 500.0  # ушедший клиент, которого не заметили
CHURN_COST_FP = 100.0  # предложение клиенту, который и так не ушёл бы

RANDOM_STATE = 42
TEST_SIZE = 0.2