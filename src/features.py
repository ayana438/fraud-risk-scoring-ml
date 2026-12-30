import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Строит ColumnTransformer без утечки данных (fit только на train)."""
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()

    # Исключаем сырые идентификаторы и текстовые метки времени, если попали в X
    id_like = {"id", "subscriber_id", "customer_id", "transaction_id", "event_ts", "timestamp"}
    numeric_cols = [c for c in numeric_cols if c.lower() not in id_like]
    categorical_cols = [c for c in categorical_cols if c.lower() not in id_like]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipe, categorical_cols))

    if not transformers:
        raise ValueError("Не удалось определить признаки для обучения.")

    return ColumnTransformer(transformers=transformers, remainder="drop")