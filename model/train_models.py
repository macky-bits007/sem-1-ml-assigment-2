import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
RAW_DATA = PROJECT_DIR / "data" / "bank-full.csv"
TEST_CSV = PROJECT_DIR / "test_data.csv"
METRICS_JSON = BASE_DIR / "metrics.json"

TARGET_COL = "y"
POSITIVE_LABEL = "yes"
RANDOM_SEED = 42

MODEL_ZOO = {
    "logistic_regression": LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
    "decision_tree": DecisionTreeClassifier(
        max_depth=10, min_samples_leaf=10, random_state=RANDOM_SEED
    ),
    "knn": KNeighborsClassifier(n_neighbors=15),
    "naive_bayes": GaussianNB(),
    "random_forest": RandomForestClassifier(
        n_estimators=150, min_samples_leaf=3, random_state=RANDOM_SEED, n_jobs=-1
    ),
}


def build_preprocessor(feature_frame: pd.DataFrame) -> ColumnTransformer:
    """Scale numeric columns, one-hot encode categorical ones."""
    numeric_cols = feature_frame.select_dtypes(
        include="number").columns.tolist()
    categorical_cols = [
        c for c in feature_frame.columns if c not in numeric_cols]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute the six metrics required by the assignment."""
    y_pred = pipeline.predict(X_test)
    y_score = pipeline.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "auc": round(roc_auc_score(y_test, y_score), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "mcc": round(matthews_corrcoef(y_test, y_pred), 4),
    }


def main() -> None:
    frame = pd.read_csv(RAW_DATA, sep=";")
    print(
        f"Loaded {RAW_DATA.name}: {frame.shape[0]} rows, {frame.shape[1]} columns")

    features = frame.drop(columns=[TARGET_COL])
    labels = (frame[TARGET_COL] == POSITIVE_LABEL).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        stratify=labels,
        random_state=RANDOM_SEED,
    )

    # Persist the raw test split (with original labels) for the Streamlit app.
    test_split = X_test.copy()
    test_split[TARGET_COL] = frame.loc[X_test.index, TARGET_COL]
    test_split.to_csv(TEST_CSV, index=False)
    print(f"Saved test split -> {TEST_CSV} ({len(test_split)} rows)")

    all_metrics = {}
    for name, estimator in MODEL_ZOO.items():
        pipeline = Pipeline(
            steps=[
                ("preprocess", build_preprocessor(features)),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        all_metrics[name] = evaluate(pipeline, X_test, y_test)

        artifact = BASE_DIR / f"{name}_pipeline.pkl"
        joblib.dump(pipeline, artifact, compress=3)
        print(f"{name:20s} {all_metrics[name]}  -> {artifact.name}")

    METRICS_JSON.write_text(json.dumps(all_metrics, indent=2))
    print(f"Saved metrics -> {METRICS_JSON}")


if __name__ == "__main__":
    main()
