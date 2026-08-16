from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
BUNDLED_TEST_CSV = APP_DIR / "test_data.csv"

TARGET_COL = "y"
POSITIVE_LABEL = "yes"

MODEL_CHOICES = {
    "Logistic Regression": "logistic_regression",
    "Decision Tree": "decision_tree",
    "K-Nearest Neighbors": "knn",
    "Naive Bayes (Gaussian)": "naive_bayes",
    "Random Forest (Ensemble)": "random_forest",
}

EXPECTED_FEATURES = [
    "age", "job", "marital", "education", "default", "balance", "housing",
    "loan", "contact", "day", "month", "duration", "campaign", "pdays",
    "previous", "poutcome",
]


@st.cache_resource
def load_pipeline(model_key: str):
    return joblib.load(MODEL_DIR / f"{model_key}_pipeline.pkl")


@st.cache_data
def load_bundled_test_data() -> pd.DataFrame:
    return pd.read_csv(BUNDLED_TEST_CSV)


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """Handle both comma- and semicolon-separated CSVs."""
    frame = pd.read_csv(uploaded_file)
    if frame.shape[1] == 1:  # probably semicolon separated (raw UCI format)
        uploaded_file.seek(0)
        frame = pd.read_csv(uploaded_file, sep=";")
    return frame


def render_metric_cards(scores: dict) -> None:
    top = st.columns(3)
    bottom = st.columns(3)
    order = ["Accuracy", "AUC", "Precision", "Recall", "F1 Score", "MCC"]
    for slot, label in zip(top + bottom, order):
        slot.metric(label, f"{scores[label]:.4f}")


def main() -> None:
    st.set_page_config(page_title="Bank Marketing Classifier",
                       page_icon="🏦", layout="wide")
    st.title("🏦 Bank Marketing — Term Deposit Prediction")
    st.caption(
        "ML Assignment 2 · BITS WILP M.Tech (AIML/DSE) · "
        "Mohmmed Aman Khan (2025ac05561) · "
        "Dataset: UCI Bank Marketing (bank-full.csv) · Target: client subscribes to a term deposit"
    )

    with st.sidebar:
        st.header("⚙️ Controls")
        model_label = st.selectbox(
            "Choose a model", list(MODEL_CHOICES.keys()))
        uploaded = st.file_uploader(
            "Upload test data (CSV)",
            type=["csv"],
            help="Must contain the 16 Bank Marketing feature columns; "
            f"include a '{TARGET_COL}' column to see evaluation metrics.",
        )
        st.markdown("---")
        st.markdown(
            "**Models available**\n\n"
            + "\n".join(f"- {name}" for name in MODEL_CHOICES)
        )

    if uploaded is not None:
        data = read_uploaded_csv(uploaded)
        source_note = f"Using uploaded file: `{uploaded.name}`"
    else:
        data = load_bundled_test_data()
        source_note = "No file uploaded — using the bundled `test_data.csv` (held-out 20% split)."
    st.info(f"{source_note}  |  Rows: **{len(data)}**")

    missing = [c for c in EXPECTED_FEATURES if c not in data.columns]
    if missing:
        st.error(
            f"Uploaded CSV is missing required feature columns: {missing}")
        st.stop()

    with st.expander("🔍 Preview data"):
        st.dataframe(data.head(20), width="stretch")

    pipeline = load_pipeline(MODEL_CHOICES[model_label])
    X_eval = data[EXPECTED_FEATURES]
    y_pred = pipeline.predict(X_eval)
    y_score = pipeline.predict_proba(X_eval)[:, 1]

    st.subheader(f"Results — {model_label}")

    if TARGET_COL in data.columns:
        y_true = (data[TARGET_COL].astype(str).str.lower()
                  == POSITIVE_LABEL).astype(int)

        scores = {
            "Accuracy": accuracy_score(y_true, y_pred),
            "AUC": roc_auc_score(y_true, y_score),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1 Score": f1_score(y_true, y_pred, zero_division=0),
            "MCC": matthews_corrcoef(y_true, y_pred),
        }

        st.markdown("#### 📊 Evaluation metrics")
        render_metric_cards(scores)

        left, right = st.columns(2)
        with left:
            st.markdown("#### 🧮 Confusion matrix")
            cm = confusion_matrix(y_true, y_pred)
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["no", "yes"],
                yticklabels=["no", "yes"],
                ax=ax,
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig, width="content")
            plt.close(fig)

        with right:
            st.markdown("#### 📋 Classification report")
            report = classification_report(
                y_true,
                y_pred,
                target_names=["no (0)", "yes (1)"],
                output_dict=True,
                zero_division=0,
            )
            st.dataframe(
                pd.DataFrame(report).transpose().round(4), width="stretch"
            )
    else:
        st.warning(
            f"No '{TARGET_COL}' column found — showing predictions only "
            "(metrics need ground-truth labels)."
        )

    st.markdown("#### 🔮 Predictions")
    preview = data.copy()
    preview["predicted_y"] = pd.Series(y_pred).map({0: "no", 1: "yes"}).values
    preview["probability_yes"] = y_score.round(4)
    st.dataframe(preview.head(50), width="stretch")
    st.download_button(
        "⬇️ Download all predictions (CSV)",
        preview.to_csv(index=False).encode(),
        file_name="predictions.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
