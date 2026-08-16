# Bank Marketing — Term Deposit Prediction (ML Assignment 2)

M.Tech (AIML/DSE) · Machine Learning · BITS Pilani WILP

**Name:** Mohmmed Aman Khan &nbsp;|&nbsp; **BITS ID:** 2025ac05561

## a. Problem Statement

A Portuguese bank runs direct-marketing phone campaigns to sell term deposits. Calling every
client is expensive, and most calls end in a refusal. The goal of this project is to build and
compare machine learning classification models that predict, from a client's profile and
campaign contact history, **whether the client will subscribe to a term deposit (`yes` / `no`)**.
A reliable classifier lets the bank focus its calls on clients who are actually likely to
subscribe, improving campaign efficiency.

Six evaluation metrics (Accuracy, AUC, Precision, Recall, F1, MCC) are computed for five
classifiers, and the trained models are served through an interactive Streamlit web app
deployed on Streamlit Community Cloud.

## b. Dataset Description

- **Source:** [UCI Machine Learning Repository — Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (file: `bank-full.csv`)
- **Task type:** Binary classification
- **Instances:** 45,211 (assignment minimum: 500 ✔)
- **Features:** 16 input features (assignment minimum: 12 ✔) + 1 target
- **Target:** `y` — has the client subscribed to a term deposit? (`yes` / `no`)
- **Class balance:** imbalanced — only ≈ 11.7% of clients subscribed (`yes`)

| # | Feature | Type | Description |
|---|---------|------|-------------|
| 1 | age | numeric | Age of the client |
| 2 | job | categorical | Type of job (admin., technician, management, …) |
| 3 | marital | categorical | Marital status |
| 4 | education | categorical | Education level |
| 5 | default | categorical | Has credit in default? |
| 6 | balance | numeric | Average yearly balance (euros) |
| 7 | housing | categorical | Has a housing loan? |
| 8 | loan | categorical | Has a personal loan? |
| 9 | contact | categorical | Contact communication type |
| 10 | day | numeric | Last contact day of the month |
| 11 | month | categorical | Last contact month |
| 12 | duration | numeric | Last contact duration (seconds) |
| 13 | campaign | numeric | Number of contacts in this campaign |
| 14 | pdays | numeric | Days since last contact in a previous campaign (−1 = never) |
| 15 | previous | numeric | Number of contacts before this campaign |
| 16 | poutcome | categorical | Outcome of the previous campaign |

**Preprocessing:** categorical features are one-hot encoded and numeric features standardized
inside a single scikit-learn `Pipeline` (`ColumnTransformer`), so each saved model accepts raw
CSV rows directly. The data was split 80% train / 20% test with stratification
(`random_state=42`); the 9,043-row test split is saved as `test_data.csv`.

## c. GitHub Repository Link

👉 **https://github.com/macky-bits007/sem-1-ml-assigment-2**

Repository contents:

```
├── app.py                  # Streamlit web application
├── requirements.txt        # Python dependencies
├── README.md               # this file
├── test_data.csv           # held-out 20% test split (used in experiments & app demo)
├── data/
│   └── bank-full.csv       # raw UCI Bank Marketing dataset
└── model/
    ├── train_models.py     # trains all 5 models, saves pipelines + metrics
    ├── metrics.json        # computed evaluation metrics
    └── *_pipeline.pkl      # 5 saved model pipelines
```

**Live Streamlit App:** 👉 **https://macky-mla2.streamlit.app/**

## d. Models Used — Comparison Table

All 5 models were trained on the same 80% train split and evaluated on the same held-out
20% test split (9,043 instances) of `bank-full.csv`.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9012 | 0.9056 | 0.6445 | 0.3478 | 0.4518 | 0.4261 |
| Decision Tree | 0.8993 | 0.8799 | 0.6031 | 0.4064 | 0.4856 | 0.4425 |
| kNN | 0.9012 | 0.8824 | 0.6767 | 0.2987 | 0.4144 | 0.4063 |
| Naive Bayes | 0.8548 | 0.8101 | 0.4059 | 0.5198 | 0.4559 | 0.3774 |
| Random Forest (Ensemble) | 0.9067 | 0.9308 | 0.6851 | 0.3743 | 0.4841 | 0.4619 |

### Observations on Model Performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Strong baseline: 2nd-best AUC (0.9056) shows the classes are largely linearly separable after one-hot encoding. However, recall is low (0.35) — with an imbalanced target it misses ~65% of actual subscribers, so high accuracy (0.90) is partly the majority class. |
| Decision Tree | With depth capped at 10 to control overfitting, it achieves the best F1 (0.4856) and best recall among the high-precision models (0.41). Its AUC (0.8799) is lower than the linear/ensemble models, reflecting the coarse, axis-aligned probability estimates of a single tree. |
| kNN | Same accuracy as Logistic Regression (0.9012) and the 2nd-highest precision (0.6767), but the worst recall (0.30) and F1 (0.4144) — in a 16-feature one-hot encoded space, distances become less informative (curse of dimensionality), and the minority "yes" class gets outvoted by "no" neighbours. |
| Naive Bayes | Clearly the weakest overall (lowest accuracy 0.8548, AUC 0.8101, MCC 0.3774) because its conditional-independence assumption is violated (e.g., `pdays`/`previous`/`poutcome` are highly related). Interestingly it has the **highest recall (0.52)** — it flags more potential subscribers, at the cost of many false positives (precision 0.41). |
| Random Forest (Ensemble) | Best model overall: highest accuracy (0.9067), AUC (0.9308), precision (0.6851) and MCC (0.4619). Bagging over 150 trees smooths the variance of a single decision tree and captures non-linear feature interactions (e.g., `duration` × `poutcome`) that Logistic Regression cannot. |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** — it leads on 4 of 6 metrics (Accuracy, AUC, Precision, MCC). MCC is the most trustworthy single metric on this imbalanced dataset (~12% positives), and Random Forest's 0.4619 is the best by a clear margin. If the bank instead prioritised *finding as many subscribers as possible* (recall), Naive Bayes or a threshold-tuned Random Forest would be preferable. |

**General note:** because only ~12% of clients subscribe, plain accuracy is misleading (a model
predicting "no" for everyone would already score 0.88). AUC, F1 and especially MCC give a much
fairer picture — this is why the ranking by accuracy (all models ≈ 0.85–0.91) differs sharply
from the ranking by F1/MCC.

## How to Run Locally

```bash
pip install -r requirements.txt
python model/train_models.py   # (optional) retrain — pipelines are already committed
streamlit run app.py
```

## Streamlit App Features

1. **CSV upload** of test data (defaults to the bundled `test_data.csv`)
2. **Model selection dropdown** — all 5 trained models
3. **Evaluation metrics display** — Accuracy, AUC, Precision, Recall, F1, MCC
4. **Confusion matrix** heatmap + full **classification report**
5. Per-row predictions with subscription probability + downloadable predictions CSV
