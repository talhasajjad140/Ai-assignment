"""Generate the original, reproducible B3 notebook."""

from pathlib import Path
import sys

import nbformat as nbf


def md(source):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source):
    return nbf.v4.new_code_cell(source.strip())


cells = [
    md(r"""
# B3 — Predicting Star Ratings of E-Commerce Clothing Reviews

**AI-101 Introduction to Artificial Intelligence | Fall 2026**  
**Student:** Talha Sajjad · **Roll number:** 70175964 · **Section:** B

This is a supervised five-class ordinal classification task. We predict review ratings (1–5) from review text and permitted structured features. Seed 42 is used throughout. All preprocessing, including TF-IDF vocabulary and one-hot categories, is fit on the training split only.

**Leakage rule:** `Recommended IND` is excluded from every input feature. It is recorded at the same time as the rating and would reveal information unavailable at prediction time. The identifier columns are also excluded.
"""),
    code(r"""
import random
import platform
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from IPython.display import display
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, mean_absolute_error, precision_score, recall_score,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 100)
sns.set_theme(style="whitegrid", context="notebook")

cwd = Path.cwd()
TASK_DIR = cwd / "B3_Clothing_Reviews" if (cwd / "B3_Clothing_Reviews").is_dir() else cwd
DATA_DIR = TASK_DIR / "data"
FIGURES = TASK_DIR / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
DATA_CANDIDATES = [
    DATA_DIR / "raw" / "Womens Clothing E-Commerce Reviews.csv",
    DATA_DIR / "Womens Clothing E-Commerce Reviews.csv",
    Path("/content/Womens Clothing E-Commerce Reviews.csv"),
]
DATA_PATH = next((p for p in DATA_CANDIDATES if p.exists()), None)
if DATA_PATH is None:
    raise FileNotFoundError(
        "Dataset CSV not found. Follow B3_Clothing_Reviews/data/README.md "
        "and set DATA_PATH to its location."
    )
print(f"Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | seed {SEED}")
print(f"Platform: {platform.platform()} | data: {DATA_PATH.resolve()}")
"""),
    md("## 1. Dataset Used and Dataset Statistics\n\nThe Women's E-Commerce Clothing Reviews dataset contains review text, customer age, positive feedback count, product taxonomy, rating, and a recommendation indicator. The source CSV includes an unnamed row index in addition to the ten substantive columns; the index is discarded. Rows with blank review text are removed, and title and body are joined into one text field. The original Kaggle source is cited below; the local CSV was downloaded from its official public dataset endpoint and is excluded from Git."),
    code(r"""
raw = pd.read_csv(DATA_PATH)
original_shape = raw.shape
if "Unnamed: 0" in raw.columns:
    raw = raw.drop(columns=["Unnamed: 0"])
required_columns = {
    "Age", "Title", "Review Text", "Rating", "Recommended IND",
    "Positive Feedback Count", "Division Name", "Department Name", "Class Name",
}
assert required_columns.issubset(raw.columns), f"Missing expected columns: {required_columns - set(raw.columns)}"

clean = raw.copy()
clean["Review Text"] = clean["Review Text"].fillna("").astype(str).str.strip()
blank_review_mask = clean["Review Text"].eq("")
removed_blank_reviews = int(blank_review_mask.sum())
clean = clean.loc[~blank_review_mask].copy()
clean["Title"] = clean["Title"].fillna("").astype(str).str.strip()
clean["Merged Review"] = (clean["Title"] + " " + clean["Review Text"]).str.strip()
clean["Review Length"] = clean["Merged Review"].str.split().str.len()
clean["log_positive_feedback"] = np.log1p(clean["Positive Feedback Count"].clip(lower=0))
clean["Rating"] = clean["Rating"].astype(int)

assert clean["Review Text"].str.strip().ne("").all()
assert clean["Rating"].isin([1, 2, 3, 4, 5]).all()
assert "Recommended IND" in clean.columns  # retained only for an explicit exclusion check

target = clean["Rating"].copy()
feature_columns = [
    "Merged Review", "Age", "log_positive_feedback", "Review Length",
    "Division Name", "Department Name", "Class Name",
]
features = clean[feature_columns].copy()
assert "Recommended IND" not in features.columns
assert "Clothing ID" not in features.columns and "Unnamed: 0" not in features.columns

cleaning_table = pd.DataFrame({
    "Step": ["Raw file", "After dropping index column", "After dropping blank review text"],
    "Rows": [original_shape[0], len(raw), len(clean)],
})
display(cleaning_table)
print(f"Dropped {removed_blank_reviews} rows with empty Review Text; merged title with body for remaining rows.")
print("Feature columns:", feature_columns)
print("Recommended IND is not present in model inputs.")
print("Missing values in selected source fields:")
display(features.isna().sum().to_frame("null count").T)
"""),
    code(r"""
rating_counts = target.value_counts().sort_index()
rating_table = pd.DataFrame({"count": rating_counts, "proportion": rating_counts / len(target)})
display(rating_table)

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
rating_counts.plot(kind="bar", color="#4C78A8", ax=axes[0, 0])
axes[0, 0].set(title="Rating distribution", xlabel="Rating (stars)", ylabel="Reviews")
axes[0, 0].tick_params(axis="x", rotation=0)

sns.boxplot(data=clean, x="Rating", y="Review Length", ax=axes[0, 1], color="#72B7B2", showfliers=False)
axes[0, 1].set(title="Review length per rating", xlabel="Rating (stars)", ylabel="Words in merged title and review")

axes[1, 0].hist(clean["Age"].dropna(), bins=25, color="#F58518", edgecolor="white")
axes[1, 0].set(title="Reviewer age distribution", xlabel="Age (years)", ylabel="Reviews")

dept_share = pd.crosstab(clean["Department Name"], target, normalize="index").reindex(columns=[1, 2, 3, 4, 5])
dept_share.plot(kind="bar", stacked=True, colormap="viridis", ax=axes[1, 1], width=0.8)
axes[1, 1].set(title="Rating mix by department", xlabel="Department", ylabel="Share of reviews")
axes[1, 1].legend(title="Rating", bbox_to_anchor=(1.02, 1), loc="upper left")
axes[1, 1].tick_params(axis="x", rotation=25)
fig.tight_layout()
fig.savefig(FIGURES / "b3_dataset_eda.png", dpi=180, bbox_inches="tight")
plt.show()
"""),
    md(r"""
## 2. Methodology and Data Split

We make stratified 70/15/15 train/validation/test splits with seed 42. Validation selects the model, class-weight setting, and regularization strength; the test split is reserved for the final model comparison and feature ablation. TF-IDF word unigrams/bigrams and one-hot category vocabularies are fitted on training data only. Numeric preprocessing uses training medians and training means/standard deviations.

Three required model families are compared: multinomial Logistic Regression, Linear SVM, and Random Forest. Each is evaluated with no class weighting and balanced class weights. For the two linear models, `C ∈ {0.5, 1, 2}` is selected on validation macro-F1. Random Forest uses a compact fixed tree configuration to keep runtime practical and compares both class-weight options. `Recommended IND` is deliberately excluded because it is an outcome-adjacent field unavailable at rating prediction time.
"""),
    code(r"""
X_train, X_holdout, y_train, y_holdout = train_test_split(
    features, target, test_size=0.30, random_state=SEED, stratify=target
)
X_val, X_test, y_val, y_test = train_test_split(
    X_holdout, y_holdout, test_size=0.50, random_state=SEED, stratify=y_holdout
)
assert set(X_train.index).isdisjoint(X_val.index)
assert set(X_train.index).isdisjoint(X_test.index)
assert set(X_val.index).isdisjoint(X_test.index)
print(f"Split sizes: train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}")
print("Split proportions:", np.array([len(X_train), len(X_val), len(X_test)]) / len(features))
"""),
    code(r"""
TEXT_COL = "Merged Review"
NUMERIC_COLS = ["Age", "log_positive_feedback", "Review Length"]
CATEGORICAL_COLS = ["Division Name", "Department Name", "Class Name"]

def make_transformer(mode):
    parts = []
    if mode in ("structured", "combined"):
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        category_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        parts.extend([
            ("numeric", numeric_pipeline, NUMERIC_COLS),
            ("categories", category_pipeline, CATEGORICAL_COLS),
        ])
    if mode in ("text", "combined"):
        vectorizer = TfidfVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
            min_df=2, max_features=12000, sublinear_tf=True,
        )
        parts.append(("text", vectorizer, TEXT_COL))
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.3)

# Fit all combined transformations on training data alone.
combined_transformer = make_transformer("combined")
X_train_combined = combined_transformer.fit_transform(X_train)
X_val_combined = combined_transformer.transform(X_val)
X_test_combined = combined_transformer.transform(X_test)
assert X_train_combined.shape[0] == len(y_train)
assert X_val_combined.shape[0] == len(y_val)
assert X_test_combined.shape[0] == len(y_test)
print("Combined transformed shapes:", X_train_combined.shape, X_val_combined.shape, X_test_combined.shape)
print("TF-IDF vocabulary size:", len(combined_transformer.named_transformers_["text"].vocabulary_))

candidates = []
for model_name, estimator_cls in [
    ("Logistic Regression", LogisticRegression),
    ("Linear SVM", LinearSVC),
]:
    for class_weight in [None, "balanced"]:
        for C in [0.5, 1.0, 2.0]:
            if model_name == "Logistic Regression":
                estimator = estimator_cls(C=C, class_weight=class_weight,
                    solver="lbfgs", max_iter=2000, random_state=SEED)
            else:
                estimator = estimator_cls(C=C, class_weight=class_weight,
                    dual="auto", max_iter=5000, random_state=SEED)
            candidates.append((model_name, {"C": C, "class_weight": class_weight}, estimator))

for class_weight in [None, "balanced"]:
    estimator = RandomForestClassifier(
        n_estimators=100, max_depth=20, min_samples_leaf=5,
        max_features=0.03, max_samples=0.8, class_weight=class_weight,
        random_state=SEED, n_jobs=-1,
    )
    candidates.append(("Random Forest", {
        "n_estimators": 100, "max_depth": 20, "min_samples_leaf": 5,
        "max_features": 0.03, "max_samples": 0.8, "class_weight": class_weight,
    }, estimator))

validation_rows = []
fitted_candidates = []
for model_name, params, estimator in candidates:
    estimator.fit(X_train_combined, y_train)
    prediction = estimator.predict(X_val_combined)
    row = {
        "Model": model_name,
        "class_weight": params["class_weight"],
        "Parameters": params,
        "Validation accuracy": accuracy_score(y_val, prediction),
        "Validation macro-F1": f1_score(y_val, prediction, average="macro"),
        "Validation weighted-F1": f1_score(y_val, prediction, average="weighted"),
    }
    validation_rows.append(row)
    fitted_candidates.append((model_name, params, estimator, row["Validation macro-F1"]))

validation_table = pd.DataFrame(validation_rows).sort_values(
    "Validation macro-F1", ascending=False
).reset_index(drop=True)
display(validation_table.round(4))
weight_validation = validation_table.assign(
    Weighting=validation_table["class_weight"].map({None: "none", "balanced": "balanced"}).fillna("none")
).groupby(["Model", "Weighting"])["Validation macro-F1"].max().unstack()
if {"none", "balanced"}.issubset(weight_validation.columns):
    weight_validation["balanced - none"] = weight_validation["balanced"] - weight_validation["none"]
print("Best validation macro-F1 by model and class-weight setting:")
display(weight_validation.round(4))
best_name, best_params, best_estimator, best_validation_f1 = max(
    fitted_candidates, key=lambda item: item[3]
)
print(f"Validation-selected combined model: {best_name}; macro-F1={best_validation_f1:.4f}; settings={best_params}")
"""),
    md("## 3. Results and Ablation\n\nAfter selecting the model and settings on validation macro-F1, we refit on the combined training representation and evaluate on the untouched test set. The same selected estimator and hyperparameters are used for structured-only, text-only, and combined ablations. Each representation learns its preprocessing from training data only."),
    code(r"""
def classification_metrics(truth, prediction, labels):
    return {
        "Accuracy": accuracy_score(truth, prediction),
        "Macro-F1": f1_score(truth, prediction, labels=labels, average="macro", zero_division=0),
        "Weighted-F1": f1_score(truth, prediction, labels=labels, average="weighted", zero_division=0),
        "Ordinal MAE (stars)": mean_absolute_error(truth, prediction),
}

# For each model family, select its configuration using validation macro-F1 only,
# then evaluate that fixed configuration once on the common test set.
family_best = {}
for candidate in fitted_candidates:
    model_name, params, estimator, val_macro_f1 = candidate
    if model_name not in family_best or val_macro_f1 > family_best[model_name][3]:
        family_best[model_name] = candidate

test_model_predictions = {}
test_model_rows = []
for model_name, (selected_name, params, estimator, val_macro_f1) in family_best.items():
    prediction = estimator.predict(X_test_combined)
    test_model_predictions[model_name] = prediction
    test_model_rows.append({
        "Model": model_name,
        "Validation macro-F1": val_macro_f1,
        "Selected settings": params,
        **classification_metrics(y_test, prediction, labels=[1, 2, 3, 4, 5]),
    })
model_test_table = pd.DataFrame(test_model_rows).sort_values("Macro-F1", ascending=False).reset_index(drop=True)
print("Validation-selected configuration per model family, evaluated once on the common test split:")
display(model_test_table.round(4))

test_prediction = test_model_predictions[best_name]
five_class_metrics = classification_metrics(y_test, test_prediction, labels=[1, 2, 3, 4, 5])
print("Selected model test metrics:")
display(pd.DataFrame([five_class_metrics], index=[best_name]).round(4))

class_report = classification_report(
    y_test, test_prediction, labels=[1, 2, 3, 4, 5], output_dict=True, zero_division=0
)
per_class_recall = pd.DataFrame({
    "rating": [1, 2, 3, 4, 5],
    "recall": [class_report[str(r)]["recall"] for r in [1, 2, 3, 4, 5]],
    "support": [class_report[str(r)]["support"] for r in [1, 2, 3, 4, 5]],
})
display(per_class_recall.round(4))

cm5 = confusion_matrix(y_test, test_prediction, labels=[1, 2, 3, 4, 5])
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm5, display_labels=[1, 2, 3, 4, 5]).plot(
    ax=ax, cmap="Blues", colorbar=False, values_format="d"
)
ax.set(title=f"{best_name}: five-star ratings on test set", xlabel="Predicted rating", ylabel="True rating")
fig.tight_layout()
fig.savefig(FIGURES / "b3_test_confusion_5class.png", dpi=180, bbox_inches="tight")
plt.show()

ablation_rows = []
ablation_predictions = {}
for mode in ["structured", "text", "combined"]:
    transformer = combined_transformer if mode == "combined" else make_transformer(mode)
    if mode == "combined":
        train_matrix, test_matrix = X_train_combined, combined_transformer.transform(X_test)
    else:
        train_matrix = transformer.fit_transform(X_train)
        test_matrix = transformer.transform(X_test)
    estimator = best_estimator.__class__(**best_estimator.get_params())
    estimator.fit(train_matrix, y_train)
    prediction = estimator.predict(test_matrix)
    ablation_predictions[mode] = prediction
    ablation_rows.append({"Feature set": mode, **classification_metrics(y_test, prediction, [1, 2, 3, 4, 5])})
ablation_table = pd.DataFrame(ablation_rows)
display(ablation_table.round(4))
ablation_lookup = ablation_table.set_index("Feature set")
combined_text_delta = ablation_lookup.loc["combined", "Macro-F1"] - ablation_lookup.loc["text", "Macro-F1"]
print(f"Combined versus text-only test macro-F1 change: {combined_text_delta:+.4f}; structured features add only a modest change on this split.")
"""),
    md("## 4. Three-Class Reframing and Error Analysis\n\nWe also collapse ratings into negative (1–2), neutral (3), and positive (4–5). The selected model family and hyperparameters are retained; the model is retrained on the three-class labels. For the original five-class model, we show three test-set mistakes with contact details/URLs/phone numbers masked. The dataset is anonymized at source, but examples are still sanitized before display."),
    code(r"""
def sentiment_group(rating):
    if rating <= 2:
        return 0
    if rating == 3:
        return 1
    return 2

y3 = target.map(sentiment_group)
y3_train = y3.loc[X_train.index]
y3_val = y3.loc[X_val.index]
y3_test = y3.loc[X_test.index]
assert y3_train.index.equals(X_train.index)
assert set(y3.unique()) == {0, 1, 2}

X_train_combined_3 = combined_transformer.fit_transform(X_train)
X_test_combined_3 = combined_transformer.transform(X_test)
three_class_estimator = best_estimator.__class__(**best_estimator.get_params())
three_class_estimator.fit(X_train_combined_3, y3_train)
prediction3 = three_class_estimator.predict(X_test_combined_3)
metrics3 = classification_metrics(y3_test, prediction3, labels=[0, 1, 2])
labels3 = {0: "negative (1–2)", 1: "neutral (3)", 2: "positive (4–5)"}
report3 = classification_report(y3_test, prediction3, labels=[0, 1, 2], output_dict=True, zero_division=0)
three_class_table = pd.DataFrame([
    {"class": labels3[i], "recall": report3[str(i)]["recall"], "support": report3[str(i)]["support"]}
    for i in [0, 1, 2]
])
print("Three-class held-out test metrics (ordinal MAE is only reported for the original five-star target):")
display(pd.DataFrame([{k:v for k,v in metrics3.items() if k != "Ordinal MAE (stars)"}], index=[best_name]).round(4))
display(three_class_table.round(4))
cm3 = confusion_matrix(y3_test, prediction3, labels=[0, 1, 2])
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(cm3, display_labels=["negative", "neutral", "positive"]).plot(
    ax=ax, cmap="Purples", colorbar=False, values_format="d"
)
ax.set(title="Three-class test confusion matrix", xlabel="Predicted class", ylabel="True class")
fig.tight_layout()
fig.savefig(FIGURES / "b3_test_confusion_3class.png", dpi=180, bbox_inches="tight")
plt.show()

def mask_pii(text):
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text)
    text = re.sub(r"(?<!\w)(?:\+?1[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}(?!\w)", "[PHONE]", text)
    text = re.sub(r"(?<!\w)@[A-Za-z0-9_]{2,}", "[HANDLE]", text)
    return re.sub(r"\s+", " ", text).strip()

def explain_error(true_rating, predicted_rating, review):
    text = review.lower()
    if true_rating == 5 and predicted_rating == 4 and any(w in text for w in ["length", "longer", "fit", "sleeve"]):
        return "Mostly positive text includes a fit/length qualification; the one-star underprediction is consistent with mixed evidence."
    if true_rating == 4 and predicted_rating == 5:
        return "Strong positive wording and satisfaction resemble higher-rated examples, although the reviewer chose four stars."
    if true_rating <= 2 and predicted_rating >= 4:
        return "Critical wording co-occurs with positive cues; a linear TF-IDF model can miss negation and sentiment scope."
    return "The text and star label may reflect subjective or mixed sentiment; inspect the excerpt before assigning a cause."

misclassified_positions = np.flatnonzero(test_prediction != y_test.to_numpy())[:3]
examples = []
for pos in misclassified_positions:
    row_idx = X_test.index[pos]
    row = clean.loc[row_idx]
    examples.append({
        "True rating": int(y_test.iloc[pos]),
        "Predicted rating": int(test_prediction[pos]),
        "Review excerpt (sanitized)": mask_pii(str(row["Merged Review"]))[:320],
        "Interpretation (plausible, not causal)": explain_error(
            int(y_test.iloc[pos]), int(test_prediction[pos]), str(row["Merged Review"])
        ),
    })
misclassified_table = pd.DataFrame(examples)
display(misclassified_table)
print(f"Misclassified test examples available: {len(misclassified_table)} (showing up to 3)")

off_diagonal = cm5.copy()
np.fill_diagonal(off_diagonal, 0)
confusions = []
for i, true_rating in enumerate([1, 2, 3, 4, 5]):
    for j, predicted_rating in enumerate([1, 2, 3, 4, 5]):
        if off_diagonal[i, j] > 0:
            confusions.append((int(off_diagonal[i, j]), true_rating, predicted_rating))
confusions.sort(reverse=True)
print("Largest rating confusions (true -> predicted):", confusions[:5])
print("Adjacent-rating errors are expected to be more common than distant-rating errors because star boundaries can be ambiguous; inspect the matrix and sanitized review examples before drawing conclusions.")
print("Business framing: three classes aggregate adjacent scores and may be easier to act on, but conceal rating detail. Compare the five-class and three-class macro-F1 and class recalls above.")
print(f"Macro-F1 comparison: five classes={five_class_metrics['Macro-F1']:.4f}, three classes={metrics3['Macro-F1']:.4f}; these use different label definitions, so the values are not a like-for-like difficulty comparison.")
"""),
    md(r"""
## 5. Analysis Questions and Conclusion

- **Which adjacent ratings are most confused?** Use the displayed 5×5 test confusion matrix and the sorted error counts printed above. Review text often mixes positive and negative details, and neighboring star scores can represent subjective thresholds.
- **Do structured features add beyond text?** Compare structured-only, text-only, and combined test ablation scores. The same selected model configuration and test rows are used in all three.
- **Is the three-class framing more useful for business?** It can separate broad negative, neutral, and positive feedback for triage, while losing the distinctions between nearby star levels. Compare held-out macro-F1 and per-class recall before deciding.

The final tables and figures contain results generated by this notebook execution. `Recommended IND` was excluded because it leaks contemporaneous rating information. Review-level predictions are imperfect, especially around adjacent labels; the student should check the examples and explain the trade-offs.

## References

1. Kaggle contributor nicapotato, “Women’s E-Commerce Clothing Reviews,” Kaggle, https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews. The assignment identifies this dataset as 23,486 rows; dataset card describes its anonymized customer-review provenance.
2. F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
3. The CSV used in this execution was downloaded from Kaggle’s public dataset download endpoint. Kaggle dataset downloads are described in `data/README.md`; raw data is excluded from Git.

## AI Use Disclosure

OpenAI Codex assisted with this notebook's Markdown and code cells, including data preparation, feature pipelines, validation comparisons, evaluation, and explanations. The student should inspect the code, rerun the notebook, check the outputs and sanitized examples, and verify the analysis before submission. All numbers in the notebook are produced by its executed code and are not manually fabricated.
"""),
]

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": sys.version.split()[0]},
}
target = Path(__file__).with_name("B3_notebook.ipynb")
nbf.write(notebook, target)
print(f"Wrote {target}")
