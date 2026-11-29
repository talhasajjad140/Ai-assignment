"""Generate the original, reproducible A1 notebook."""

from pathlib import Path
import sys

import nbformat as nbf


def md(source):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source):
    return nbf.v4.new_code_cell(source.strip())


cells = [
    md(r"""
# A1 — Breast Cancer Diagnosis

**AI-101 Introduction to Artificial Intelligence | Fall 2026**  
**Student:** Talha Sajjad · **Roll number:** 70175964 · **Section:** B

This notebook compares supervised classifiers for the Wisconsin Diagnostic Breast Cancer dataset. The positive class is explicitly **malignant**. A stratified 80/20 holdout is kept for final evaluation; all tuning and threshold selection use training data only.

## Reproducibility and learning setting

The fixed seed is 42. Logistic Regression is the baseline; RBF SVM and Random Forest provide nonlinear comparisons. Scaling is fitted inside each model pipeline. Grid searches use stratified five-fold CV, optimize malignant-class F1, and do not access the test fold. The threshold study uses out-of-fold training scores and checks its chosen threshold on the held-out test set only after selection.
"""),
    code(r"""
import random
import platform
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from IPython.display import display
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 140)
sns.set_theme(style="whitegrid", context="notebook")

cwd = Path.cwd()
TASK_DIR = cwd / "A1_Breast_Cancer" if (cwd / "A1_Breast_Cancer").is_dir() else cwd
FIGURES = TASK_DIR / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

print(f"Python: {sys.version.split()[0]} | scikit-learn: {sklearn.__version__}")
print(f"Platform: {platform.platform()} | seed: {SEED}")
print(f"Figures will be saved to: {FIGURES.resolve()}")
"""),
    md("## 1. Dataset Used and Dataset Statistics\n\nThe scikit-learn copy of the Wisconsin Diagnostic Breast Cancer dataset contains 30 real-valued measurements derived from digitized fine-needle aspirate images. Its original target encoding is 0 = malignant and 1 = benign. We remap it so malignant is 1 (positive) and benign is 0 for every reported precision, recall, F1, and confusion matrix."),
    code(r"""
dataset = load_breast_cancer(as_frame=True)
X = dataset.data.copy()
y = (dataset.target == 0).astype(int).rename("malignant")

assert X.shape == (569, 30)
assert set(y.unique()) == {0, 1}
assert not X.isna().any().any()
assert (dataset.target_names[0], dataset.target_names[1]) == ("malignant", "benign")
print("Original sklearn encoding:", dict(enumerate(dataset.target_names)))
print("Project encoding: 1 = malignant (positive); 0 = benign")
print("Feature matrix:", X.shape, "| target:", y.shape, "| null feature cells:", int(X.isna().sum().sum()))

class_counts = y.value_counts().sort_index().rename(index={0: "benign", 1: "malignant"})
class_table = pd.DataFrame({"count": class_counts, "proportion": class_counts / len(y)})
display(class_table)
majority_baseline_accuracy = class_counts.max() / len(y)
print(f"Always-predict-majority accuracy: {majority_baseline_accuracy:.4f} (malignant cases would all be missed)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
assert set(X_train.index).isdisjoint(set(X_test.index))
print(f"Stratified split sizes: train={len(X_train)}, test={len(X_test)}")
"""),
    code(r"""
# Training-only descriptive statistics and feature distributions.
display(X_train.describe().T.round(3))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
class_counts.plot(kind="bar", color=["#4C78A8", "#E45756"], ax=axes[0])
axes[0].set(title="Class distribution", xlabel="Diagnosis", ylabel="Number of samples")
axes[0].tick_params(axis="x", rotation=0)

plot_features = ["mean radius", "mean texture", "mean perimeter", "mean area"]
plot_data = X_train[plot_features].copy()
plot_data["diagnosis"] = y_train.map({0: "benign", 1: "malignant"})
plot_data = plot_data.melt(id_vars="diagnosis", var_name="Feature", value_name="Measurement")
sns.boxplot(data=plot_data, x="Feature", y="Measurement", hue="diagnosis", ax=axes[1])
axes[1].set_title("Selected feature distributions (training set)")
axes[1].tick_params(axis="x", rotation=20)
fig.tight_layout()
fig.savefig(FIGURES / "a1_dataset_eda.png", dpi=180, bbox_inches="tight")
plt.show()

train_corr = X_train.corr()
fig, ax = plt.subplots(figsize=(13, 10))
sns.heatmap(train_corr, cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax,
            xticklabels=True, yticklabels=True, cbar_kws={"label": "Pearson correlation"})
ax.set_title("Feature correlation heat map (training split)")
fig.tight_layout()
fig.savefig(FIGURES / "a1_correlation_heatmap.png", dpi=180, bbox_inches="tight")
plt.show()

upper = train_corr.where(np.triu(np.ones(train_corr.shape), k=1).astype(bool))
strong_pairs = upper.stack().rename("correlation").loc[lambda s: s.abs() >= 0.90]
strong_pairs = strong_pairs.reindex(strong_pairs.abs().sort_values(ascending=False).index)
print(f"Feature pairs with |correlation| >= 0.90: {len(strong_pairs)}")
display(strong_pairs.head(15).to_frame().round(3))
"""),
    md(r"""
## 2. Methodology

The fixed split is stratified 80/20 with seed 42. Standardization is part of each `Pipeline`, so each CV fold learns its own scaler from that fold's training portion. We tune Logistic Regression, RBF SVM, and Random Forest using 5-fold `StratifiedKFold`; the selected settings maximize malignant-class F1 on training CV. The untouched test set is reserved for the final comparison.

Search spaces: Logistic Regression `C ∈ {0.01, 0.1, 1, 10}` and class weight `{None, balanced}`; RBF SVM `C ∈ {0.1, 1, 10}`, `gamma ∈ {scale, 0.01, 0.1}`, and class weight `{None, balanced}`; Random Forest `n_estimators ∈ {200, 400}`, `max_depth ∈ {None, 5, 10}`, and class weight `{None, balanced}`. These are compact, predefined grids for reproducible tuning.
"""),
    code(r"""
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}

models = {
    "Logistic Regression": (
        Pipeline([("scale", StandardScaler()),
                  ("model", LogisticRegression(max_iter=5000, solver="liblinear", random_state=SEED))]),
        {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
    ),
    "RBF SVM": (
        Pipeline([("scale", StandardScaler()),
                  ("model", SVC(kernel="rbf", random_state=SEED))]),
        {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1],
         "model__class_weight": [None, "balanced"]},
    ),
    "Random Forest": (
        Pipeline([("scale", StandardScaler()),
                  ("model", RandomForestClassifier(random_state=SEED, n_jobs=1))]),
        {"model__n_estimators": [200, 400], "model__max_depth": [None, 5, 10],
         "model__class_weight": [None, "balanced"]},
    ),
}

searches = {}
for name, (pipeline, param_grid) in models.items():
    print(f"Tuning {name} ...")
    search = GridSearchCV(
        pipeline, param_grid=param_grid, scoring=scoring, refit="f1",
        cv=cv, n_jobs=1, return_train_score=False, error_score="raise",
    )
    search.fit(X_train, y_train)
    searches[name] = search
    print(f"  best CV malignant F1={search.best_score_:.4f}; settings={search.best_params_}")

cv_rows = []
for name, search in searches.items():
    idx = search.best_index_
    cv_rows.append({
        "model": name,
        "CV F1 mean": search.cv_results_["mean_test_f1"][idx],
        "CV F1 sd": search.cv_results_["std_test_f1"][idx],
        "CV recall mean": search.cv_results_["mean_test_recall"][idx],
        "CV recall sd": search.cv_results_["std_test_recall"][idx],
        "CV ROC-AUC mean": search.cv_results_["mean_test_roc_auc"][idx],
        "CV ROC-AUC sd": search.cv_results_["std_test_roc_auc"][idx],
        "selected settings": search.best_params_,
    })
cv_table = pd.DataFrame(cv_rows).sort_values("CV F1 mean", ascending=False).reset_index(drop=True)
display(cv_table.round(4))

best_name = cv_table.loc[0, "model"]
best_estimator = searches[best_name].best_estimator_
print(f"Best model selected by training-CV malignant F1: {best_name}")
"""),
    md("## 3. Results and Analysis\n\nEach tuned model is now evaluated on the same held-out test set. The positive label remains malignant (1). The ROC curve uses the model's continuous decision score or positive-class probability."),
    code(r"""
def positive_score(estimator, features):
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(features), 0.0
    return estimator.predict_proba(features)[:, 1], 0.5

def metric_row(name, truth, prediction, score):
    return {
        "Model": name,
        "Accuracy": accuracy_score(truth, prediction),
        "Precision (malignant)": precision_score(truth, prediction, zero_division=0),
        "Recall (malignant)": recall_score(truth, prediction, zero_division=0),
        "F1 (malignant)": f1_score(truth, prediction, zero_division=0),
        "ROC-AUC": roc_auc_score(truth, score),
    }

test_results = []
test_scores = {}
test_predictions = {}
for name, search in searches.items():
    estimator = search.best_estimator_
    score, default_threshold = positive_score(estimator, X_test)
    prediction = (score >= default_threshold).astype(int)
    test_scores[name] = score
    test_predictions[name] = prediction
    test_results.append(metric_row(name, y_test, prediction, score))

results_table = pd.DataFrame(test_results).sort_values("F1 (malignant)", ascending=False).reset_index(drop=True)
display(results_table.round(4))
"""),
    code(r"""
best_score = test_scores[best_name]
best_default_threshold = 0.0 if hasattr(best_estimator, "decision_function") else 0.5
best_default_prediction = test_predictions[best_name]
best_cm = confusion_matrix(y_test, best_default_prediction, labels=[0, 1])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay(best_cm, display_labels=["benign", "malignant"]).plot(
    ax=axes[0], cmap="Blues", colorbar=False, values_format="d"
)
axes[0].set_title(f"{best_name}: default threshold")

for name, search in searches.items():
    score = test_scores[name]
    fpr, tpr, _ = roc_curve(y_test, score)
    axes[1].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, score):.3f})")
axes[1].plot([0, 1], [0, 1], "k--", linewidth=1, label="chance")
axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (held-out test set)")
axes[1].legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "a1_test_confusion_roc.png", dpi=180, bbox_inches="tight")
plt.show()
"""),
    md(r"""
### Threshold study: malignant recall target

The default decision threshold for the best model is 0 for a decision function and 0.5 for probabilities. In general, lowering a binary classifier's threshold predicts more cases as malignant, so false negatives can fall while false positives can rise. We select the **highest** training out-of-fold score threshold reaching 0.98 malignant recall, a small safety margin above the assignment's required 0.95. This makes the smallest threshold change that meets the OOF target. We freeze it before test evaluation; if test recall is below 0.95, we report that honestly and do not tune on the test set.
"""),
    code(r"""
score_method = "decision_function" if hasattr(best_estimator, "decision_function") else "predict_proba"
oof_output = cross_val_predict(
    best_estimator, X_train, y_train, cv=cv, method=score_method, n_jobs=1
)
oof_score = oof_output[:, 1] if score_method == "predict_proba" else oof_output
default_threshold = 0.5 if score_method == "predict_proba" else 0.0
candidate_thresholds = np.unique(oof_score)
oof_recall_target = 0.98
eligible = []
for threshold in candidate_thresholds:
    oof_prediction = (oof_score >= threshold).astype(int)
    if recall_score(y_train, oof_prediction, zero_division=0) >= oof_recall_target:
        eligible.append(float(threshold))
if eligible:
    selected_threshold = max(eligible)
else:
    selected_threshold = float(np.min(oof_score) - np.finfo(float).eps)

threshold_prediction = (best_score >= selected_threshold).astype(int)
threshold_rows = [
    metric_row("Default threshold", y_test, best_default_prediction, best_score),
    metric_row("Recall-target threshold", y_test, threshold_prediction, best_score),
]
threshold_table = pd.DataFrame(threshold_rows)
display(threshold_table.round(4))

default_cm = confusion_matrix(y_test, best_default_prediction, labels=[0, 1])
adjusted_cm = confusion_matrix(y_test, threshold_prediction, labels=[0, 1])
default_tn, default_fp, default_fn, default_tp = default_cm.ravel()
adj_tn, adj_fp, adj_fn, adj_tp = adjusted_cm.ravel()
print(f"Training OOF selected threshold: {selected_threshold:.6g} (default={default_threshold:g}; OOF recall target={oof_recall_target:.2f})")
print(f"Test malignant recall at selected threshold: {recall_score(y_test, threshold_prediction):.4f}")
print(f"False negatives: {default_fn} -> {adj_fn} ({adj_fn-default_fn:+d}); false positives: {default_fp} -> {adj_fp} ({adj_fp-default_fp:+d})")
print(f"Precision change at selected threshold: {precision_score(y_test, threshold_prediction, zero_division=0)-precision_score(y_test, best_default_prediction, zero_division=0):+.4f}")

# Threshold trade-off is estimated on training out-of-fold scores only.
threshold_grid = np.unique(np.quantile(oof_score, np.linspace(0, 1, 301)))
oof_precision, oof_recall = [], []
for threshold in threshold_grid:
    pred = (oof_score >= threshold).astype(int)
    oof_precision.append(precision_score(y_train, pred, zero_division=0))
    oof_recall.append(recall_score(y_train, pred, zero_division=0))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(threshold_grid, oof_precision, label="OOF precision")
ax.plot(threshold_grid, oof_recall, label="OOF malignant recall")
ax.axvline(default_threshold, color="gray", linestyle="--", label="Default threshold")
ax.axvline(selected_threshold, color="black", linestyle=":", label=f"Selected OOF threshold={selected_threshold:.3f}")
ax.axhline(oof_recall_target, color="firebrick", linestyle="--", alpha=0.7, label="OOF recall target")
ax.set(xlabel="Decision threshold (OOF score)", ylabel="Training out-of-fold metric", ylim=(-0.02, 1.02),
       title="Threshold trade-off on training out-of-fold predictions")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIGURES / "a1_oof_threshold_tradeoff.png", dpi=180, bbox_inches="tight")
plt.show()
"""),
    md("### Feature importance and correlated-feature check\n\nFor model-independent interpretation, permutation importance is computed on the training split (so the held-out test set remains reserved for evaluation). Importance is predictive association, not a causal claim. Highly correlated features are identified using training-only correlations; for the compact-feature comparison we keep one representative from each group at |r| ≥ 0.95, refit the selected model with its chosen settings, and compare once on the same test set."),
    code(r"""
importance = permutation_importance(
    best_estimator, X_train, y_train, n_repeats=10, random_state=SEED,
    scoring="f1", n_jobs=1,
)
importance_table = pd.DataFrame({
    "feature": X.columns,
    "mean F1 decrease": importance.importances_mean,
    "sd": importance.importances_std,
}).sort_values("mean F1 decrease", ascending=False).reset_index(drop=True)
display(importance_table.head(12).round(4))
fig, ax = plt.subplots(figsize=(8, 5))
top_importance = importance_table.head(12).sort_values("mean F1 decrease")
ax.barh(top_importance["feature"], top_importance["mean F1 decrease"],
        xerr=top_importance["sd"], color="#4C78A8", capsize=2)
ax.set(xlabel="Decrease in training F1 after permutation", ylabel="Feature",
       title="Training-split permutation importance")
fig.tight_layout()
fig.savefig(FIGURES / "a1_feature_importance.png", dpi=180, bbox_inches="tight")
plt.show()

# Greedy representative selection from the training-only correlation matrix.
kept = []
for feature in X_train.columns:
    if not kept or all(abs(train_corr.loc[feature, prior]) < 0.95 for prior in kept):
        kept.append(feature)
dropped = [feature for feature in X_train.columns if feature not in kept]
reduced_estimator = searches[best_name].best_estimator_
reduced_estimator.fit(X_train[kept], y_train)
reduced_score, reduced_default = positive_score(reduced_estimator, X_test[kept])
reduced_pred = (reduced_score >= reduced_default).astype(int)
correlation_comparison = pd.DataFrame([
    metric_row("All 30 features", y_test, best_default_prediction, best_score),
    metric_row(f"Reduced ({len(kept)} features)", y_test, reduced_pred, reduced_score),
])
print(f"Retained {len(kept)} features; dropped {len(dropped)} at |training correlation| >= 0.95.")
print("Dropped examples:", dropped[:12])
display(correlation_comparison[["Model", "Accuracy", "F1 (malignant)", "ROC-AUC"]].round(4))
"""),
    code(r"""
print("Analysis answers")
print(f"1. {best_name} led on training-CV malignant F1 ({cv_table.loc[0, 'CV F1 mean']:.4f}); F1 balances precision and recall for the costly malignant-positive class. Accuracy alone is insufficient because it can hide missed malignant cases; the majority baseline is shown above and has zero malignant recall.")
print(f"2. Lowering the threshold from {default_threshold:g} to {selected_threshold:.6g} changed test FN {default_fn}->{adj_fn} and FP {default_fp}->{adj_fp}; malignant precision changed by {precision_score(y_test, threshold_prediction, zero_division=0)-precision_score(y_test, best_default_prediction, zero_division=0):+.4f}.")
print("3. Top training-split permutation features:", ", ".join(importance_table.head(5)["feature"].tolist()))
f1_change = correlation_comparison.loc[1, "F1 (malignant)"] - correlation_comparison.loc[0, "F1 (malignant)"]
auc_change = correlation_comparison.loc[1, "ROC-AUC"] - correlation_comparison.loc[0, "ROC-AUC"]
print(f"Removing highly correlated features changed test F1 by {f1_change:+.4f} and ROC-AUC by {auc_change:+.4f} on this split.")
"""),
    md(r"""
## 4. Conclusion

The executed tables report the selected models' held-out performance and the malignant-recall threshold trade-off. The training-only CV and threshold selection preserve the test set for final evaluation; correlated measurements are partly redundant, so the reduced-feature comparison shows whether that redundancy mattered for this split. The student should inspect the saved outputs and be ready to explain the model choices, false-negative trade-off, and limitations before submission.

## References

1. W. H. Wolberg, W. N. Street, and O. L. Mangasarian, “Breast Cancer Wisconsin (Diagnostic),” UCI Machine Learning Repository, dataset 17, https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic.
2. F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
3. Scikit-learn developers, “Breast cancer Wisconsin (diagnostic) dataset,” `sklearn.datasets.load_breast_cancer` documentation.

## AI Use Disclosure

OpenAI Codex assisted with the notebook structure, implementation, debugging, and explanatory text. The student must run the notebook, inspect its outputs, and verify the code and interpretations against the assignment and scikit-learn documentation. No metrics or model results are prewritten; all reported values in this notebook are generated by its execution.
"""),
]

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": sys.version.split()[0]},
}
target = Path(__file__).with_name("A1_notebook.ipynb")
nbf.write(notebook, target)
print(f"Wrote {target}")
