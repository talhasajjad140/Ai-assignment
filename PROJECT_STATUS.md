# Project Status

## Phase 0 — Audit and setup
- Read `AGENTS.md` and both supplied PDFs (20-page assignment and 2-page report template).
- Confirmed task selection: A1, B3, C3. No implementation or experiment has started.
- Copied the supplied PDFs into `docs/`; originals remain at the workspace root.
- Created the task directory skeleton, `.gitignore`, `requirements.txt`, and this status file.
- Environment: Windows; Python 3.14.3 is installed. Assignment recommends Python 3.11.
- GitHub CLI is not installed. User supplied GitHub username `talhasajjad140` and repository `https://github.com/talhasajjad140/Ai-assignment.git`. Configured local author as `Talha Sajjad` / `talhasajjad140@gmail.com`; pushed Phase 0 commit `3b880e3` to `main`, which tracks `origin/main`. Push succeeded. Repository visibility is not verified from this environment.
- Student details confirmed: Talha Sajjad, roll number 70175964, section B.
- Last successful validation: A1 notebook executed top-to-bottom under Python 3.14.3 / scikit-learn 1.9.1 with all 9 code cells executed, no notebook errors, and 4 saved figures.

## Phase 1 — A1 Breast Cancer Diagnosis
- Implemented and executed `A1_Breast_Cancer/A1_notebook.ipynb` using `load_breast_cancer()`; no raw dataset downloaded.
- Confirmed 569 rows, 30 features, no feature nulls; remapped sklearn target to malignant=1, benign=0. Stratified seed-42 split: 455 train / 114 test.
- Tuned Logistic Regression, RBF SVM, and Random Forest using training-only stratified 5-fold CV; best mean CV F1 was RBF SVM 0.9730 (SD 0.0116).
- Held-out test for RBF SVM at default threshold: accuracy 0.9912, malignant precision 1.0000, recall 0.9762, F1 0.9880, ROC-AUC 0.9970.
- Training OOF threshold selected at recall target 0.98; held-out test recall remained 0.9762, with precision 0.9762 and FN 1→1 / FP 0→1 versus default. Threshold was not selected on test data.
- Removing six highly correlated features (24 retained) changed held-out F1 from 0.9880 to 0.9756 and ROC-AUC from 0.9970 to 0.9960.
- Saved EDA, correlation heat map, test confusion/ROC, and feature-importance figures in `A1_Breast_Cancer/figures/`.
- A1 report is deferred to Phase 4. Student review of code and interpretation remains necessary.

## Outstanding
- Python 3.11 environment is not installed; only Python 3.14.3 is available. Consider installing/configuring Python 3.11 before experiments to match the course environment.
- Confirm repository visibility is Private in GitHub settings; GitHub CLI is unavailable here.
- B3 and C3 implementation have not begun.
