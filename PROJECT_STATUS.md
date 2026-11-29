# Project Status

## Phase 0 — Audit and setup
- Read `AGENTS.md` and both supplied PDFs (20-page assignment and 2-page report template).
- Confirmed task selection: A1, B3, C3.
- Copied the supplied PDFs into `docs/`; originals remain at the workspace root.
- Created the task directory skeleton, `.gitignore`, `requirements.txt`, and this status file.
- Environment: Windows; Python 3.14.3 is installed. Assignment recommends Python 3.11.
- GitHub CLI is not installed. User supplied GitHub username `talhasajjad140` and repository `https://github.com/talhasajjad140/Ai-assignment.git`. Configured local author as `Talha Sajjad` / `talhasajjad140@gmail.com`; pushed Phase 0 commit `3b880e3` to `main`, which tracks `origin/main`. Push succeeded. Repository visibility is not verified from this environment.
- Student details confirmed: Talha Sajjad, roll number 70175964, section B.
- Latest full local notebook validation (Phase 5): A1, B3, and C3 each restarted and executed top-to-bottom under Python 3.14.3 with no notebook errors. A1/B3 results still match the report values. C3 ran its captions-only preparation and synthetic shape checks; image training correctly remained pending without the image archive and CUDA.

## Phase 1 — A1 Breast Cancer Diagnosis
- Implemented and executed `A1_Breast_Cancer/A1_notebook.ipynb` using `load_breast_cancer()`; no raw dataset downloaded.
- Confirmed 569 rows, 30 features, no feature nulls; remapped sklearn target to malignant=1, benign=0. Stratified seed-42 split: 455 train / 114 test.
- Tuned Logistic Regression, RBF SVM, and Random Forest using training-only stratified 5-fold CV; best mean CV F1 was RBF SVM 0.9730 (SD 0.0116).
- Held-out test for RBF SVM at default threshold: accuracy 0.9912, malignant precision 1.0000, recall 0.9762, F1 0.9880, ROC-AUC 0.9970.
- Training OOF threshold selected at recall target 0.98; held-out test recall remained 0.9762, with precision 0.9762 and FN 1→1 / FP 0→1 versus default. Threshold was not selected on test data.
- Removing six highly correlated features (24 retained) changed held-out F1 from 0.9880 to 0.9756 and ROC-AUC from 0.9970 to 0.9960.
- Saved EDA, correlation heat map, test confusion/ROC, and feature-importance figures in `A1_Breast_Cancer/figures/`.
- Phase 4 A1 report compiled as a two-column IEEE conference-style PDF; main content is on pages 1–2 and AI disclosure/references are on page 3. Editable LaTeX source is in `A1_Breast_Cancer/report/source/`. Student review of code and interpretation remains necessary.

## Phase 2 — B3 Clothing Reviews
- Downloaded the official Kaggle public dataset archive to a temporary location and extracted the CSV into the ignored `B3_Clothing_Reviews/data/raw/` directory. Raw data is not staged for Git.
- Executed `B3_Clothing_Reviews/B3_notebook.ipynb` top-to-bottom: all 7 code cells completed with no notebook errors; 3 figures were saved.
- Cleaned 23,486 source rows by removing 845 blank-review rows; retained 22,641. Joined review title and text. Stratified seed-42 split: 15,848 train / 3,396 validation / 3,397 test.
- Excluded `Recommended IND`, clothing IDs, and row index from model inputs. Training-only preprocessing produced 12,000 TF-IDF terms plus structured features.
- Validation macro-F1 selected balanced Logistic Regression (C=1.0), 0.4914. Validation comparison showed balanced weighting improved macro-F1 over no weighting for each model family.
- Test-set comparison now evaluates one configuration selected by validation macro-F1 from each model family: Logistic Regression (accuracy 0.6350, macro-F1 0.4935, weighted-F1 0.6459, ordinal MAE 0.4513), Linear SVM (0.6459, 0.4643, 0.6419, 0.4475), and Random Forest (0.5820, 0.4299, 0.5892, 0.5690). The notebook was rerun with all 7 cells successful and no errors. Per-class recall and the 5×5 confusion matrix are for the validation-selected overall model.
- Test ablation macro-F1: structured 0.2023, text 0.4919, combined 0.4935; combining structured features increased macro-F1 by 0.0017 over text-only on this split.
- Three-class test: accuracy 0.8154, macro-F1 0.6512, weighted-F1 0.8294; negative/neutral/positive recalls were 0.6085 / 0.5590 / 0.8850. This uses different labels than the five-class task.
- Printed three sanitized test errors with plausible, non-causal explanations. Phase 4 B3 report compiled as a two-column IEEE conference-style PDF; main content is on pages 1–2 and AI disclosure/references are on page 3. Editable LaTeX source is in `B3_Clothing_Reviews/report/source/`. Student review of code, error explanations, and examples remains necessary.

## Phase 3 — C3 Image Captioning (GPU run pending)
- Checked local hardware: PyTorch 2.12.0+cpu, no CUDA/GPU. Did not download the 1.12 GB image archive or claim local training.
- Downloaded only the official Kaggle `captions.txt` archive to local ignored data for preparation validation; images are not present locally and raw captions are ignored by Git.
- Executed C3 notebook preparation cells successfully: verified 8,091 image IDs, 40,455 captions, exactly five captions per image; generated disjoint 6,000/1,000/1,091 image-level splits (seed 42).
- Training-only vocabulary: 7,469 lexical tokens before minimum frequency 5; 2,553 after threshold (2,557 including four special tokens). Maximum sequence length is 39 including start/end.
- Defined frozen ImageNet ResNet-50 feature caching, merge LSTM, spatial-attention LSTM, early stopping/checkpointing, greedy/beam decoding, corpus BLEU, diversity, and six-image error examples. Both decoder forward shapes passed a synthetic tensor sanity check.
- Local notebook run executed all 7 code cells with no errors and saved the caption-length figure. The training cell correctly reports training pending because the image directory is absent and no CUDA device is available.
- **Phase 3 is not complete until the full Colab GPU run produces actual losses, training times, BLEU scores, diversity values, and six image examples.**

## Phase 4 — Reports (partial; C3 pending)
- Generated A1 and B3 report PDFs and retained editable LaTeX sources. Both use IEEE conference two-column A4 layout, include tables and figures, and place the main report on the first two pages with AI disclosure and references on page 3.
- Compiled both PDFs with Tectonic and checked extracted page text and page counts. C3 report is pending actual GPU-run outputs; no placeholder results were written.
- Updated `AI_DISCLOSURE.md` and included task-specific disclosure text in A1/B3 PDFs. The student still needs to independently review the content.

## Phase 5 — Final QA (partial)
- Restarted and executed all three notebooks from top to bottom. A1 used the built-in sklearn dataset; B3 used its local ignored CSV; C3 used the local captions-only file. All code cells have saved outputs and none ended in an exception.
- Rechecked report page counts and section placement. A1 and B3 remain three pages each, with main content on pages 1–2 and disclosure/references on page 3. Their reported result values match the latest notebook outputs.
- Checked required task folders, dataset instructions, report sources/PDFs for A1/B3, and figure artifacts. Confirmed the local B3 CSV and C3 captions are ignored and not tracked.
- Updated the root README with working relative links, dataset sources/instructions, setup steps, AI disclosure, and actual completion limitations. Added the Kaggle CLI to direct dependencies because the C3 data instructions use it.
- Phase 5 remains incomplete: C3 GPU results and report are unavailable; student review is outstanding; the existing history does not yet satisfy five meaningful commits per task.

## Outstanding
- Run C3 in Google Colab with a GPU and the complete Flickr8k image archive; then bring the executed notebook and generated results back into the repository.
- Python 3.11 environment is not installed; only Python 3.14.3 is available. The three notebooks were rerun successfully with this environment, but Python 3.11 remains preferable to match the course recommendation.
- Confirm repository visibility is Private in GitHub settings; GitHub CLI is unavailable here.
- C3 Colab GPU training and its report remain outstanding. Student content review and the required five meaningful commits per task remain outstanding.
