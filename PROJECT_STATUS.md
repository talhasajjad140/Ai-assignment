# Project Status

## Phase 0 — Audit and setup
- Read `AGENTS.md` and both supplied PDFs (20-page assignment and 2-page report template).
- Confirmed task selection: A1, B3, C3.
- Copied the supplied PDFs into `docs/`; originals remain at the workspace root.
- Created the task directory skeleton, `.gitignore`, `requirements.txt`, and this status file.
- Environment: Windows; Python 3.14.3 is installed. Assignment recommends Python 3.11.
- GitHub CLI is not installed. User supplied GitHub username `talhasajjad140` and repository `https://github.com/talhasajjad140/Ai-assignment.git`. Configured local author as `Talha Sajjad` / `talhasajjad140@gmail.com`; pushed Phase 0 commit `3b880e3` to `main`, which tracks `origin/main`. Push succeeded. Repository visibility is not verified from this environment.
- Student details confirmed: Talha Sajjad, roll number 70175964, section B.
- Latest validation: A1 and B3 ran top-to-bottom locally under Python 3.14.3 with no notebook errors, and their results still match their reports. The user supplied a Colab-exported C3 notebook with saved T4 training/evaluation outputs; it was inspected but not replayed locally because the image archive and CUDA are unavailable here.

## Phase 1 — A1 Breast Cancer Diagnosis
- Implemented and executed `A1_Breast_Cancer/A1_notebook.ipynb` using `load_breast_cancer()`; no raw dataset downloaded.
- Confirmed 569 rows, 30 features, no feature nulls; remapped sklearn target to malignant=1, benign=0. Stratified seed-42 split: 455 train / 114 test.
- Tuned Logistic Regression, RBF SVM, and Random Forest using training-only stratified 5-fold CV; best mean CV F1 was RBF SVM 0.9730 (SD 0.0116).
- Held-out test for RBF SVM at default threshold: accuracy 0.9912, malignant precision 1.0000, recall 0.9762, F1 0.9880, ROC-AUC 0.9970.
- Training OOF threshold selected at recall target 0.98; held-out test recall remained 0.9762, with precision 0.9762 and FN 1→1 / FP 0→1 versus default. Threshold was not selected on test data.
- Added a precision/recall threshold trade-off curve using training out-of-fold scores only; the selected operating threshold is -0.291395. Saved as `A1_Breast_Cancer/figures/a1_oof_threshold_tradeoff.png` and shown with corrected 1-based score-threshold context.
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

## Phase 3 — C3 Image Captioning (Colab run outputs supplied)
- Checked local hardware: PyTorch 2.12.0+cpu, no CUDA/GPU. Did not download the 1.12 GB image archive or claim local training.
- Downloaded only the official Kaggle `captions.txt` archive to local ignored data for preparation validation; images are not present locally and raw captions are ignored by Git.
- Executed C3 notebook preparation cells successfully: verified 8,091 image IDs, 40,455 captions, exactly five captions per image; generated disjoint 6,000/1,000/1,091 image-level splits (seed 42).
- Training-only vocabulary: 7,469 lexical tokens before minimum frequency 5; 2,553 after threshold (2,557 including four special tokens). Maximum sequence length is 39 including start/end.
- Defined frozen ImageNet ResNet-50 feature caching, merge LSTM, spatial-attention LSTM, early stopping/checkpointing, greedy/beam decoding, corpus BLEU, diversity, and six-image error examples. Both decoder forward shapes passed a synthetic tensor sanity check.
- Local notebook run executed all 7 code cells with no errors and saved the caption-length figure. The training cell correctly reports training pending because the image directory is absent and no CUDA device is available.
- User supplied the Colab-exported notebook at `C3_Image_Captioning/C3_notebook.ipynb`. Saved outputs report a T4 runtime, Python 3.13.16, PyTorch 2.14.1+cu130, 8,091 aligned images, a 61.5-second feature-cache run, both training histories/times, BLEU-1 through BLEU-4 for six decoder combinations, distinct-word counts, and six image examples. No error output blocks are present. Most code cells have `execution_count=null`; this workspace did not independently repeat the GPU run, and the optional downloaded `output_results.zip` was not supplied.
- The local preparation notebook was replaced with the Colab-exported notebook after confirming that its main model/training/evaluation code matches the prepared pipeline. The loss plot was corrected to label epochs 1-based and regenerated from the notebook's saved loss logs. A report-ready six-example montage and caption-length plot were saved under `C3_Image_Captioning/figures/`; the original Colab montage remains embedded in the notebook.

## Phase 4 — Reports
- Generated all three report PDFs and retained editable LaTeX sources. All use IEEE conference two-column A4 layout, include tables and figures, and place main content on pages 1–2 with AI disclosure/references on page 3.
- Compiled the C3 report from the uploaded notebook outputs and checked BLEU, training time, selected epochs, and loss values against those outputs. No C3 metrics were inferred or supplied from memory.
- Updated `AI_DISCLOSURE.md` and included task-specific disclosure text in all three PDFs. Student review of code, run provenance, figures, interpretations, and reports remains necessary.

## Phase 5 — Final QA (complete with documented limits)
- Restarted and executed A1 and B3 top-to-bottom locally without errors; their report values match current saved notebook outputs. Reviewed all saved C3 Colab outputs and matched report metrics/settings to source cells; did not rerun GPU training locally.
- Rechecked report page counts and section placement. A1, B3, and C3 are three pages each, with main content on pages 1–2 and disclosure/references on page 3. C3 PDF values match the uploaded notebook's saved output text.
- Checked task folders, data instructions, report sources/PDFs, and figure artifacts. Confirmed local B3 data and C3 captions are ignored and not tracked.
- Updated the root README with links to all three notebooks/reports, dataset sources/instructions, setup steps, and current limitations. Added Kaggle CLI to direct dependencies because C3 download instructions use it.
- Verified at least five commits touch each task path: A1 (5), B3 (5), and C3 (5), including setup, implementation, validation, and report/output milestones.
- C3's Colab-exported notebook lacks most `execution_count` metadata and the downloaded `output_results.zip` was not retained. Its inline outputs, runtime metadata, saved epoch logs, metrics, and figures were reviewed against the source code; local GPU replay was unavailable. This provenance limitation is disclosed in the README and AI disclosure.

## Phase 6 — Submission
- The user explicitly approved public submission and the `submission` tag.
- The repository was already public when checked; GitHub's unauthenticated API reported `private=false`, and an unauthenticated GET of the repository page returned HTTP 200. No visibility change was made.
- The annotated `submission` tag was pushed to `origin` at the final `main` revision. The tag message is `Final submission - AI101 ML Assignment`.
- The remote is `https://github.com/talhasajjad140/Ai-assignment.git`; `main` is the submission branch. Confirm the rendered repository page in an incognito/private browser window before sharing it.

## Outstanding
- The student should inspect and understand all notebook outputs, figures, examples, and report explanations before submission.
- Preserve the original Colab session/output archive if available for run provenance; C3 is not locally reproducible without the Flickr8k images and GPU, and most code cells in the exported notebook have no execution-count metadata.
- Python 3.11 is not installed; local A1/B3 runs used Python 3.14.3, while the submitted Colab output records Python 3.13.16.
- Send the repository link, name, roll number, section, and task IDs A1/B3/C3 to the Class Representative and confirm the entry.
