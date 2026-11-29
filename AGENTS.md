# AI-101 Machine Learning Assignment — Codex Project Instructions

> **Read this file and BOTH supplied PDFs before writing code.**
>
> The PDFs are the authoritative source:
> - `docs/Assignment_ML_Three_Data_Modalities.pdf`
> - `docs/Report_Template_Two_Column.pdf`
>
> If this file conflicts with either PDF, follow the PDF and explain the conflict to the user before proceeding. Do not silently ignore assignment requirements.

## 1. Your role and overall objective

Act as a careful ML engineering assistant working inside this VS Code repository. Build a reproducible, well-organised implementation of the University of Lahore AI-101 Fall 2026 assignment.

The graded task selection for this project is:

| Pool | Task | Title | Dataset |
|---|---|---|---|
| A — Numerical | **A1** | Breast Cancer Diagnosis | Wisconsin Diagnostic Breast Cancer |
| B — Mixed (numerical + text) | **B3** | Predicting Star Ratings of E-Commerce Clothing Reviews | Women's E-Commerce Clothing Reviews |
| C — Sequence-to-sequence | **C3** | Image Captioning with a CNN Encoder and an LSTM Decoder | Flickr8k |

Complete these three tasks only. Do not attempt the six bonus tasks unless the user explicitly asks.

The assignment is due **Monday, 30 November 2026**. Work efficiently, but never fabricate results or claim an experiment ran if it did not.

## 2. Mandatory working rules

1. **Inspect both PDFs first.** Extract and follow the exact task instructions, report requirements, rubric, dataset notes, and submission checklist.
2. Work in clearly separated phases. Finish and validate one phase before moving to the next. At each phase boundary, summarise what changed, what ran successfully, what remains, and any decision needed from the user.
3. Do not stop after creating skeleton files. Implement, run, debug, and validate the actual project.
4. Do not invent metrics, figures, dataset counts, citations, hyperparameters, training times, or model outputs. Every reported number must come from executed code.
5. Do not copy public Kaggle/GitHub notebooks wholesale. Write original code. Cite any adapted code snippets and external sources where used.
6. The student must be able to explain the work in a viva. Add concise Markdown explanations to notebooks and avoid unnecessarily complex code.
7. Fix random seeds and document them. Prevent data leakage: fit all preprocessing, scalers, encoders, vectorisers and vocabularies on training data only.
8. Keep raw datasets, credentials, API tokens, large model weights, caches and virtual environments out of Git.
9. If compute is insufficient locally, configure the project so the heavy C3 training can run in Google Colab. Do not pretend a local run completed if it did not.
10. Never overwrite or delete user files without checking first.

## 3. First actions: inspect, confirm, prepare

Before coding:

- Inspect the repository and available Python environment.
- Read both PDFs in `docs/`, including the exact requirements for A1, B3 and C3.
- Check whether the user has already created a GitHub repository or authenticated GitHub CLI.
- Ask only for information that is genuinely missing. The expected user details are:
  - Student full name
  - Roll number
  - Section
  - GitHub username
  - Git commit email address
  - Existing GitHub repository URL, if one already exists
- Do not put private credentials, passwords, personal access tokens, or recovery codes in this file or ask the user to paste them into chat. GitHub authentication must happen through the GitHub CLI/browser sign-in or VS Code's GitHub sign-in flow.

Create a short `PROJECT_STATUS.md` and keep it updated with completed phases, blockers, environment, and last successful validation.

## 4. Required repository structure

Use this structure (adjust only if the PDFs require a specific naming convention):

```text
AI101-ML-Assignment/
├── AGENTS.md
├── README.md
├── PROJECT_STATUS.md
├── AI_DISCLOSURE.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── Assignment_ML_Three_Data_Modalities.pdf
│   └── Report_Template_Two_Column.pdf
├── A1_Breast_Cancer/
│   ├── A1_notebook.ipynb
│   ├── data/
│   │   └── README.md
│   ├── figures/
│   └── report/
│       ├── <RollNo>_A1_Report.pdf
│       └── source/
├── B3_Clothing_Reviews/
│   ├── B3_notebook.ipynb
│   ├── data/
│   │   └── README.md
│   ├── figures/
│   └── report/
│       ├── <RollNo>_B3_Report.pdf
│       └── source/
└── C3_Image_Captioning/
    ├── C3_notebook.ipynb
    ├── data/
    │   └── README.md
    ├── figures/
    └── report/
        ├── <RollNo>_C3_Report.pdf
        └── source/
```

Each task folder must contain one executed notebook with saved outputs, a `figures/` folder, a `data/README.md` explaining how to obtain the dataset, and a report PDF.

## 5. Task A1 — Breast Cancer Diagnosis

Dataset: Wisconsin Diagnostic Breast Cancer. Use `sklearn.datasets.load_breast_cancer()` or the UCI dataset specified in the assignment. Confirm target encoding and explicitly make **malignant the positive class** for precision, recall and F1.

Follow the A1 section of the assignment PDF exactly. At minimum, implement and document:

- Dataset inspection, class counts and class balance.
- Exploratory analysis and feature distributions/correlations.
- A reproducible train/test split as specified in the PDF.
- Appropriate preprocessing in a leakage-safe pipeline.
- At least three suitable classification models, including a simple baseline and non-linear model. Use the exact model requirements in the PDF.
- Tune at least two models using the required 5-fold stratified cross-validation on training data only.
- Evaluate final models once on the held-out test set.
- Required metrics: accuracy, precision, recall, F1 (malignant as positive), ROC-AUC; confusion matrix and ROC curve; CV mean ± standard deviation.
- Threshold study for the best model: adjust the decision threshold until malignant recall is at least 0.95, then report the precision cost and the change in false negatives/false positives.
- Feature importance or coefficients. Discuss whether dropping highly correlated features changes performance.
- Answer every A1 analysis question in the assignment PDF.

Do not select a threshold using the test set. Use validation/CV evidence as appropriate and preserve the untouched test set for final evaluation.

## 6. Task B3 — Clothing Review Star Ratings

Dataset: Women's E-Commerce Clothing Reviews, Kaggle dataset `nicapotato/womens-ecommerce-clothing-reviews`.

Follow the B3 section of the assignment PDF exactly:

- Drop rows with empty review text and merge review title and text.
- EDA: rating distribution, review length per rating, age distribution, and ratings by department.
- Features:
  - TF-IDF text features.
  - Numeric `Age`, `log(1 + Positive Feedback Count)`, and review length.
  - One-hot encoded `Division`, `Department`, and `Class`.
- **Never use `Recommended IND` as an input feature.** Explain this leakage rule in the notebook and report.
- Use a stratified 70/15/15 train/validation/test split with a fixed seed.
- Train at least three models: multinomial Logistic Regression, Linear SVM, and Random Forest or LightGBM.
- Compare class weighting and no class weighting as required.
- Mandatory ablation using the same test set: structured-only, text-only, and combined features.
- Re-frame the target into three classes: negative (1–2), neutral (3), positive (4–5). Train the best model on this version and compare.
- Report accuracy, macro-F1, weighted-F1, per-class recall, 5×5 confusion matrix, ordinal MAE, and ablation results.
- Show and explain three misclassified reviews (remove or mask any personally identifying information if present).
- Answer every B3 analysis question in the assignment PDF.

Use `Pipeline` / `ColumnTransformer` or an equivalent leakage-safe design. All transformations must be fitted on training data only. Tune using validation data or training-only cross-validation; do not use the test set to choose a model or threshold.

## 7. Task C3 — Flickr8k Image Captioning

Dataset: Flickr8k, Kaggle dataset `adityajn105/flickr8k`.

This task is compute-heavy. Use Google Colab with GPU if the local machine is not suitable. Make the notebook runnable in Colab and document the exact steps for obtaining the dataset. Do not commit the dataset or large model weights.

Follow the C3 section of the assignment PDF exactly:

- Dataset has 8,091 images and five captions per image. Use the prescribed split of 6,000 / 1,000 / 1,091 **by image**. All five captions belonging to an image must remain in the same split. Prevent image leakage.
- Statistics and preprocessing:
  - Caption-length distribution.
  - Vocabulary size before and after a minimum-frequency threshold (e.g. 5).
  - Most frequent words.
  - Lowercase and strip punctuation; add `<start>` and `<end>` tokens.
- Use a frozen ImageNet-pretrained CNN encoder (ResNet-50, InceptionV3 or EfficientNet-B0). Cache extracted features to avoid repeated extraction.
- Model 1 must implement the required merge architecture: image feature → dense layer; caption prefix → embedding → LSTM; combine and predict over the vocabulary.
- Model 2 must implement one allowed variation from the PDF: a different CNN backbone, attention over spatial feature maps, or pretrained GloVe embeddings. State clearly which variation is implemented.
- Compare greedy decoding with beam search for k=3 and k=5.
- Report corpus BLEU-1 through BLEU-4 against all five references on test images for both models and decoding methods; loss curves; distinct-word count; and six examples (three good and three poor) with images.
- BLIP zero-shot comparison is optional. Do not spend time on it unless all mandatory requirements are complete.
- Answer all C3 analysis questions: beam search and generic captions, repetitive/safe outputs and distinct-word count, and common errors such as counting, colours, actions and biased assumptions.

Use a consistent tokenizer/vocabulary and clearly document special tokens, padding, unknown-token handling, maximum caption length, architecture, optimizer, learning rate, batch size, epochs and early stopping. Record hardware and actual training time. If training is interrupted or limited, report it honestly.

## 8. Common notebook and reproducibility requirements

- Use Python 3.11 where possible and list every direct dependency in `requirements.txt`.
- Use NumPy, pandas, scikit-learn, matplotlib/seaborn and PyTorch/Torchvision as needed.
- Fix and report random seeds for Python, NumPy, scikit-learn and PyTorch.
- Each notebook must run from top to bottom and save outputs.
- Use clear Markdown headings that align with the report sections.
- Include dataset download instructions in each task's `data/README.md`; do not commit raw datasets.
- Save all plots used in reports into the matching `figures/` directory.
- Add sanity checks for shapes, nulls, label mappings, split disjointness, and model outputs.
- Save fitted models only if useful and small enough; do not commit large binary artifacts.
- Use clear paths that work both locally and in Colab where relevant.

## 9. Reports — strict format

Use the supplied report template PDF as the visual/layout reference and the assignment PDF as the authoritative report specification.

Create one report per task. Each report must be:

- A4, double-column, 10-point font, IEEE conference style.
- At most two pages of main content. The AI Use Disclosure and References may spill onto a third page; nothing else may.
- Header must include task ID/title, student name, roll number, section and GitHub repository link.
- Include at least one table and one figure, with labelled axes and readable captions.
- Filename: `<RollNo>_<TaskID>_Report.pdf`.

Mandatory sections in this exact order:

1. Introduction
2. Problem Statement
3. Dataset Used
4. Dataset Statistics
5. Methodology
   - 5.1 Learning Setting
   - 5.2 Data Split Approach
   - 5.3 Parameter Settings
6. Results and Analysis
7. Conclusion (2–3 sentences)
8. AI Use Disclosure
9. References

Every number in a report must match the executed notebook output. Include the actual hyperparameter search ranges and selected settings. Do not invent citations, results or claims. If the provided PDF template source file is not present, reproduce its required two-column design using a reliable LaTeX/IEEE template and retain editable source files in each `report/source/` directory.

## 10. AI use disclosure and academic integrity

The assignment permits AI assistance but requires disclosure. Create `AI_DISCLOSURE.md` and include the same accurate disclosure in each report. State the actual tools used and what they helped with (for example, coding assistance, debugging, explanations, report wording). List the notebook cells/report sections that were AI-assisted and how the student verified them.

Do not claim that no AI was used. Do not write that the student personally performed an experiment unless the notebook shows it was run and the student has checked it. The student remains responsible for understanding and verifying the work.

## 11. Git and GitHub — automatic commits and pushes

The user wants the project committed and pushed to GitHub as work progresses. Automate Git operations where authentication and repository setup permit.

### Git identity and authentication

- Ask the user for their GitHub commit email address and preferred Git author name. Use these only for Git commit attribution:
  - `git config user.name "<provided name>"`
  - `git config user.email "<provided email>"`
- **An email address alone does not authenticate GitHub.** Check `gh auth status` and/or the VS Code GitHub sign-in state. If not authenticated, guide the user through `gh auth login` (browser-based) or VS Code's GitHub sign-in. Never ask for a password, PAT, OAuth token, or recovery code in chat or store credentials in the repository.
- If `gh` is unavailable, use the user's existing GitHub repository URL and the normal VS Code/Git credential manager flow. Do not claim a push succeeded until `git push` returns success.

### Repository creation and visibility

- If the user has an existing repository, use it after confirming the URL and remote.
- If no repository exists and GitHub CLI is authenticated, create `AI101-ML-Assignment-<RollNo>` as a **private** repository and add it as `origin`. If a repository must be created through the browser, provide the exact steps and then continue once the user supplies its URL.
- Keep the repository **private while work is in progress**, as required by the assignment. Do not switch it to public without the user's explicit final confirmation. At submission time, remind the user that the assignment requires the repository to be public and the link to open in an incognito window.
- Do not publish personal details beyond what the assignment requires.

### Commit and push policy

- Commit and push meaningful, working milestones automatically after each completed phase/task, provided GitHub authentication is active.
- The assignment requires at least **five meaningful commits per task**. Create separate commits for real milestones (for example: dataset loading/EDA, preprocessing/split, baseline/models, tuning/evaluation, report/results). Never manufacture empty commits or split trivial changes solely to inflate the count.
- Use clear commit messages, e.g. `A1: add EDA and dataset statistics`.
- Before each push, inspect `git status` and `git diff --stat`; never stage secrets, datasets, caches, virtual environments, model weights or unrelated user files.
- Push to the configured branch (normally `main`) after each meaningful milestone. If a push fails, explain the exact error and do not claim success.
- Before final submission, create the annotated tag:
  - `git tag -a submission -m "Final submission - AI101 ML Assignment"`
  - `git push origin submission`
- Do not create or push the final submission tag until the user confirms the work is ready.
- After final push, verify the remote URL, branch, latest commit and tag. Provide the repository URL and a checklist of any remaining user actions.

## 12. Suggested phases and execution order

Follow this phase order. Do not start the next phase until the current phase is validated. If the user has asked for a specific phase, follow that request.

### Phase 0 — Audit and setup
- Read both PDFs.
- Confirm task selection A1/B3/C3 and collect missing GitHub/student details.
- Inspect environment, create structure, `.gitignore`, requirements and status file.
- Configure Git identity; verify GitHub authentication and remote.
- Create a private GitHub repository if needed and authorized by the user.

### Phase 1 — A1 implementation
- Complete A1 notebook, required EDA, preprocessing, models, CV tuning, threshold study, metrics and analysis.
- Execute notebook end-to-end and verify figures/results.
- Commit and push meaningful milestones.

### Phase 2 — B3 implementation
- Download/load dataset, clean, EDA, leakage-safe features, 70/15/15 split, models, class-weight comparison, ablation and 3-class reframing.
- Execute notebook end-to-end and verify required metrics/figures/examples.
- Commit and push meaningful milestones.

### Phase 3 — C3 implementation
- Prepare Colab-ready notebook and dataset instructions.
- Implement image-level split, caption preprocessing, CNN feature extraction/cache, merge model, second allowed variation, decoding and BLEU evaluation.
- Run on GPU where possible. Record real training time and hardware.
- Save required loss curves and six illustrated test examples.
- Commit and push source/notebook/figures only; exclude dataset and large weights.

### Phase 4 — Reports
- Generate three two-column PDFs from actual notebook outputs.
- Check each PDF page count, formatting, section order, tables, figures, AI disclosure and references.
- Ensure no report contains invented or stale metrics.
- Commit and push reports and editable source.

### Phase 5 — Final QA
- Restart and run each notebook from top to bottom where compute permits.
- Check every required deliverable against the assignment's final checklist.
- Check README, AI_DISCLOSURE, requirements, data instructions, figure links and PDF filenames.
- Confirm at least five meaningful commits per task.
- Update `PROJECT_STATUS.md` and README with actual completion status.

### Phase 6 — Submission
- Ask the user before changing repository visibility to public or creating the final submission tag.
- After approval, make it public, verify it opens in an incognito/private browser window, create and push the `submission` tag, and provide the repository URL.
- Remind the user to send the repository link, roll number, name, section and task IDs (A1, B3, C3) to the Class Representative and confirm their entry.

## 13. Final README requirements

The root `README.md` must include:

- Assignment/course title.
- Student name, roll number and section (use placeholders until provided).
- Graded task IDs: A1, B3 and C3.
- A table linking each task's notebook and report PDF.
- Dataset source links and download instructions.
- Environment/setup instructions and how to run each notebook.
- Hardware/Colab notes for C3.
- AI disclosure reference.
- Repository status and any known limitations, stated honestly.

## 14. Definition of done

The project is not complete until:

- All three selected task notebooks exist and have been executed with outputs saved.
- All required models, metrics, comparisons, ablations/threshold analyses and task-specific questions are addressed.
- Every task has figures, data instructions and a correctly formatted report PDF.
- All report numbers match notebook outputs.
- AI disclosure is accurate and present in the repository and reports.
- README and requirements are complete.
- At least five meaningful commits exist for each task.
- Changes have been pushed successfully to the private GitHub repository.
- The user has reviewed and approved final publication and submission tagging.

**Start with Phase 0 only. Read both PDFs, inspect the repository, and report the setup findings and any missing information before implementing Phase 1.**
