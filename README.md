# AI-101 Machine Learning Assignment — Fall 2026

**Student:** Talha Sajjad  
**Roll number:** 70175964  
**Section:** B  
**Graded tasks:** A1, B3, C3

## Task deliverables

| Task | Notebook | Report |
|---|---|---|
| A1 — Breast Cancer Diagnosis | [A1 notebook](A1_Breast_Cancer/A1_notebook.ipynb) | [A1 report PDF](A1_Breast_Cancer/report/70175964_A1_Report.pdf) |
| B3 — Clothing Review Star Ratings | [B3 notebook](B3_Clothing_Reviews/B3_notebook.ipynb) | [B3 report PDF](B3_Clothing_Reviews/report/70175964_B3_Report.pdf) |
| C3 — Flickr8k Image Captioning | [C3 executed notebook](C3_Image_Captioning/C3_notebook.ipynb) | [C3 report PDF](C3_Image_Captioning/report/70175964_C3_Report.pdf) |

Each report has editable LaTeX source in its task's `report/source/` directory. A1 and B3 were executed locally. C3 includes a Colab-exported notebook with saved T4 training and test-evaluation outputs; the local machine did not rerun GPU training. Most code cells in that export lack execution-count metadata, so retain the original Colab run for provenance.

## Datasets

- **A1:** [Wisconsin Diagnostic Breast Cancer](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), loaded through `sklearn.datasets.load_breast_cancer()` by default. See [A1 data instructions](A1_Breast_Cancer/data/README.md).
- **B3:** [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews). Download the CSV as described in [B3 data instructions](B3_Clothing_Reviews/data/README.md).
- **C3:** [Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k). Download the images and captions as described in [C3 data instructions](C3_Image_Captioning/data/README.md).

Raw data, credentials, feature caches, and trained weights are excluded from Git. Never add Kaggle credentials or tokens to the repository.

## Environment and running notebooks

Python 3.11 is recommended by the assignment. Install the listed direct dependencies with:

```bash
python -m pip install -r requirements.txt
```

Open each notebook in Jupyter and run cells from top to bottom. A1 and B3 use locally available datasets documented above. C3 is compute-heavy: use Google Colab with a T4 GPU, follow the setup steps at the start of the C3 notebook, and keep data, feature caches, and checkpoints in Colab or Drive storage. Training hardware, time, losses, BLEU scores, and examples must come from the actual run.

## AI assistance and project status

AI assistance is documented in [AI_DISCLOSURE.md](AI_DISCLOSURE.md) and in each completed report. The student must review the code, outputs, figures, report values, and explanations before submission.

All three reports are complete. Final QA and five commits touching each task path are complete. The repository is public and the annotated `submission` tag is published. The student should review all notebook outputs, examples, and report explanations. The C3 Colab export preserves outputs but is missing most execution-count metadata, and GPU training was not repeated locally. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for execution details and remaining actions. The GitHub repository is `https://github.com/talhasajjad140/Ai-assignment`.
