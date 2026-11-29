# C3 dataset

Source: Kaggle, [Flickr8k by adityajn105](https://www.kaggle.com/datasets/adityajn105/flickr8k). The dataset page lists the `Images/` folder and `captions.txt` with 8,091 images and five captions per image. The page lists CC0: Public Domain.

## Download

The full archive is about 1.12 GB. In a Kaggle Notebook, attach this dataset with **Add Input**. For local use or Google Colab, install Kaggle CLI and authenticate through Kaggle's normal browser/API setup. In Colab, the notebook supports Colab Secrets named `KAGGLE_USERNAME` and `KAGGLE_KEY`; do not paste credentials into the notebook or commit them.

```bash
kaggle datasets download -d adityajn105/flickr8k -p data/raw --unzip
```

Expected files are `data/raw/Images/` and `data/raw/captions.txt`. The notebook also searches Kaggle Notebook input and Colab dataset paths. It checks for exactly five captions per image and creates the required 6,000/1,000/1,091 split by image. Do not commit raw images, captions, feature caches, checkpoints, or model weights; Git ignores these artifacts.
