# B3 dataset

Source: Kaggle, [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews). The dataset is anonymized and listed as CC0: Public Domain. It contains 23,486 rows and 10 substantive columns; the downloadable CSV also has an extra unnamed index column that the notebook drops.

## Download

On Windows PowerShell, download the public archive into this folder and extract it under `raw/`:

```powershell
Invoke-WebRequest -Uri 'https://www.kaggle.com/api/v1/datasets/download/nicapotato/womens-ecommerce-clothing-reviews' -OutFile 'b3.zip'
New-Item -ItemType Directory -Force raw | Out-Null
Expand-Archive -LiteralPath b3.zip -DestinationPath raw -Force
```

Alternatively, use the Kaggle dataset page's Download button and place `Womens Clothing E-Commerce Reviews.csv` in `data/raw/`. The notebook also accepts the CSV directly in `data/`. Do not commit the CSV or archive; raw data is ignored by Git.
