# Twitter Sentiment Analysis (Sentiment140)

Classify tweets as **positive** or **negative** using the Sentiment140 dataset.

- Dataset: https://www.kaggle.com/datasets/kazanova/sentiment140
- Reference tutorial: https://www.geeksforgeeks.org/python/twitter-sentiment-analysis-using-python/

## Repo structure

```
.
├── notebooks/
│   └── sentiment140_sentiment_analysis.ipynb
├── src/
│   └── train.py
├── data/
│   ├── raw/          # download dataset here (git-ignored by default)
│   └── processed/
├── reports/
│   └── figures/
├── DATA.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Add the dataset

Download the dataset from Kaggle and place the CSV in:

```
data/raw/
```

Typical filename: `training.1600000.processed.noemoticon.csv`

### Run

- Notebook: open `notebooks/sentiment140_sentiment_analysis.ipynb`
- CLI baseline:

```bash
python -m src.train --data "data/raw/training.1600000.processed.noemoticon.csv" --out_dir artifacts
```

## Portfolio write-up (problem → approach → result)

**Problem:** automatically detect sentiment from social media text to track customer perception at scale.

**Approach:** clean tweet text, convert to TF‑IDF features (uni/bi‑grams), train a Logistic Regression baseline, and evaluate with accuracy + precision/recall/F1.

**Result:** an end-to-end, reproducible baseline that can be extended with stronger models (Linear SVM / Transformers), better preprocessing (emoji + negation handling), and calibration for business thresholds.


---

## Credits & References

- **Dataset:** Sentiment140 on Kaggle  
  https://www.kaggle.com/datasets/kazanova/sentiment140

- **Tutorial reference:**  
  GeeksforGeeks — *Twitter Sentiment Analysis using Python*  
  https://www.geeksforgeeks.org/python/twitter-sentiment-analysis-using-python/

These resources informed the preprocessing steps, feature engineering approach, and baseline modelling workflow used in this project.
