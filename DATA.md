# Data

This project uses the **Sentiment140** dataset from Kaggle.

- Source: https://www.kaggle.com/datasets/kazanova/sentiment140

## How to get the data

1. Download the dataset from Kaggle.
2. Place the raw file(s) into:

```
data/raw/
```

Typical filename from Kaggle is `training.1600000.processed.noemoticon.csv`.

> `data/raw/` is git-ignored by default to avoid accidentally committing datasets with unclear redistribution rights.
> If you confirm you are allowed to commit the dataset, remove the `data/raw/*` rule from `.gitignore`.
