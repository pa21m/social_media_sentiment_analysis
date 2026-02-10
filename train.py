"""Train a baseline Sentiment140 classifier (TF-IDF + Logistic Regression).

Usage:
  python -m src.train --data data/raw/training.1600000.processed.noemoticon.csv --out_dir artifacts
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score


COLS = ["target", "id", "date", "flag", "user", "text"]


def clean_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"http\S+|www\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"#", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample_n", type=int, default=0, help="Optional: use first N rows for quick runs")
    args = parser.parse_args()

    df = pd.read_csv(Path(args.data), encoding="latin-1", header=None, names=COLS)
    if args.sample_n and args.sample_n > 0:
        df = df.head(args.sample_n).copy()

    y = df["target"].replace({4: 1}).astype(int)
    X = df["text"].astype(str).map(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=y
    )

    pipe = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=200_000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    print("Accuracy:", round(accuracy_score(y_test, preds), 4))
    print("\nClassification report:\n", classification_report(y_test, preds, digits=3))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "sentiment140_logreg.joblib"
    joblib.dump(pipe, model_path)
    print(f"Saved model: {model_path}")


if __name__ == "__main__":
    main()
