#!/usr/bin/env python3
"""Movie genre classification using the provided dataset.

This script loads the train/test dataset from the workspace and trains a
text classification pipeline using TF-IDF features and a linear model.

Usage:
    python movie_genre_classification.py \
        --train train_data.txt \
        --test test_data.txt \
        --output predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


logging.basicConfig(level=logging.INFO, format="%(message)s")


def parse_train_line(line: str) -> Optional[Dict[str, str]]:
    parts = [part.strip() for part in line.split(" ::: ")]
    if len(parts) != 4:
        return None
    return {"id": parts[0], "title": parts[1], "genre": parts[2], "description": parts[3]}


def parse_test_line(line: str) -> Optional[Dict[str, str]]:
    parts = [part.strip() for part in line.split(" ::: ")]
    if len(parts) != 3:
        return None
    return {"id": parts[0], "title": parts[1], "description": parts[2]}


def load_train_data(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as input_file:
        for line in input_file:
            line = line.strip()
            if not line:
                continue
            parsed = parse_train_line(line)
            if parsed is None:
                continue
            rows.append(parsed)
    if not rows:
        raise ValueError(f"No training examples found in {path}")
    df = pd.DataFrame(rows)
    df["text"] = df["title"].fillna("") + " \n" + df["description"].fillna("")
    return df


def load_test_data(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as input_file:
        for line in input_file:
            line = line.strip()
            if not line:
                continue
            parsed = parse_test_line(line)
            if parsed is None:
                continue
            rows.append(parsed)
    if not rows:
        raise ValueError(f"No test examples found in {path}")
    df = pd.DataFrame(rows)
    df["text"] = df["title"].fillna("") + " \n" + df["description"].fillna("")
    return df


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "vectorizer",
                TfidfVectorizer(
                    stop_words="english",
                    max_df=0.85,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=50000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    solver="saga",
                    random_state=42,
                    max_iter=1000,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_model(df: pd.DataFrame) -> Tuple[Pipeline, LabelEncoder, float, str]:
    x = df["text"].tolist()
    y = df["genre"].tolist()
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    x_train, x_val, y_train, y_val = train_test_split(
        x, y_encoded, test_size=0.15, random_state=42, stratify=y_encoded
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_val)
    accuracy = accuracy_score(y_val, y_pred)
    report = classification_report(y_val, y_pred, target_names=encoder.classes_, zero_division=0)

    return pipeline, encoder, accuracy, report


def predict_and_save(
    pipeline: Pipeline,
    encoder: LabelEncoder,
    test_df: pd.DataFrame,
    output_path: Path,
) -> None:
    probabilities = pipeline.predict_proba(test_df["text"].tolist())
    predicted_indices = np.argmax(probabilities, axis=1)
    predicted_labels = encoder.inverse_transform(predicted_indices)

    with output_path.open("w", encoding="utf-8", newline="") as out_file:
        writer = csv.writer(out_file)
        writer.writerow(["id", "predicted_genre"])
        for movie_id, genre in zip(test_df["id"].tolist(), predicted_labels):
            writer.writerow([movie_id, genre])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a movie genre classifier and optionally generate predictions for a test set."
    )
    parser.add_argument("--train", type=Path, required=True, help="Path to train_data.txt")
    parser.add_argument("--test", type=Path, required=False, help="Path to test_data.txt")
    parser.add_argument("--output", type=Path, required=False, help="Output CSV file for predictions")
    parser.add_argument("--no-eval", action="store_true", help="Skip validation report")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.info("Loading training data from %s", args.train)
    train_df = load_train_data(args.train)
    logging.info("Training examples: %d", len(train_df))

    pipeline, encoder, accuracy, report = train_model(train_df)
    if not args.no_eval:
        logging.info("Validation accuracy: %.4f", accuracy)
        logging.info("Classification report:\n%s", report)

    if args.test and args.output:
        logging.info("Loading test data from %s", args.test)
        test_df = load_test_data(args.test)
        predict_and_save(pipeline, encoder, test_df, args.output)
        logging.info("Saved predictions to %s", args.output)
    elif args.test or args.output:
        logging.warning(
            "Both --test and --output are required to write prediction results. Skipping prediction."
        )


if __name__ == "__main__":
    main()
