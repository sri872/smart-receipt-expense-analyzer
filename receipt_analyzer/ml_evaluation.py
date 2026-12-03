"""Leakage-aware word/character feature and classifier comparison."""
from __future__ import annotations

import time
import warnings
from functools import lru_cache
from io import BytesIO
from typing import Any

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import ComplementNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.svm import LinearSVC

from .classifier import CATEGORIES, RANDOM_STATE, _get_training_data, _get_validation_data, _get_test_data


def _features(kind: str):
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True, strip_accents="unicode")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True, strip_accents="unicode")
    if kind == "word":
        return word
    if kind == "char":
        return char
    return FeatureUnion([("word", word), ("char", char)])


def _estimator(family: str, parameter: float):
    if family == "Logistic Regression":
        return LogisticRegression(C=parameter, class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE)
    if family == "Linear SVM":
        return LinearSVC(C=parameter, class_weight="balanced", random_state=RANDOM_STATE)
    if family == "ComplementNB":
        return ComplementNB(alpha=parameter)
    return MLPClassifier(hidden_layer_sizes=(int(parameter),), alpha=0.001, max_iter=250, early_stopping=False, random_state=RANDOM_STATE)


@lru_cache(maxsize=1)
def evaluate_model_suite() -> dict[str, Any]:
    """Tune only on validation, select by macro F1, and evaluate that choice once on test."""
    train_x, train_y = _get_training_data()
    val_x, val_y = _get_validation_data()
    test_x, test_y = _get_test_data()
    params = {
        "MLP": [64, 128],
        "Logistic Regression": [0.5, 1.0, 2.0],
        "Linear SVM": [0.5, 1.0, 2.0],
        "ComplementNB": [0.2, 1.0],
    }
    candidates = []
    best_pipeline = None
    best_key = None
    for family, values in params.items():
        for feature_kind in ("word", "char", "combined"):
            for value in values:
                pipeline = Pipeline([("features", _features(feature_kind)), ("model", _estimator(family, value))])
                started = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    pipeline.fit(train_x, train_y)
                train_seconds = time.perf_counter() - started
                started = time.perf_counter()
                prediction = pipeline.predict(val_x)
                predict_seconds = (time.perf_counter() - started) / max(1, len(val_x))
                precision, recall, f1, _ = precision_recall_fscore_support(val_y, prediction, labels=CATEGORIES, average="macro", zero_division=0)
                weighted = precision_recall_fscore_support(val_y, prediction, average="weighted", zero_division=0)[2]
                row = {"family": family, "features": feature_kind, "parameter": value,
                       "validation_macro_precision": float(precision), "validation_macro_recall": float(recall),
                       "validation_macro_f1": float(f1), "validation_weighted_f1": float(weighted),
                       "training_seconds": train_seconds, "validation_prediction_seconds_per_sample": predict_seconds}
                candidates.append(row)
                key = (float(f1), float(weighted), -train_seconds)
                if best_key is None or key > best_key:
                    best_key, best_pipeline, best_row = key, pipeline, row

    # Validation may be joined to training only after all tuning and selection are fixed.
    final_x, final_y = train_x + val_x, train_y + val_y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        best_pipeline.fit(final_x, final_y)
    started = time.perf_counter()
    test_prediction = best_pipeline.predict(test_x)
    predict_seconds = (time.perf_counter() - started) / max(1, len(test_x))
    precision, recall, f1, _ = precision_recall_fscore_support(test_y, test_prediction, labels=CATEGORIES, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(test_y, test_prediction, average="weighted", zero_division=0)[2]
    report = classification_report(test_y, test_prediction, labels=CATEGORIES, output_dict=True, zero_division=0)
    buffer = BytesIO()
    joblib.dump(best_pipeline, buffer)
    per_category = {category: {metric: report[category][metric] for metric in ("precision", "recall", "f1-score", "support")} for category in CATEGORIES}
    return {
        "dataset": "752 hand-authored synthetic sources; not real-world receipts",
        "split": {"train": len(_get_training_data()[0]), "validation": len(val_x), "test": len(test_x), "test_used_for_selection": False,
                  "method": "stratified split of original synthetic examples before training-only examples; no augmentation"},
        "tuning": "All candidates fit on training only; validation macro F1 selects one family/feature/parameter. Selected pipeline is refit on train+validation. Test is evaluated once afterward.",
        "selected": best_row,
        "validation_candidates": sorted(candidates, key=lambda x: (x["validation_macro_f1"], x["validation_weighted_f1"]), reverse=True),
        "test": {"macro_precision": float(precision), "macro_recall": float(recall), "macro_f1": float(f1),
                 "weighted_f1": float(weighted), "samples": len(test_y), "prediction_seconds_per_sample": predict_seconds,
                 "model_size_bytes": len(buffer.getvalue()), "per_category": per_category,
                 "confusion_matrix": confusion_matrix(test_y, test_prediction, labels=CATEGORIES).tolist(), "labels": list(CATEGORIES)},
        "model": best_pipeline,
    }


def promote_selected_model(result: dict[str, Any]) -> None:
    """Persist the validation-selected model plus an LR comparison model atomically."""
    import os
    import tempfile
    from .classifier import MODEL_PATH, MODEL_VERSION
    from datetime import datetime, timezone
    from pathlib import Path
    from .backups import create_backup_bytes

    train_x, train_y = _get_training_data()
    val_x, val_y = _get_validation_data()
    backup = Pipeline([("features", _features("combined")),
                       ("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1500, random_state=RANDOM_STATE))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        backup.fit(train_x + val_x, train_y + val_y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    safety_dir = MODEL_PATH.parent.parent / "backups"
    safety_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    safety_file = safety_dir / f"pre-model-selection-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.zip"
    safety_file.write_bytes(create_backup_bytes())
    if os.name == "posix":
        safety_file.chmod(0o600)
    fd, temp_name = tempfile.mkstemp(prefix="classifier-", suffix=".joblib", dir=MODEL_PATH.parent)
    os.close(fd)
    try:
        joblib.dump({"version": MODEL_VERSION + 1, "primary": result["model"], "backup": backup,
                     "selection": result["selected"], "safety_backup": str(safety_file)}, temp_name)
        os.replace(temp_name, MODEL_PATH)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
