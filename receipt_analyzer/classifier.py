from __future__ import annotations

import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from .database import CATEGORIES


MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "models" / "expense_classifiers.joblib"


_EXAMPLES = {
    "Food": [
        "restaurant cafe lunch dinner pizza burger sushi takeaway coffee bakery",
        "McDonalds burger meal coffee Starbucks cafe",
        "Dominos pizza order dinner restaurant",
        "Domino's Pizza pepperoni pizza garlic bread soda takeaway",
        "pizzeria pasta delivery family meal",
        "food truck tacos burrito lunch",
        "diner breakfast eggs pancakes juice",
        "sandwich shop salad soup lunch",
        "restaurant bill appetizers entree dessert",
        "tea shop pastry latte snack",
        "Chipotle burrito lunch food",
        "local cafe sandwich tea",
    ],
    "Groceries": [
        "supermarket grocery vegetables fruit milk bread household food",
        "Whole Foods Market grocery produce",
        "fresh produce apples potatoes tomatoes grocery store",
        "supermarket checkout pantry staples rice pasta cooking oil",
        "butcher meat chicken fish food market",
        "farmers market vegetables fruit groceries",
        "grocery receipt dairy eggs cheese yogurt",
        "household cleaning supplies supermarket shopping",
        "Aldi grocery shopping snacks cereal bread",
        "Safeway grocery store weekly food shop",
        "Walmart groceries eggs cereal household",
        "Trader Joes grocery snacks milk",
        "Costco supermarket bulk groceries",
    ],
    "Transport": [
        "taxi rideshare Uber Lyft bus subway metro train fuel parking",
        "Shell gas station petrol fuel purchase",
        "Uber ride trip fare",
        "Lyft ride fare pickup dropoff",
        "gas station unleaded gasoline fuel pump",
        "train ticket commuter rail fare",
        "subway metro transit card reload",
        "bus pass public transport ticket",
        "airport taxi ride local cab",
        "parking meter garage hourly parking",
        "toll road bridge fee",
        "City bus transit ticket",
        "parking garage toll road",
    ],
    "Shopping": [
        "clothing shoes electronics online shopping retail purchase",
        "Amazon order headphones electronics",
        "department store jacket jeans apparel",
        "online order phone case charging cable accessories",
        "home decor kitchenware retail store",
        "shoe store sneakers sandals purchase",
        "beauty products cosmetics retail shopping",
        "hardware store tools light bulbs home supplies",
        "sports shop backpack clothing merchandise",
        "gift shop accessories purchase",
        "Target home goods retail clothing",
        "Nike shoes apparel store",
        "IKEA furniture home store",
    ],
    "Healthcare": [
        "pharmacy medicine prescription doctor clinic medical health",
        "CVS Pharmacy medication prescription",
        "Walgreens pharmacy refill prescription medicine",
        "medical clinic doctor consultation copay",
        "dentist teeth cleaning dental care",
        "hospital laboratory blood test medical",
        "optician eye exam glasses lenses",
        "health clinic vaccination appointment",
        "medical supplies bandages first aid",
        "physiotherapy rehabilitation appointment",
        "prescription drugs pharmacy receipt",
        "hospital clinic consultation",
        "dentist dental appointment",
        "health insurance medical supplies",
    ],
    "Entertainment": [
        "movie cinema concert streaming subscription games entertainment",
        "Netflix subscription streaming",
        "Spotify premium music subscription",
        "theater play live show ticket",
        "bowling alley arcade games entertainment",
        "museum admission gallery exhibit tickets",
        "concert venue music festival ticket",
        "cinema popcorn movie tickets",
        "theme park amusement ride admission",
        "video game store game download",
        "streaming service monthly membership",
        "AMC theaters movie tickets",
        "concert event tickets music",
        "video game entertainment",
    ],
    "Bills": [
        "electricity water gas internet phone utility monthly bill",
        "electric utility power bill",
        "monthly electricity energy utility statement payment",
        "water sewer utility bill service",
        "home internet broadband monthly plan",
        "mobile phone cellular service invoice",
        "natural gas heating utility bill",
        "cable television subscription invoice",
        "insurance premium monthly payment",
        "city waste collection utility charge",
        "home internet service recurring payment",
        "Comcast internet monthly service",
        "mobile phone wireless bill",
        "water utility service payment",
    ],
    "Education": [
        "school university tuition books course education supplies",
        "campus bookstore textbooks",
        "college course tuition payment semester",
        "online learning class course fee",
        "school stationery pencils folders supplies",
        "university library academic books",
        "language lesson tutoring class fee",
        "student exam registration fee",
        "educational workshop training materials",
        "school uniform and classroom supplies",
        "textbook purchase study materials",
        "online course education learning",
        "school supplies notebooks",
        "university tuition fee",
    ],
    "Travel": [
        "hotel airline flight airfare vacation booking travel luggage",
        "Delta Airlines flight booking",
        "airline airfare seat booking ticket",
        "hotel accommodation overnight room stay",
        "rental car vacation travel booking",
        "airport shuttle transfer holiday trip",
        "travel agency tour excursion booking",
        "resort accommodation vacation package",
        "train sleeper ticket intercity journey",
        "cruise holiday travel reservation",
        "baggage fee airline flight",
        "Marriott hotel room travel",
        "Airbnb accommodation holiday",
        "airport travel luggage",
    ],
    "Other": [
        "general service miscellaneous purchase uncategorized",
        "professional service fee",
        "pet supply store dog food accessories",
        "post office parcel shipping postage",
        "dry cleaning laundry service charge",
        "donation charity contribution receipt",
        "repair service labor fee",
        "government office document processing fee",
        "general merchandise purchase",
        "unclassified service transaction",
        "miscellaneous payment receipt",
        "general purchase receipt",
        "miscellaneous transaction",
        "unknown merchant payment",
    ],
}


def _training_data(corrections: tuple[tuple[str, str], ...]) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    for category, examples in _EXAMPLES.items():
        texts.extend(examples)
        labels.extend([category] * len(examples))
    for text, category in corrections:
        if category in CATEGORIES and text.strip():
            texts.append(text)
            labels.append(category)
    return texts, labels


def _logistic_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode")),
            ("model", LogisticRegression(max_iter=500, class_weight="balanced", random_state=17)),
        ]
    )


def _neural_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode")),
            ("model", MLPClassifier(
                hidden_layer_sizes=(32,),
                activation="relu",
                solver="adam",
                alpha=0.01,
                batch_size=16,
                learning_rate_init=0.003,
                max_iter=180,
                random_state=17,
                early_stopping=False,
            )),
        ]
    )


@lru_cache(maxsize=16)
def _models(corrections: tuple[tuple[str, str], ...]) -> tuple[Pipeline, Pipeline]:
    if not corrections and MODEL_PATH.is_file():
        try:
            saved = joblib.load(MODEL_PATH)
        except (OSError, ValueError, EOFError) as exc:
            raise RuntimeError(f"Could not load persisted expense classifiers: {exc}") from exc
        if (
            not isinstance(saved, dict)
            or saved.get("version") != 1
            or not isinstance(saved.get("logistic"), Pipeline)
            or not isinstance(saved.get("neural"), Pipeline)
        ):
            raise RuntimeError("Persisted expense classifiers have an unsupported format.")
        return saved["logistic"], saved["neural"]

    texts, labels = _training_data(corrections)
    logistic = _logistic_pipeline()
    neural = _neural_pipeline()
    logistic.fit(texts, labels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        neural.fit(texts, labels)
    if not corrections:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        try:
            joblib.dump(
                {"version": 1, "logistic": logistic, "neural": neural},
                MODEL_PATH,
            )
        except OSError as exc:
            raise RuntimeError(f"Could not persist trained expense classifiers: {exc}") from exc
    return logistic, neural


def evaluate_classifiers() -> dict[str, dict[str, Any]]:
    texts, labels = _training_data(())
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=17,
        stratify=labels,
    )
    reports: dict[str, dict[str, Any]] = {}
    models = {
        "logistic_regression": _logistic_pipeline(),
        "mlp_neural_network": _neural_pipeline(),
    }
    for name, model in models.items():
        if name == "mlp_neural_network":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(train_texts, train_labels)
        else:
            model.fit(train_texts, train_labels)
        predictions = model.predict(test_texts)
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_labels,
            predictions,
            labels=CATEGORIES,
            average="macro",
            zero_division=0,
        )
        reports[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "confusion_matrix": confusion_matrix(
                test_labels, predictions, labels=CATEGORIES
            ).tolist(),
            "labels": list(CATEGORIES),
            "test_samples": len(test_labels),
        }
    return reports


def _predict(model: Pipeline, text: str) -> tuple[str, float]:
    probabilities = model.predict_proba([text])[0]
    best = int(np.argmax(probabilities))
    return str(model.classes_[best]), float(probabilities[best])


def classify_expense(
    text: str, corrections: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Return logistic-regression and MLP predictions, trained on saved corrections."""
    correction_data = tuple(
        sorted(
            {
                (str(record.get("training_text") or ""), str(record.get("category") or ""))
                for record in (corrections or [])
                if record.get("training_text") and record.get("category") in CATEGORIES
            }
        )
    )
    logistic, neural = _models(correction_data)
    safe_text = text.strip() or "unknown expense"
    category, confidence = _predict(logistic, safe_text)
    neural_category, neural_confidence = _predict(neural, safe_text)
    return {
        "category": category,
        "confidence": confidence,
        "confidence_warning": confidence < 0.4,
        "neural_category": neural_category,
        "neural_confidence": neural_confidence,
        "neural_confidence_warning": neural_confidence < 0.4,
    }


def clear_model_cache() -> None:
    _models.cache_clear()
