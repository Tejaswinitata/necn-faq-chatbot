"""
train.py
Trains a TF-IDF + Linear SVM (LinearSVC) intent classifier for the College FAQ chatbot
and saves the trained model + vectorizer + response mapping to disk.
"""

import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report


def load_data(path="intents.json"):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts, labels = [], []
    responses = {}

    for intent in data["intents"]:
        tag = intent["tag"]
        responses[tag] = intent["responses"]
        for pattern in intent["patterns"]:
            texts.append(pattern.lower())
            labels.append(tag)

    return texts, labels, responses


def train_model():
    texts, labels, responses = load_data()

    # Vectorize text using TF-IDF
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)

    # Split for a quick sanity check on accuracy
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42, stratify=labels
    )

    model = LinearSVC()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Validation accuracy on held-out patterns: {acc * 100:.2f}%")
    print("\nClassification report:\n", classification_report(y_test, y_pred, zero_division=0))

    # 5-fold cross-validation: a more stable estimate than a single split
    cv = cross_val_score(LinearSVC(), X, labels, cv=StratifiedKFold(5, shuffle=True, random_state=42))
    print(f"5-fold CV accuracy: {cv.mean() * 100:.2f}% (+/- {cv.std() * 100:.2f})")

    # Retrain on ALL data for the final deployed model (more data = better bot)
    final_model = LinearSVC()
    final_model.fit(X, labels)

    joblib.dump(final_model, "model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")
    joblib.dump(responses, "responses.pkl")

    print("\nSaved model.pkl, vectorizer.pkl, and responses.pkl")


if __name__ == "__main__":
    train_model()
