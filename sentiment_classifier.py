# sentiment_classifier.py
# Day 7 NLP Project 1
# IMDB Sentiment Classifier using TF-IDF + Logistic Regression

import re
import nltk
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from sklearn.datasets import load_files
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))


def preprocess(text):
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(words)


# Download IMDB dataset manually and set DATASET_PATH to its aclImdb folder.
# Example structure:
# aclImdb/
#   train/pos, train/neg
#   test/pos,  test/neg
DATASET_PATH = "aclImdb"

print("Loading IMDB dataset...")
data = load_files(DATASET_PATH, categories=["train/pos", "train/neg"])

texts = [preprocess(text) for text in data.data]
texts = [t.decode("utf-8", errors="ignore") if isinstance(t, bytes) else t for t in texts]
y = data.target

X_train_text, X_test_text, y_train, y_test = train_test_split(
    texts, y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=data.target_names))

f1 = f1_score(y_test, predictions, average="weighted")
print(f"Weighted F1-score: {f1:.4f}")

ConfusionMatrixDisplay.from_predictions(
    y_test, predictions, display_labels=data.target_names
)
plt.title("IMDB Sentiment Confusion Matrix")
plt.tight_layout()
plt.show()

# Most predictive words
feature_names = vectorizer.get_feature_names_out()
coefficients = model.coef_[0]

top_negative = coefficients.argsort()[:20]
top_positive = coefficients.argsort()[-20:][::-1]

print("\nTop Negative Words:")
for i in top_negative:
    print(f"{feature_names[i]:25} {coefficients[i]:.4f}")

print("\nTop Positive Words:")
for i in top_positive:
    print(f"{feature_names[i]:25} {coefficients[i]:.4f}")

# Visualize predictive words
words = list(feature_names[top_negative]) + list(feature_names[top_positive])
scores = list(coefficients[top_negative]) + list(coefficients[top_positive])

plt.figure(figsize=(10, 8))
plt.barh(words, scores)
plt.axvline(0)
plt.xlabel("Logistic Regression Coefficient")
plt.title("Most Predictive Words for IMDB Sentiment")
plt.tight_layout()
plt.show()

# Test custom reviews
examples = [
    "This movie was absolutely fantastic and beautifully acted.",
    "Terrible film. Boring story and awful acting."
]

example_vectors = vectorizer.transform([preprocess(x) for x in examples])
example_predictions = model.predict(example_vectors)

print("\nCustom Predictions:")
for text, pred in zip(examples, example_predictions):
    print(f"{data.target_names[pred].upper()}: {text}")