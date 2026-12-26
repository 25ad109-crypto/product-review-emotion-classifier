import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import html
import pandas as pd
import joblib

from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns


# 1. Load datasets

print("Loading datasets...")

train = pd.read_csv("product_reviews_train (1).csv")
test = pd.read_csv("product_reviews_test (1).csv")

# 2. Clean text

def clean_text(text):

    if pd.isna(text):
        return ""

    text = html.unescape(str(text)).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


train["processed_text"] = train["reviews.text"].apply(clean_text)
test["processed_text"] = test["reviews.text"].apply(clean_text)

train = train[train["processed_text"] != ""].copy()
test = test[test["processed_text"] != ""].copy()

# 3. Load pretrained emotion classifier

print("Loading emotion recognition model...")

emotion_model = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=1,
    truncation=True
)


# 4. Generate emotion labels
def generate_emotion(text):

    result = emotion_model(
        text[:2000],
        truncation=True
    )

    # Handle nested list output
    if isinstance(result, list) and len(result) > 0:

        if isinstance(result[0], list):
            result = result[0]

        result = result[0]

    return result["label"].lower()


print("Generating training emotion labels...")

train["Emotion"] = train["processed_text"].apply(generate_emotion)

print("Generating testing emotion labels...")

test["Emotion"] = test["processed_text"].apply(generate_emotion)


# 5. Save labelled datasets

train.to_csv("labelled_train.csv", index=False)
test.to_csv("labelled_test.csv", index=False)

print("Emotion-labelled CSV files created.")


# 6. TF-IDF feature extraction

print("Extracting TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train = vectorizer.fit_transform(train["processed_text"])
X_test = vectorizer.transform(test["processed_text"])

y_train = train["Emotion"]
y_test = test["Emotion"]


# 7. Train SVM

print("Training SVM model...")

svm_model = LinearSVC(
    class_weight="balanced",
    random_state=42
)

svm_model.fit(X_train, y_train)


# 8. Predict testing data

print("Predicting test emotions...")

y_pred = svm_model.predict(X_test)

test["Predicted_Emotion"] = y_pred

test.to_csv("final_test_predictions.csv", index=False)


# 9. Calculate metrics

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average="weighted", zero_division=0
)

recall = recall_score(
    y_test, y_pred, average="weighted", zero_division=0
)

f1 = f1_score(
    y_test, y_pred, average="weighted", zero_division=0
)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall   :", round(recall * 100, 2), "%")
print("F1 Score :", round(f1 * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# 10. Save performance results

results = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Score": [accuracy, precision, recall, f1]
})

results.to_csv("model_performance_results.csv", index=False)


# 11. Save confusion matrix

labels = sorted(set(y_test) | set(y_pred))

cm = confusion_matrix(y_test, y_pred, labels=labels)

plt.figure(figsize=(9, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted Emotion")
plt.ylabel("Reference Emotion")
plt.title("Emotion Classification Confusion Matrix")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()


# 12. Save trained model files

joblib.dump(svm_model, "svm_emotion_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\n================================")
print("TRAINING COMPLETED SUCCESSFULLY")
print("================================")

print("Created files:")
print("1. labelled_train.csv")
print("2. labelled_test.csv")
print("3. final_test_predictions.csv")
print("4. model_performance_results.csv")
print("5. confusion_matrix.png")
print("6. svm_emotion_model.pkl")
print("7. tfidf_vectorizer.pkl")