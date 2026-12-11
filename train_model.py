
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# 1. Load processed dataset

# Load processed dataset
df = pd.read_csv(
    "dataset/processed_spam.csv",
    keep_default_na=False
)

# Handle any missing or invalid text values
df["clean_message"] = (
    df["clean_message"]
    .fillna("")
    .astype(str)
)

# Remove rows with missing labels
df = df[df["label"].isin(["ham", "spam"])].copy()

X = df["clean_message"]
y = df["label"]

print("Dataset loaded successfully!")
print("Total messages:", len(df))
print("Missing messages:", df["clean_message"].isna().sum())
print("Empty messages:", (df["clean_message"].str.strip() == "").sum())


# 2. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining messages:", len(X_train))
print("Testing messages:", len(X_test))


# 3. Define two Machine Learning models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}

results = {}
best_model = None
best_model_name = ""
best_f1 = -1


# 4. Train and evaluate each model
for name, classifier in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)

    # TF-IDF + Classifier
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2)
        )),
        ("classifier", classifier)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict test data
    y_pred = pipeline.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, pos_label="spam", zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, pos_label="spam", zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, pos_label="spam", zero_division=0
    )

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

    print("Accuracy:", round(accuracy, 4))
    print("Spam Precision:", round(precision, 4))
    print("Spam Recall:", round(recall, 4))
    print("Spam F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Select best model using Spam F1 score
    if f1 > best_f1:
        best_f1 = f1
        best_model = pipeline
        best_model_name = name
        best_predictions = y_pred


# 5. Display model comparison
results_df = pd.DataFrame(results).T

print("\nMODEL COMPARISON")
print(results_df.round(4))


# 6. Save the best model
joblib.dump(best_model, "spam_model.pkl")

print("\nBest Model:", best_model_name)
print("Best Spam F1 Score:", round(best_f1, 4))
print("Model saved as spam_model.pkl")


# 7. Generate confusion matrix for best model
cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=["ham", "spam"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Ham", "Spam"]
)

display.plot(cmap="Blues")
plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved successfully!")
