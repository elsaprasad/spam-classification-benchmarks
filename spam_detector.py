import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


# -----------------------------
# 1. Load dataset safely
# -----------------------------
data = pd.read_csv(
    "data/spam.csv",
    encoding="latin-1",
    on_bad_lines="skip"
)

# Force correct column names (NO v1/v2 assumptions)
data = data.iloc[:, :2]              # take first two columns only
data.columns = ["label", "message"]


# -----------------------------
# 2. Clean & preprocess
# -----------------------------
data["label"] = data["label"].map({"ham": 0, "spam": 1})
data.dropna(inplace=True)

# Sanity check (never skip this)
print("Dataset shape:", data.shape)
print(data.head())


# -----------------------------
# 3. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data["message"],
    data["label"],
    test_size=0.2,
    random_state=42
)


# -----------------------------
# 4. Vectorization
# -----------------------------
vectorizer = CountVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


# -----------------------------
# 5. Train model
# -----------------------------
model = MultinomialNB()
model.fit(X_train_vec, y_train)


# -----------------------------
# 6. Evaluation
# -----------------------------
predictions = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy:.4f}")


# -----------------------------
# 7. Save model & vectorizer
# -----------------------------
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model and vectorizer saved successfully.")
