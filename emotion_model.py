import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


# Load Dataset
def load_emotion_data(file_path):
    texts = []
    labels = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            text, label = line.strip().split(";")
            texts.append(text)
            labels.append(label)
    return pd.DataFrame({"text": texts, "label": labels})


# Load train, test, validation
train_df = load_emotion_data("train.txt")
test_df = load_emotion_data("test.txt")
val_df = load_emotion_data("val.txt")

# Combine all data
data = pd.concat([train_df, test_df, val_df], ignore_index=True)

print("Dataset size:", data.shape)
print("\nLabel distribution:\n", data["label"].value_counts())


# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    data["text"],
    data["label"],
    test_size=0.2,
    random_state=42,
    stratify=data["label"]
)


# TF-IDF Vectorization
vectorizer = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 2),
    stop_words="english",
    sublinear_tf=True
)

X_train_vec = vectorizer.fit_transform(X_train)


# Train Logistic Regression Model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    n_jobs=-1,
    solver="lbfgs"
)

model.fit(X_train_vec, y_train)


# Save Model
with open("emotion_model.pkl", "wb") as f:
    pickle.dump((vectorizer, model), f)

print("\nEmotion model trained and saved as emotion_model.pkl")
