import pickle
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def load_emotion_data(file_path):
    texts = []
    labels = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            text, label = line.strip().split(";")
            texts.append(text)
            labels.append(label)
    return pd.DataFrame({"text": texts, "label": labels})


# Load evaluation data
eval_df = load_emotion_data("test.txt")

# Load model
with open("emotion_model.pkl", "rb") as f:
    vectorizer, model = pickle.load(f)

# Vectorize
X_eval_vec = vectorizer.transform(eval_df["text"])

# Predict
y_true = eval_df["label"]
y_pred = model.predict(X_eval_vec)

# Accuracy & report
print("Accuracy:", accuracy_score(y_true, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))


#   Confusion Matrix   #

labels = model.classes_

cm = confusion_matrix(y_true, y_pred, labels=labels)

print("\nConfusion Matrix (rows=true, cols=pred):\n")
print(pd.DataFrame(cm, index=labels, columns=labels))


#   Plot Confusion Matrix   #

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
disp.plot()
plt.title("Emotion Classification Confusion Matrix")
plt.tight_layout()
plt.show()
