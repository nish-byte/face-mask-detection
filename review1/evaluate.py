import os
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# =====================================
# Create Output Folder
# =====================================

os.makedirs("outputs", exist_ok=True)

# =====================================
# Load Model
# =====================================

print("Loading Trained SVM Model...")

model = joblib.load("models/svm_model.pkl")

# =====================================
# Load Test Features
# =====================================

print("Loading Test Features...")

X_test = np.load("features/X_test.npy")
y_test = np.load("features/y_test.npy")

# =====================================
# Prediction
# =====================================

print("Predicting...")

y_pred = model.predict(X_test)

# =====================================
# Metrics
# =====================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n========================================")
print("Evaluation Results")
print("========================================")

print(f"Accuracy  : {accuracy*100:.2f}%")
print(f"Precision : {precision*100:.2f}%")
print(f"Recall    : {recall*100:.2f}%")
print(f"F1 Score  : {f1*100:.2f}%")

print("\nClassification Report")
print("----------------------------------------")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Mask", "No Mask"]
))

# =====================================
# Confusion Matrix
# =====================================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Mask", "No Mask"]
)

disp.plot(cmap="Blues")

plt.title("Face Mask Detection - Confusion Matrix")

plt.savefig("outputs/confusion_matrix.png", dpi=300)

plt.show()

print("\nConfusion Matrix Saved:")
print("outputs/confusion_matrix.png")

print("\n========================================")
print("Evaluation Complete")
print("========================================")