import os
import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# =====================================
# Create Models Folder
# =====================================

os.makedirs("models", exist_ok=True)

# =====================================
# Load Features
# =====================================

print("Loading Features...")

X_train = np.load("features/X_train.npy")
X_test = np.load("features/X_test.npy")

y_train = np.load("features/y_train.npy")
y_test = np.load("features/y_test.npy")

print("Features Loaded Successfully!")

# =====================================
# Create SVM
# =====================================

print("\nCreating SVM Model...")

svm = SVC(
    kernel="linear",
    probability=True,
    random_state=42
)

print("Training Started...\n")

svm.fit(X_train, y_train)

print("Training Completed!")

# =====================================
# Save Model
# =====================================

joblib.dump(svm, "models/svm_model.pkl")

print("\nModel Saved:")
print("models/svm_model.pkl")

# =====================================
# Quick Accuracy Check
# =====================================

predictions = svm.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"\nValidation Accuracy : {accuracy*100:.2f}%")