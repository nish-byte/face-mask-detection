"""
VGG16 Evaluation Script
Review 2 - Face Mask Detection

Evaluates the saved best VGG16 checkpoint on the validation dataset.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from dataset import val_loader, DEVICE
from vgg16_transfer import get_vgg16_transfer


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "vgg16.pth")

REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")
MATRIX_DIR = os.path.join(BASE_DIR, "outputs", "confusion_matrices")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MATRIX_DIR, exist_ok=True)

REPORT_PATH = os.path.join(REPORT_DIR, "vgg16_report.txt")
MATRIX_PATH = os.path.join(MATRIX_DIR, "vgg16_confusion_matrix.png")


# --------------------------------------------------
# Load model
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"VGG16 checkpoint not found: {MODEL_PATH}\n"
        "Run src/train_vgg16.py first."
    )

print("\nLoading VGG16 checkpoint...")

model = get_vgg16_transfer().to(DEVICE)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True,
)

model.load_state_dict(state_dict)
model.eval()

print("VGG16 checkpoint loaded successfully!")
print("Device:", DEVICE)


# --------------------------------------------------
# Evaluate
# --------------------------------------------------

all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        all_labels.extend(labels.numpy().tolist())
        all_predictions.extend(predictions.cpu().numpy().tolist())


# --------------------------------------------------
# Calculate metrics
# --------------------------------------------------

class_names = ["Mask", "No Mask"]

accuracy = accuracy_score(all_labels, all_predictions)

precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0,
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0,
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0,
)

report = classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1],
    target_names=class_names,
    digits=4,
    zero_division=0,
)

matrix = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1],
)


# --------------------------------------------------
# Display results
# --------------------------------------------------

print("\n" + "=" * 55)
print("VGG16 VALIDATION RESULTS")
print("=" * 55)

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")

print("\nClassification Report:")
print(report)

print("Confusion Matrix:")
print(matrix)


# --------------------------------------------------
# Save classification report
# --------------------------------------------------

with open(REPORT_PATH, "w") as file:

    file.write("VGG16 - Face Mask Detection\n")
    file.write("Validation Dataset Evaluation\n")
    file.write("=" * 45 + "\n\n")

    file.write(f"Accuracy  : {accuracy * 100:.2f}%\n")
    file.write(f"Precision : {precision * 100:.2f}%\n")
    file.write(f"Recall    : {recall * 100:.2f}%\n")
    file.write(f"F1-Score  : {f1 * 100:.2f}%\n\n")

    file.write("Classification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(np.array2string(matrix))


# --------------------------------------------------
# Save confusion matrix
# --------------------------------------------------

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=class_names,
)

display.plot(values_format="d")
plt.title("VGG16 - Face Mask Detection")
plt.tight_layout()
plt.savefig(MATRIX_PATH, dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("\nEvaluation files saved:")
print("Classification report:", REPORT_PATH)
print("Confusion matrix:", MATRIX_PATH)