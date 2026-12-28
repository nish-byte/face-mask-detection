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
    ConfusionMatrixDisplay
)

from dataset import val_loader, DEVICE
from models import get_alexnet


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_NAME = "alexnet"

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "alexnet.pth"
)

CM_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "confusion_matrices"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "reports"
)

os.makedirs(CM_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# --------------------------------------------------
# Load model
# --------------------------------------------------

model = get_alexnet()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

model = model.to(DEVICE)
model.eval()


print("\n========================================")
print("       ALEXNET EVALUATION")
print("========================================")
print(f"Device: {DEVICE}")
print(f"Model: {MODEL_PATH}")
print(f"Validation Images: {len(val_loader.dataset)}")
print("========================================\n")


# --------------------------------------------------
# Prediction
# --------------------------------------------------

all_labels = []
all_predictions = []


with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        _, predictions = torch.max(outputs, 1)

        all_labels.extend(
            labels.numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )


# --------------------------------------------------
# Metrics
# --------------------------------------------------

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="binary",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="binary",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="binary",
    zero_division=0
)


print("RESULTS")
print("----------------------------------------")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")


# --------------------------------------------------
# Classification Report
# --------------------------------------------------

class_names = ["Mask", "No Mask"]

report = classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    digits=4,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print("----------------------------------------")
print(report)


report_path = os.path.join(
    REPORT_DIR,
    "alexnet_report.txt"
)

with open(report_path, "w") as file:
    file.write("AlexNet Evaluation Report\n")
    file.write("=========================\n\n")
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Precision: {precision * 100:.2f}%\n")
    file.write(f"Recall: {recall * 100:.2f}%\n")
    file.write(f"F1-Score: {f1 * 100:.2f}%\n\n")
    file.write(report)


# --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print("CONFUSION MATRIX")
print("----------------------------------------")
print(cm)


# --------------------------------------------------
# Save confusion matrix image
# --------------------------------------------------

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot()

plt.title("AlexNet - Face Mask Detection")
plt.tight_layout()

cm_path = os.path.join(
    CM_DIR,
    "alexnet_confusion_matrix.png"
)

plt.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# Final output
# --------------------------------------------------

print("\n========================================")
print("       EVALUATION COMPLETED")
print("========================================")
print(f"Report saved to:")
print(report_path)
print()
print(f"Confusion matrix saved to:")
print(cm_path)
print("========================================")

