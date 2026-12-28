"""
VGG16 Training Script
Review 2 - Face Mask Detection

Uses transfer learning with a frozen convolutional backbone.
Saves the best validation-accuracy checkpoint separately.
"""

import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import train_loader, val_loader, DEVICE
from vgg16_transfer import get_vgg16_transfer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

NUM_EPOCHS = 10
LEARNING_RATE = 0.0001

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "vgg16.pth")
HISTORY_PATH = os.path.join(OUTPUT_DIR, "vgg16_training_history.csv")


# --------------------------------------------------
# Training setup
# --------------------------------------------------

print("\n" + "=" * 55)
print("VGG16 - FACE MASK DETECTION")
print("=" * 55)

print("Device:", DEVICE)
print("Epochs:", NUM_EPOCHS)
print("Learning rate:", LEARNING_RATE)

model = get_vgg16_transfer().to(DEVICE)

criterion = nn.CrossEntropyLoss()

# Only train parameters that require gradients.
trainable_parameters = [
    parameter
    for parameter in model.parameters()
    if parameter.requires_grad
]

optimizer = optim.Adam(
    trainable_parameters,
    lr=LEARNING_RATE
)

best_val_accuracy = 0.0
best_epoch = 0
best_weights = copy.deepcopy(model.state_dict())

history = []


# --------------------------------------------------
# Training and validation
# --------------------------------------------------

for epoch in range(NUM_EPOCHS):

    print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")
    print("-" * 40)

    # ---------------- Training ----------------

    model.train()

    running_loss = 0.0
    correct_train = 0
    total_train = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(outputs, dim=1)

        correct_train += (predictions == labels).sum().item()
        total_train += labels.size(0)

    train_loss = running_loss / total_train
    train_accuracy = 100.0 * correct_train / total_train

    # ---------------- Validation ----------------

    model.eval()

    running_val_loss = 0.0
    correct_val = 0
    total_val = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_val_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            correct_val += (predictions == labels).sum().item()
            total_val += labels.size(0)

    val_loss = running_val_loss / total_val
    val_accuracy = 100.0 * correct_val / total_val

    print(f"Training Loss     : {train_loss:.4f}")
    print(f"Training Accuracy : {train_accuracy:.2f}%")
    print(f"Validation Loss   : {val_loss:.4f}")
    print(f"Validation Acc.   : {val_accuracy:.2f}%")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

    # Save the best checkpoint based on validation accuracy.
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1
        best_weights = copy.deepcopy(model.state_dict())

        torch.save(best_weights, MODEL_PATH)

        print("Best VGG16 checkpoint saved!")

    # Release cached MPS memory when possible.
    if DEVICE.type == "mps":
        torch.mps.empty_cache()


# --------------------------------------------------
# Save training history
# --------------------------------------------------

import csv

with open(HISTORY_PATH, "w", newline="") as csvfile:

    fieldnames = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy"
    ]

    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(history)


# --------------------------------------------------
# Training summary
# --------------------------------------------------

print("\n" + "=" * 55)
print("VGG16 TRAINING COMPLETED")
print("=" * 55)

print(f"Best Epoch              : {best_epoch}")
print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")
print(f"Model Saved             : {MODEL_PATH}")
print(f"Training History Saved  : {HISTORY_PATH}")

print("\nYour original AlexNet files and weights remain unchanged.")