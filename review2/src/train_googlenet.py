"""
GoogLeNet Training Script
Review 2 - Face Mask Detection

Uses pretrained GoogLeNet with auxiliary classifiers.
Saves the best validation-accuracy checkpoint separately.
"""

import os
import copy
import csv

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import train_loader, val_loader, DEVICE
from models import get_googlenet


# --------------------------------------------------
# Configuration
# --------------------------------------------------

NUM_EPOCHS = 10
LEARNING_RATE = 0.0001

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "googlenet.pth")
HISTORY_PATH = os.path.join(OUTPUT_DIR, "googlenet_training_history.csv")


# --------------------------------------------------
# Setup
# --------------------------------------------------

print("\n" + "=" * 55)
print("GOOGLENET - FACE MASK DETECTION")
print("=" * 55)

print("Device:", DEVICE)
print("Epochs:", NUM_EPOCHS)
print("Learning rate:", LEARNING_RATE)

model = get_googlenet().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_accuracy = 0.0
best_epoch = 0
best_weights = copy.deepcopy(model.state_dict())

history = []


# --------------------------------------------------
# Training
# --------------------------------------------------

for epoch in range(NUM_EPOCHS):

    print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")
    print("-" * 40)

    model.train()

    running_loss = 0.0
    correct_train = 0
    total_train = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        # GoogLeNet returns auxiliary outputs during training.
        if hasattr(outputs, "logits"):
            main_logits = outputs.logits
            aux1_logits = outputs.aux_logits2
            aux2_logits = outputs.aux_logits1
        else:
            main_logits = outputs
            aux1_logits = None
            aux2_logits = None

        # Main classifier loss.
        loss = criterion(main_logits, labels)

        # Auxiliary classifier losses help train GoogLeNet.
        if aux1_logits is not None:
            loss = loss + 0.3 * criterion(aux1_logits, labels)

        if aux2_logits is not None:
            loss = loss + 0.3 * criterion(aux2_logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = torch.argmax(main_logits, dim=1)

        correct_train += (predictions == labels).sum().item()
        total_train += labels.size(0)

    train_loss = running_loss / total_train
    train_accuracy = 100.0 * correct_train / total_train


    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    model.eval()

    running_val_loss = 0.0
    correct_val = 0
    total_val = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            # During evaluation, GoogLeNet returns main logits.
            if hasattr(outputs, "logits"):
                outputs = outputs.logits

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
        "val_accuracy": val_accuracy,
    })

    # Save the best checkpoint without touching other models.
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1
        best_weights = copy.deepcopy(model.state_dict())

        torch.save(best_weights, MODEL_PATH)

        print("Best GoogLeNet checkpoint saved!")

    if DEVICE.type == "mps":
        torch.mps.empty_cache()


# --------------------------------------------------
# Save history
# --------------------------------------------------

with open(HISTORY_PATH, "w", newline="") as csvfile:

    fieldnames = [
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
    ]

    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(history)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n" + "=" * 55)
print("GOOGLENET TRAINING COMPLETED")
print("=" * 55)

print(f"Best Epoch              : {best_epoch}")
print(f"Best Validation Accuracy: {best_val_accuracy:.2f}%")
print(f"Model Saved             : {MODEL_PATH}")
print(f"Training History Saved  : {HISTORY_PATH}")

print("\nAlexNet and VGG16 files remain unchanged.")