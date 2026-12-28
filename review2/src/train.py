import os
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import train_loader, val_loader, DEVICE
from models import get_alexnet


# --------------------------------------------------
# Configuration
# --------------------------------------------------

NUM_EPOCHS = 10
LEARNING_RATE = 0.0001

MODEL_NAME = "alexnet"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    f"{MODEL_NAME}.pth"
)


# --------------------------------------------------
# Create Model
# --------------------------------------------------

model = get_alexnet()
model = model.to(DEVICE)

print("\n========================================")
print("        ALEXNET TRAINING")
print("========================================")
print(f"Device: {DEVICE}")
print(f"Epochs: {NUM_EPOCHS}")
print(f"Learning Rate: {LEARNING_RATE}")
print(f"Training Images: {len(train_loader.dataset)}")
print(f"Validation Images: {len(val_loader.dataset)}")
print("========================================\n")


# --------------------------------------------------
# Loss Function
# --------------------------------------------------

criterion = nn.CrossEntropyLoss()


# --------------------------------------------------
# Optimizer
# --------------------------------------------------

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# Training Loop
# --------------------------------------------------

for epoch in range(NUM_EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        # Move data to MPS / GPU
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        # Track loss
        running_loss += loss.item()

        # Calculate training accuracy
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total
    average_loss = running_loss / len(train_loader)


    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_accuracy = 100 * val_correct / val_total


    # --------------------------------------------------
    # Display Results
    # --------------------------------------------------

    print(
        f"Epoch [{epoch + 1}/{NUM_EPOCHS}] | "
        f"Loss: {average_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2f}% | "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )


# --------------------------------------------------
# Save Trained Model
# --------------------------------------------------

torch.save(
    model.state_dict(),
    MODEL_PATH
)

print("\n========================================")
print("        TRAINING COMPLETED")
print("========================================")
print(f"Model saved successfully:")
print(MODEL_PATH)
print("========================================")