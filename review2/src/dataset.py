import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# --------------------------------------------------
# Device
# --------------------------------------------------

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print(f"Using device: {DEVICE}")


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "Train")
VAL_DIR = os.path.join(BASE_DIR, "dataset", "Validation")


# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

IMAGE_SIZE = 224
BATCH_SIZE = 32


# Training transformations
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Validation transformations
val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# Load datasets
# --------------------------------------------------

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)


# --------------------------------------------------
# DataLoaders
# --------------------------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# --------------------------------------------------
# Dataset information
# --------------------------------------------------

print("\nDataset Information")
print("-------------------")

print("Training images :", len(train_dataset))
print("Validation images:", len(val_dataset))

print("\nClass mapping:")
print(train_dataset.class_to_idx)

print("\nNumber of classes:", len(train_dataset.classes))
print("Classes:", train_dataset.classes)

print("\nBatch size:", BATCH_SIZE)
print("Image size:", IMAGE_SIZE, "x", IMAGE_SIZE)
