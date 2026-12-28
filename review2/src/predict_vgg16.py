"""
VGG16 Image Prediction
Review 2 - Face Mask Detection

Predicts whether an image contains a person wearing a mask.
"""

import os
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from dataset import DEVICE
from vgg16_transfer import get_vgg16_transfer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "vgg16.pth")

CLASS_NAMES = ["Mask", "No Mask"]

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# --------------------------------------------------
# Load model
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"VGG16 model not found: {MODEL_PATH}\n"
        "Run src/train_vgg16.py first."
    )

model = get_vgg16_transfer().to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
)

model.eval()

print("\nVGG16 model loaded successfully!")
print("Device:", DEVICE)


# --------------------------------------------------
# Get image path
# --------------------------------------------------

image_path = input(
    "\nEnter the image path: "
).strip().strip('"').strip("'")

if not os.path.isfile(image_path):
    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )


# --------------------------------------------------
# Predict
# --------------------------------------------------

image = Image.open(image_path).convert("RGB")

input_tensor = IMAGE_TRANSFORM(image).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    outputs = model(input_tensor)
    probabilities = torch.softmax(outputs, dim=1)[0]

predicted_index = int(torch.argmax(probabilities).item())
predicted_class = CLASS_NAMES[predicted_index]

mask_probability = probabilities[0].item() * 100
no_mask_probability = probabilities[1].item() * 100
confidence = probabilities[predicted_index].item() * 100


# --------------------------------------------------
# Display results
# --------------------------------------------------

print("\n" + "=" * 40)
print("VGG16 PREDICTION RESULT")
print("=" * 40)

print("Prediction :", predicted_class)
print(f"Confidence : {confidence:.2f}%")
print(f"Mask       : {mask_probability:.2f}%")
print(f"No Mask    : {no_mask_probability:.2f}%")


# --------------------------------------------------
# Visualize prediction
# --------------------------------------------------

plt.figure(figsize=(8, 7))

plt.imshow(image)
plt.axis("off")

plt.title(
    f"VGG16 Prediction: {predicted_class}\n"
    f"Confidence: {confidence:.2f}%",
    fontsize=14,
)

plt.figtext(
    0.5,
    0.08,
    f"MASK: {mask_probability:.2f}%"
    f"     |     NO MASK: {no_mask_probability:.2f}%",
    ha="center",
    fontsize=12,
)

plt.tight_layout(rect=[0, 0.12, 1, 1])
plt.show()