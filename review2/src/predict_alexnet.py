import os
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

from models import get_alexnet
from dataset import DEVICE


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "alexnet.pth"
)


# --------------------------------------------------
# Class names
# --------------------------------------------------

CLASS_NAMES = ["Mask", "No Mask"]


# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# Load AlexNet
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
print("       ALEXNET IMAGE PREDICTION")
print("========================================")
print(f"Device: {DEVICE}")
print(f"Model: {MODEL_PATH}")
print("========================================")


# --------------------------------------------------
# Get image path
# --------------------------------------------------

image_path = input(
    "\nEnter image path: "
).strip().strip('"').strip("'")


# --------------------------------------------------
# Check image
# --------------------------------------------------

if not os.path.exists(image_path):
    print("\nERROR: Image file not found.")
    exit()


# --------------------------------------------------
# Load image
# --------------------------------------------------

try:
    image = Image.open(image_path).convert("RGB")

except Exception as error:
    print("\nERROR: Could not open image.")
    print(error)
    exit()


# --------------------------------------------------
# Preprocess image
# --------------------------------------------------

image_tensor = transform(image)

# Add batch dimension
image_tensor = image_tensor.unsqueeze(0)

# Move to MPS
image_tensor = image_tensor.to(DEVICE)


# --------------------------------------------------
# Prediction
# --------------------------------------------------

with torch.no_grad():

    outputs = model(image_tensor)

    probabilities = F.softmax(
        outputs,
        dim=1
    )

    confidence, predicted_class = torch.max(
        probabilities,
        dim=1
    )


prediction = CLASS_NAMES[
    predicted_class.item()
]

mask_probability = (
    probabilities[0][0].item() * 100
)

no_mask_probability = (
    probabilities[0][1].item() * 100
)


# --------------------------------------------------
# Terminal result
# --------------------------------------------------

print("\n========================================")
print("              PREDICTION")
print("========================================")

print(f"Prediction : {prediction}")
print(f"Confidence : {confidence.item() * 100:.2f}%")

print("\nProbabilities:")
print(f"Mask       : {mask_probability:.2f}%")
print(f"No Mask    : {no_mask_probability:.2f}%")

print("========================================")


# --------------------------------------------------
# Display image
# --------------------------------------------------

plt.figure(figsize=(8, 8))

plt.imshow(image)
plt.axis("off")


# --------------------------------------------------
# Prediction title
# --------------------------------------------------

plt.title(
    f"AlexNet Prediction: {prediction}",
    fontsize=18,
    fontweight="bold",
    pad=15
)


# --------------------------------------------------
# Probability text at bottom
# --------------------------------------------------

plt.figtext(
    0.5,
    0.05,
    f"MASK: {mask_probability:.2f}%",
    ha="center",
    fontsize=16,
    fontweight="bold",
    color="green"
)

plt.figtext(
    0.5,
    0.015,
    f"NO MASK: {no_mask_probability:.2f}%",
    ha="center",
    fontsize=16,
    fontweight="bold",
    color="red"
)


plt.tight_layout(rect=[0, 0.08, 1, 0.95])

plt.show()