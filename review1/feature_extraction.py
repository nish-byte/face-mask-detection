import os
import cv2
import numpy as np
from skimage.feature import hog
from tqdm import tqdm

# =====================================
# Paths
# =====================================

TRAIN_PATH = "dataset/Train"
VALID_PATH = "dataset/Validation"

FEATURES_FOLDER = "features"

os.makedirs(FEATURES_FOLDER, exist_ok=True)

# =====================================
# Lists to Store Features
# =====================================

X_train = []
y_train = []

X_test = []
y_test = []

# =====================================
# Label Mapping
# =====================================

LABELS = {
    "Mask": 0,
    "No Mask": 1
}

# =====================================
# HOG Extraction Function
# =====================================

def extract_hog(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = cv2.resize(gray, (128, 128))

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


# =====================================
# Process Dataset
# =====================================

def process_dataset(path, feature_list, label_list):

    for class_name in ["Mask", "No Mask"]:

        folder = os.path.join(path, class_name)

        images = os.listdir(folder)

        print(f"\nProcessing {class_name}")
        print(f"Images : {len(images)}")

        for image_name in tqdm(images):

            image_path = os.path.join(folder, image_name)

            image = cv2.imread(image_path)

            if image is None:
                continue

            feature = extract_hog(image)

            feature_list.append(feature)

            label_list.append(LABELS[class_name])


# =====================================
# Training Features
# =====================================

print("\n===============================")
print("Extracting Training Features")
print("===============================")

process_dataset(TRAIN_PATH, X_train, y_train)

# =====================================
# Validation Features
# =====================================

print("\n===============================")
print("Extracting Validation Features")
print("===============================")

process_dataset(VALID_PATH, X_test, y_test)

# =====================================
# Convert to NumPy
# =====================================

X_train = np.array(X_train)
X_test = np.array(X_test)

y_train = np.array(y_train)
y_test = np.array(y_test)

# =====================================
# Save Features
# =====================================

np.save("features/X_train.npy", X_train)
np.save("features/X_test.npy", X_test)

np.save("features/y_train.npy", y_train)
np.save("features/y_test.npy", y_test)

# =====================================
# Summary
# =====================================

print("\n===============================")
print("Feature Extraction Complete")
print("===============================")

print("Training Samples :", len(X_train))
print("Validation Samples :", len(X_test))

print("Feature Length :", X_train.shape[1])

print("\nFiles Saved")

print("✓ X_train.npy")
print("✓ X_test.npy")
print("✓ y_train.npy")
print("✓ y_test.npy")

print("===============================")