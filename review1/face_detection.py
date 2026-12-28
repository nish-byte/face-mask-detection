import cv2
import os
from tqdm import tqdm

# -----------------------------------
# Dataset Paths
# -----------------------------------

TRAIN_PATH = "dataset/Train"
VALID_PATH = "dataset/Validation"

OUTPUT_FOLDER = "features/faces"

# Create output folder
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load Haar Cascade
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

print("======================================")
print("Face Detection Started")
print("======================================")

total_images = 0
faces_detected = 0


def process_dataset(dataset_path, dataset_name):

    global total_images
    global faces_detected

    output_dataset = os.path.join(OUTPUT_FOLDER, dataset_name)
    os.makedirs(output_dataset, exist_ok=True)

    for label in ["Mask", "No Mask"]:

        input_folder = os.path.join(dataset_path, label)
        output_folder = os.path.join(output_dataset, label)

        os.makedirs(output_folder, exist_ok=True)

        images = os.listdir(input_folder)

        print(f"\nProcessing {dataset_name}/{label}")
        print(f"Images Found : {len(images)}")

        for image_name in tqdm(images):

            image_path = os.path.join(input_folder, image_name)

            image = cv2.imread(image_path)

            if image is None:
                continue

            total_images += 1

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            faces = face_detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60)
            )

            if len(faces) == 0:
                continue

            # Largest face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

            face = image[y:y+h, x:x+w]

            face = cv2.resize(face, (128, 128))

            save_path = os.path.join(output_folder, image_name)

            cv2.imwrite(save_path, face)

            faces_detected += 1


# -----------------------------
# Process Both Datasets
# -----------------------------

process_dataset(TRAIN_PATH, "Train")
process_dataset(VALID_PATH, "Validation")

print("\n======================================")
print("Face Detection Completed")
print("======================================")
print(f"Total Images     : {total_images}")
print(f"Faces Extracted  : {faces_detected}")
print(f"Saved To         : {OUTPUT_FOLDER}")
print("======================================")