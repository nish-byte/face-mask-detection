"""
Live Face Mask Detection Using SSD + AlexNet

Face localization:
    OpenCV DNN SSD face detector

Face classification:
    Trained AlexNet model

Existing project files are not modified.
"""

import os
import cv2
import torch
import numpy as np

from PIL import Image
from torchvision import transforms

from dataset import DEVICE
from models import get_alexnet


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLASSIFIER_PATH = os.path.join(BASE_DIR, "models", "alexnet.pth")

DETECTOR_DIR = os.path.join(BASE_DIR, "models", "face_detector")

PROTOTXT_PATH = os.path.join(
    DETECTOR_DIR,
    "deploy.prototxt",
)

DETECTOR_WEIGHTS_PATH = os.path.join(
    DETECTOR_DIR,
    "res10_300x300_ssd_iter_140000_fp16.caffemodel",
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

CLASS_NAMES = ["Mask", "No Mask"]

FACE_CONFIDENCE_THRESHOLD = 0.50

CLASSIFICATION_SIZE = 224


# --------------------------------------------------
# Image preprocessing
# Must match AlexNet training preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize(
        (CLASSIFICATION_SIZE, CLASSIFICATION_SIZE)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# --------------------------------------------------
# Check required files
# --------------------------------------------------

required_files = [
    CLASSIFIER_PATH,
    PROTOTXT_PATH,
    DETECTOR_WEIGHTS_PATH,
]

for path in required_files:
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )


# --------------------------------------------------
# Load AlexNet classifier
# --------------------------------------------------

print("Loading AlexNet classifier...")

classifier = get_alexnet().to(DEVICE)

state_dict = torch.load(
    CLASSIFIER_PATH,
    map_location=DEVICE,
    weights_only=True,
)

classifier.load_state_dict(state_dict)
classifier.eval()

print("AlexNet loaded successfully!")


# --------------------------------------------------
# Load SSD face detector
# --------------------------------------------------

print("Loading SSD face detector...")

face_detector = cv2.dnn.readNetFromCaffe(
    PROTOTXT_PATH,
    DETECTOR_WEIGHTS_PATH,
)

print("SSD face detector loaded successfully!")


# --------------------------------------------------
# Camera initialization
# --------------------------------------------------

print("\nOpening webcam...")

camera = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)


if not camera.isOpened():
    camera.release()

    raise RuntimeError(
        "Could not open the webcam.\n"
        "Check macOS camera permissions and close other apps "
        "that may be using the camera."
    )


print("Webcam opened successfully!")
print("Press Q to quit.")
print("Press S to save a screenshot.")


# --------------------------------------------------
# Live detection
# --------------------------------------------------

try:

    while True:

        ret, frame = camera.read()

        if not ret:
            print("Unable to read webcam frame.")
            break

        frame_height, frame_width = frame.shape[:2]

        # Prepare frame for SSD face detector.
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
        )

        face_detector.setInput(blob)

        detections = face_detector.forward()

        detected_faces = 0

        for index in range(detections.shape[2]):

            confidence = float(
                detections[0, 0, index, 2]
            )

            if confidence < FACE_CONFIDENCE_THRESHOLD:
                continue

            # SSD returns normalized bounding-box coordinates.
            box = detections[0, 0, index, 3:7]

            x1 = max(0, int(box[0] * frame_width))
            y1 = max(0, int(box[1] * frame_height))

            x2 = min(frame_width, int(box[2] * frame_width))
            y2 = min(frame_height, int(box[3] * frame_height))

            if x2 <= x1 or y2 <= y1:
                continue

            face_crop = frame[y1:y2, x1:x2]

            if face_crop.size == 0:
                continue

            detected_faces += 1

            # Convert OpenCV BGR image to RGB.
            face_rgb = cv2.cvtColor(
                face_crop,
                cv2.COLOR_BGR2RGB,
            )

            face_image = Image.fromarray(face_rgb)

            input_tensor = transform(face_image)
            input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

            # Classify the detected face with AlexNet.
            with torch.no_grad():

                outputs = classifier(input_tensor)

                probabilities = torch.softmax(
                    outputs,
                    dim=1,
                )[0]

                predicted_index = int(
                    torch.argmax(probabilities).item()
                )

                class_confidence = float(
                    probabilities[predicted_index].item()
                )

            label = CLASS_NAMES[predicted_index]

            percentage = class_confidence * 100

            # Color is based on predicted class.
            if predicted_index == 0:
                box_color = (0, 200, 0)
            else:
                box_color = (0, 0, 255)

            text = f"{label}: {percentage:.1f}%"

            # Draw bounding box.
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                box_color,
                2,
            )

            # Draw label background.
            text_y = max(y1 - 10, 25)

            cv2.putText(
                frame,
                text,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                box_color,
                2,
                cv2.LINE_AA,
            )

        # Display the number of detected faces.
        cv2.putText(
            frame,
            f"Faces detected: {detected_faces}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            "AlexNet Live Face Mask Detection",
            (15, frame_height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow(
            "Live Face Mask Detection - AlexNet",
            frame,
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("s"):

            screenshot_path = os.path.join(
                BASE_DIR,
                "outputs",
                "live_detection_screenshot.jpg",
            )

            os.makedirs(
                os.path.dirname(screenshot_path),
                exist_ok=True,
            )

            cv2.imwrite(
                screenshot_path,
                frame,
            )

            print(
                f"Screenshot saved: {screenshot_path}"
            )

finally:

    camera.release()
    cv2.destroyAllWindows()

    print("\nLive detection stopped.")
    print("Webcam released.")