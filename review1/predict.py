import cv2
import joblib
import numpy as np
from skimage.feature import hog
import os

# ==========================================
# Load Trained SVM Model
# ==========================================

print("Loading SVM Model...")

try:
    model = joblib.load("models/svm_model.pkl")
    print("✅ Model Loaded Successfully!")
except Exception as e:
    print("❌ Error loading model:")
    print(e)
    exit()

# ==========================================
# Labels
# ==========================================

labels = ["Mask", "No Mask"]

# ==========================================
# Load Haar Cascade
# ==========================================

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

face_detector = cv2.CascadeClassifier(cascade_path)

if face_detector.empty():
    print("❌ Could not load Haar Cascade!")
    exit()

print("✅ Face Detector Loaded!")

# ==========================================
# Get Image Path
# ==========================================

image_path = input("\nEnter Image Path: ").strip()

# Remove quotes if user pasted them
image_path = image_path.strip('"').strip("'")

if not os.path.exists(image_path):
    print("\n❌ Image does not exist!")
    exit()

image = cv2.imread(image_path)

if image is None:
    print("\n❌ Failed to read image!")
    exit()

# ==========================================
# Detect Face
# ==========================================

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

faces = face_detector.detectMultiScale(
    gray,
    scaleFactor=1.05,
    minNeighbors=8,
    minSize=(80, 80)
)

# If multiple faces exist, keep largest
if len(faces) > 0:
    faces = [max(faces, key=lambda f: f[2] * f[3])]

# ==========================================
# If No Face Found
# ==========================================

if len(faces) == 0:
    print("❌ No Face Detected.")

    cv2.imshow("Prediction", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    exit()

# ==========================================
# Predict
# ==========================================

for (x, y, w, h) in faces:

    face = gray[y:y+h, x:x+w]

    face = cv2.resize(face, (128, 128))

    feature = hog(
        face,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    feature = feature.reshape(1, -1)

    prediction = model.predict(feature)[0]

    label = labels[prediction]

    if label == "Mask":
        color = (0, 255, 0)
    else:
        color = (0, 0, 255)

    cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)

    cv2.putText(
        image,
        label,
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    print("\nPrediction :", label)

# ==========================================
# Show Result
# ==========================================

cv2.imshow("Prediction", image)

print("\nPress any key on the image window to exit.")

cv2.waitKey(0)

cv2.destroyAllWindows()