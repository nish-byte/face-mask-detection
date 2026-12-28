import cv2
import numpy as np
import tensorflow as tf
import sys
import time

# ==========================================
# LOAD MODEL
# ==========================================

try:
    model = tf.keras.models.load_model("models/mask_detector.keras")
    print("✅ Model Loaded Successfully")
except Exception as e:
    print("❌ Failed to load model")
    print(e)
    sys.exit()

labels = ["Mask", "No Mask"]

# ==========================================
# LOAD FACE DETECTOR
# ==========================================

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    print("❌ Could not load Haar Cascade")
    sys.exit()

print("✅ Face Detector Loaded")

# ==========================================
# OPEN CAMERA
# ==========================================

print("Opening Camera...")

camera = None

# Try camera 0 then 1
for index in [0, 1]:

    print(f"Trying Camera {index}")

    cap = cv2.VideoCapture(index)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    time.sleep(2)

    ok, frame = cap.read()

    if ok:
        camera = cap
        print(f"✅ Camera {index} Working")
        break

    cap.release()

if camera is None:
    print("❌ Could not read from any camera.")
    sys.exit()

print("Press Q to Quit")

# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = camera.read()

    if not ret:
        print("❌ Lost Camera Feed")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        face = cv2.resize(face, (128, 128))
        face = face.astype(np.float32) / 255.0
        face = np.expand_dims(face, axis=0)

        prediction = model.predict(face, verbose=0)

        class_id = np.argmax(prediction)

        confidence = prediction[0][class_id]

        label = labels[class_id]

        if label == "Mask":
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        cv2.putText(
            frame,
            f"{label} {confidence*100:.1f}%",
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    cv2.imshow("Face Mask Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()