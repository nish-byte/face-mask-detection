import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory
import matplotlib.pyplot as plt

# -----------------------------
# Dataset Paths
# -----------------------------
train_dir = "dataset/Train"
validation_dir = "dataset/Validation"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# -----------------------------
# Load Dataset
# -----------------------------
train_dataset = image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

validation_dataset = image_dataset_from_directory(
    validation_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

# Improve performance
AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.cache().shuffle(1000).prefetch(AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(AUTOTUNE)

# -----------------------------
# CNN Model
# -----------------------------
model = models.Sequential([

    layers.Rescaling(1./255),

    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(1, activation='sigmoid')
])

# -----------------------------
# Compile
# -----------------------------
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# Model Summary
# -----------------------------
model.summary()

# -----------------------------
# Train
# -----------------------------
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10
)

# -----------------------------
# Save Model
# -----------------------------
model.save("models/mask_detector.keras")

print("Model Saved Successfully!")

# -----------------------------
# Accuracy Graph
# -----------------------------
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig("models/accuracy.png")
plt.show()