
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping

# Load subject-wise datasets
print("Loading subject-wise datasets...")

X_train = np.load("processed_data/X_train.npy")
y_train = np.load("processed_data/y_train.npy")

X_val = np.load("processed_data/X_val.npy")
y_val = np.load("processed_data/y_val.npy")

X_test = np.load("processed_data/X_test.npy")
y_test = np.load("processed_data/y_test.npy")

class_names = np.load("processed_data/class_names.npy")

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)

# Build CNN model
model = Sequential([
    tf.keras.Input(shape=(64, 64, 1)),

    Conv2D(32, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(128, activation="relu"),
    Dropout(0.5),

    Dense(len(class_names), activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Early stopping
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train model
print("\nStarting subject-wise CNN training...")

history = model.fit(
    X_train,
    y_train,
    epochs=15,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[early_stopping]
)

# Evaluate on unseen subjects
print("\nEvaluating on unseen test subjects...")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test
)

print("\nFINAL MODEL PERFORMANCE")
print("-" * 35)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# Save model
os.makedirs("model", exist_ok=True)

model.save("model/hand_gesture_model.keras")

print("\nModel saved successfully!")

# Plot accuracy
plt.figure(figsize=(10, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Subject-Wise CNN Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()

plt.savefig("model/training_accuracy.png")
plt.close()

# Plot loss
plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Subject-Wise CNN Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()

plt.savefig("model/training_loss.png")
plt.close()

print("Training graphs saved successfully!")
print("\nSubject-wise CNN training completed!")
