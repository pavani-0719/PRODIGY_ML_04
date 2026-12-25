
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# Load test data
X_test = np.load("processed_data/X_test.npy")
y_test = np.load("processed_data/y_test.npy")
class_names = np.load("processed_data/class_names.npy")

# Load trained model
model = tf.keras.models.load_model(
    "model/hand_gesture_model.keras"
)

print("Generating predictions...")

# Predict test images
predictions = model.predict(X_test)
y_pred = np.argmax(predictions, axis=1)

# Classification report
print("\nCLASSIFICATION REPORT")
print("-" * 50)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            name.split("_", 1)[1] for name in class_names
        ]
    )
)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(12, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        name.split("_", 1)[1] for name in class_names
    ],
    yticklabels=[
        name.split("_", 1)[1] for name in class_names
    ]
)

plt.title("Hand Gesture Confusion Matrix")
plt.xlabel("Predicted Gesture")
plt.ylabel("Actual Gesture")
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig("model/confusion_matrix.png")
plt.close()

print("\nConfusion matrix saved successfully!")
print("Model evaluation completed!")
