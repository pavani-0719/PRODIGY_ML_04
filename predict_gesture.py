
import cv2
import numpy as np
import tensorflow as tf

# Load trained model
MODEL_PATH = "model/hand_gesture_model.keras"
CLASS_PATH = "processed_data/class_names.npy"

print("Loading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)
class_names = np.load(CLASS_PATH)

print("Model loaded successfully!")

# Function to predict gesture
def predict_gesture(image_path):

    # Read image in grayscale
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print("Error: Could not load image. Check the image path.")
        return

    # Resize image
    image = cv2.resize(image, (64, 64))

    # Normalize pixel values
    image = image.astype("float32") / 255.0

    # Reshape image
    image = image.reshape(1, 64, 64, 1)

    # Make prediction
    predictions = model.predict(image, verbose=0)

    # Get top 3 predictions
    top_3_indices = np.argsort(predictions[0])[-3:][::-1]

    print("\nTOP 3 GESTURE PREDICTIONS")
    print("-" * 35)

    for index in top_3_indices:
        gesture_name = class_names[index].split("_", 1)[1]
        confidence = predictions[0][index] * 100

        print(f"{gesture_name.title()}: {confidence:.2f}%")

   

# Get image path from user
image_path = input("\nEnter the hand gesture image path: ")

predict_gesture(image_path)
