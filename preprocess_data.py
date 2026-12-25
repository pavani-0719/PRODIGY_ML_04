
import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Dataset path
DATASET_PATH = "dataset/leapGestRecog/leapGestRecog"

IMG_SIZE = 64

images = []
labels = []
subjects = []

print("Loading gesture images...")

# Read all subjects and their gesture images
for subject in sorted(os.listdir(DATASET_PATH)):

    subject_path = os.path.join(DATASET_PATH, subject)

    if not os.path.isdir(subject_path):
        continue

    for gesture in sorted(os.listdir(subject_path)):

        gesture_path = os.path.join(subject_path, gesture)

        if not os.path.isdir(gesture_path):
            continue

        for image_file in os.listdir(gesture_path):

            if not image_file.lower().endswith(".png"):
                continue

            if image_file.startswith("._"):
                continue

            image_path = os.path.join(gesture_path, image_file)

            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            if image is None:
                continue

            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

            images.append(image)
            labels.append(gesture)
            subjects.append(subject)

# Convert to NumPy arrays
X = np.array(images, dtype=np.float32)
labels = np.array(labels)
subjects = np.array(subjects)

# Normalize images
X = X / 255.0

# Add channel dimension
X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

# Encode gesture labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)

# Split subjects into training and testing groups
unique_subjects = np.unique(subjects)

train_val_subjects, test_subjects = train_test_split(
    unique_subjects,
    test_size=0.2,
    random_state=42
)

# Split training subjects into training and validation groups
train_subjects, val_subjects = train_test_split(
    train_val_subjects,
    test_size=0.125,
    random_state=42
)

# Create subject-based masks
train_mask = np.isin(subjects, train_subjects)
val_mask = np.isin(subjects, val_subjects)
test_mask = np.isin(subjects, test_subjects)

# Create datasets
X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

# Create output folder
os.makedirs("processed_data", exist_ok=True)

# Save datasets
np.save("processed_data/X_train.npy", X_train)
np.save("processed_data/y_train.npy", y_train)

np.save("processed_data/X_val.npy", X_val)
np.save("processed_data/y_val.npy", y_val)

np.save("processed_data/X_test.npy", X_test)
np.save("processed_data/y_test.npy", y_test)

np.save(
    "processed_data/class_names.npy",
    label_encoder.classes_
)

# Save subject split information
np.save("processed_data/train_subjects.npy", train_subjects)
np.save("processed_data/val_subjects.npy", val_subjects)
np.save("processed_data/test_subjects.npy", test_subjects)

# Display results
print("\nSUBJECT-WISE PREPROCESSING COMPLETED")
print("-" * 40)

print("Total images:", len(X))
print("Training images:", len(X_train))
print("Validation images:", len(X_val))
print("Testing images:", len(X_test))

print("\nTraining subjects:", train_subjects)
print("Validation subjects:", val_subjects)
print("Testing subjects:", test_subjects)

print("\nImage shape:", X.shape[1:])
print("Gesture classes:", len(label_encoder.classes_))

print("\nProcessed datasets saved successfully!")
