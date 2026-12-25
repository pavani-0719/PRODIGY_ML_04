
import os
import cv2
import matplotlib.pyplot as plt
from collections import Counter

# Dataset path
DATASET_PATH = "dataset/leapGestRecog/leapGestRecog"

# Gesture categories
gesture_names = {
    "01_palm": "Palm",
    "02_l": "L",
    "03_fist": "Fist",
    "04_fist_moved": "Fist Moved",
    "05_thumb": "Thumb",
    "06_index": "Index",
    "07_ok": "OK",
    "08_palm_moved": "Palm Moved",
    "09_c": "C",
    "10_down": "Down"
}

# Count images in each gesture category
gesture_counts = Counter()

for subject in sorted(os.listdir(DATASET_PATH)):
    subject_path = os.path.join(DATASET_PATH, subject)

    if not os.path.isdir(subject_path):
        continue

    for gesture in gesture_names:
        gesture_path = os.path.join(subject_path, gesture)

        if os.path.isdir(gesture_path):
            images = [
                f for f in os.listdir(gesture_path)
                if f.lower().endswith(".png") and not f.startswith("._")
            ]
            gesture_counts[gesture] += len(images)

# Display image counts
print("\nGESTURE IMAGE COUNTS")
print("-" * 35)

for gesture, name in gesture_names.items():
    print(f"{name}: {gesture_counts[gesture]}")

# Load sample images
fig, axes = plt.subplots(2, 5, figsize=(15, 7))

for ax, (gesture, name) in zip(axes.flat, gesture_names.items()):

    image_path = None

    for subject in sorted(os.listdir(DATASET_PATH)):
        folder = os.path.join(subject_path if False else DATASET_PATH, subject, gesture)

        if os.path.isdir(folder):
            images = sorted(
                f for f in os.listdir(folder)
                if f.lower().endswith(".png") and not f.startswith("._")
            )

            if images:
                image_path = os.path.join(folder, images[0])
                break

    if image_path:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        ax.imshow(image, cmap="gray")
        ax.set_title(name)
        ax.axis("off")

plt.tight_layout()
plt.savefig("gesture_samples.png")
plt.close()

# Plot gesture distribution
plt.figure(figsize=(12, 6))

names = [gesture_names[g] for g in gesture_names]
counts = [gesture_counts[g] for g in gesture_names]

plt.bar(names, counts)
plt.title("Hand Gesture Dataset Distribution")
plt.xlabel("Gesture Categories")
plt.ylabel("Number of Images")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("gesture_distribution.png")
plt.close()

print("\nDataset exploration completed successfully!")
print("\nBoth visualization images have been saved.")
