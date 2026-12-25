# Hand Gesture Recognition using CNN

## Project Overview

This project focuses on recognizing hand gestures from grayscale images using a **Convolutional Neural Network (CNN)**.

The model is trained on the LeapGestRecog dataset and classifies hand gestures into 10 different categories. A Streamlit web application is also developed to allow users to upload an image and view the predicted gesture along with confidence scores.

## Objectives

- Build a deep learning model for hand gesture recognition.
- Preprocess and analyze hand gesture images.
- Train and evaluate a CNN model.
- Predict hand gestures from unseen images.
- Develop an interactive Streamlit application.

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Streamlit

## Dataset

**LeapGestRecog Dataset**

Dataset: [Kaggle - LeapGestRecog](https://www.kaggle.com/datasets/gti-upm/leapgestrecog)

- 20,000 grayscale hand gesture images
- 10 gesture categories
- 10 subjects
- Images resized to 64 × 64 pixels

The dataset is split by subject to evaluate how well the model generalizes to people not seen during training.

## Gesture Categories

1. Palm
2. L
3. Fist
4. Fist Moved
5. Thumb
6. Index
7. OK
8. Palm Moved
9. C
10. Down

## Model Architecture

A Convolutional Neural Network (CNN) is used for image classification.

The architecture includes:

- Convolutional layers
- ReLU activation
- Max pooling layers
- Flatten layer
- Fully connected dense layer
- Dropout for regularization
- Softmax output layer

## Model Performance

The model was evaluated using a separate test set containing images from unseen subjects.

| Metric | Result |
|---|---:|
| Test Accuracy | 78.72% |
| Test Loss | 1.5670 |
| Macro Precision | 82% |
| Macro Recall | 79% |
| Macro F1-Score | 78% |

## Project Structure

```text
PRODIGY_ML_04/
│
├── app.py
├── explore_data.py
├── preprocess_data.py
├── train_model.py
├── evaluate_model.py
├── predict_gesture.py
│
├── model/
│   ├── hand_gesture_model.keras
│   ├── confusion_matrix.png
│   ├── training_accuracy.png
│   └── training_loss.png
│
├── processed_data/
│   ├── class_names.npy
│   ├── train_subjects.npy
│   ├── val_subjects.npy
│   └── test_subjects.npy
│
├── gesture_samples.png
├── gesture_distribution.png
├── .gitignore
└── README.md
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/pavani-0719/PRODIGY_ML_04.git
```

2. Navigate to the project directory:

```bash
cd PRODIGY_ML_04
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the environment on Windows:

```powershell
venv\Scripts\activate
```

5. Install the required libraries:

```bash
pip install tensorflow opencv-python numpy pandas matplotlib scikit-learn streamlit pillow seaborn
```

## Running the Project

To launch the Streamlit application:

```bash
streamlit run app.py
```

Upload a hand gesture image to view the predicted gesture, confidence score, and top three predictions.

## Results and Visualizations

The project generates:

- Gesture sample visualization
- Gesture distribution chart
- Training accuracy graph
- Training loss graph
- Confusion matrix

These visualizations help understand the dataset and evaluate model performance.

## Future Improvements

- Improve accuracy on gestures with lower classification performance.
- Experiment with data augmentation and hyperparameter tuning.
- Explore real-time gesture recognition using a webcam.
- Improve generalization across different subjects and lighting conditions.

## Author

**Pavani Kedareswari Devi**

GitHub: [@pavani-0719](https://github.com/pavani-0719)

---

*Developed as part of the Prodigy Infotech Machine Learning Internship - Task 04.*