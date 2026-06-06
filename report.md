# Emotion-Aware Object Detection System
### ELC Activity 2025-26: Computer Vision Report

**Problem Statement Chosen:** 2. Emotion-Aware Object Detection
**Submitted By:** Abhinav Kumar Singh / 1024030440

---

## 1. Introduction
The objective of this project is to develop an intelligent system that moves beyond traditional object bounding boxes to incorporate human context. Modern computer vision must understand not just *where* a person is, but *what* they are experiencing. This project implements a real-time Emotion-Aware Object Detection system by combining state-of-the-art generalized object detection with a customized deep learning architecture for facial emotion recognition.

## 2. System Architecture
The system employs a three-tier pipeline to process visual data efficiently and accurately:

### 2.1 Object Detection (YOLOv8)
For general objects (cars, backpacks, chairs), the system utilizes Ultralytics YOLOv8 (Nano variant). This model provides an optimal balance between accuracy and inference speed, making it suitable for real-time applications, even on CPU-only hardware.

### 2.2 Face Detection (Haar Cascades)
To isolate human faces before emotion classification, the system uses OpenCV's robust Haar Feature-based Cascade Classifiers. Haar Cascades are computationally lightweight, allowing the pipeline to quickly isolate Regions of Interest (ROIs) without slowing down the primary frame rate.

### 2.3 Emotion Classification (Custom Deep CNN)
Once a face is isolated, it is passed into a custom-built Convolutional Neural Network (CNN) implemented in PyTorch. The CNN architecture comprises:
- **Four Convolutional Blocks:** Extracting hierarchical features (edges to complex facial structures), expanding from 64 to 512 filters.
- **Residual Connections:** Implemented to solve the vanishing gradient problem in deeper layers.
- **Global Average Pooling (GAP) & Dropout:** To prevent overfitting on the training dataset.
- **Output Layer:** A fully connected layer returning probabilities across 7 emotion classes.

## 3. Dataset & Training Methodology
### 3.1 Dataset (No Synthetic Data)
The model was trained exclusively on the real-world **FER2013 (Facial Expression Recognition)** dataset, comprising roughly 35,000 grayscale facial images (48x48 pixels).
- **Classes:** Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.
- **Split:** 90% Training, 10% Validation (with a separate holdout Test set).

### 3.2 Training Procedure
- **Augmentation:** Random horizontal flips, rotations (±10°), affine translations, and resized cropping were applied to improve generalization.
- **Optimization:** Adam optimizer with a learning rate of 0.001 and weight decay of 1e-4.
- **Learning Rate Scheduling:** `ReduceLROnPlateau` reduced the LR by a factor of 0.5 if validation loss stagnated for 3 epochs.
- **Early Stopping:** Training halted automatically if the model did not improve for 7 consecutive epochs, securing the best-performing weights.

## 4. Implementation details
The complete pipeline is modularized in Python:
- `dataset.py`: Automates downloading and caching the dataset via HuggingFace.
- `model.py`: Defines the PyTorch CNN structure.
- `train.py`: Executes the training loop and generates loss/accuracy curves.
- `detector.py`: Unifies YOLO, Haar Cascades, and the custom CNN into a `process_frame` and `process_video` workflow.
- `evaluate.py`: Generates the confusion matrix and statistical metrics.
- `demo.py`: Provides an end-to-end demonstration on sample media.

## 5. Performance Evaluation
The system evaluates performance using several critical metrics:
- **Accuracy:** Overall percentage of correct predictions.
- **Precision:** True Positives / (True Positives + False Positives). Indicates how reliable the model is when it predicts a specific emotion.
- **Recall:** True Positives / (True Positives + False Negatives). Indicates the model's ability to find all instances of a specific emotion.
- **F1-Score:** The harmonic mean of Precision and Recall.
- **mAP (Mean Average Precision):** For the YOLOv8 object detection component, inheriting the high mAP of the pre-trained weights.

Visual outputs like Confusion Matrices allow for granular analysis of misclassifications, such as distinguishing between 'Sad' and 'Neutral', which often share similar facial geometries.

## 6. Conclusion
By fusing a custom-trained PyTorch CNN with off-the-shelf object detection, this project successfully bridges the gap between spatial localization and human context understanding. The resulting application runs efficiently and provides a clear foundation for advanced smart surveillance and interactive AI systems.
