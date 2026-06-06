# Emotion-Aware Object Detection System

This repository contains the code and implementation details for the ELC 2025-26 Computer Vision project: **Emotion-Aware Object Detection**.

## 🎯 Overview
The system extends traditional object detection by incorporating emotion and social context understanding. It detects objects (using YOLOv8) and analyzes human facial expressions (using a Custom Deep CNN trained on FER2013) in real-time or from recorded videos.

## 📂 Project Structure
- `config.py` - Hyperparameters and configuration.
- `dataset.py` - Scripts for downloading and preprocessing the FER2013 dataset.
- `model.py` - Custom CNN architecture for facial emotion recognition.
- `train.py` - Training pipeline with early stopping and learning rate scheduling.
- `detector.py` - Unified pipeline combining YOLOv8, Haar Cascades, and the Emotion CNN.
- `evaluate.py` - Script to evaluate model performance and generate metrics (accuracy, precision, recall, mAP).
- `demo.py` - Quick start script to run the pipeline on sample videos and images.

## 🔗 Dataset Links
- **FER2013 (Facial Expression Recognition)**
  - Source: HuggingFace Datasets / Kaggle
  - Link: [FER2013 on Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
  - *Note: Our `dataset.py` script automatically downloads the dataset via HuggingFace.*

## 🚀 Run Steps

### 1. Setup Environment
Ensure you have Python 3 installed. Install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Prepare Data & Train Model
To download the dataset and train the Emotion CNN from scratch:
```bash
python train.py
```
*This will save the trained model weights to `models/emotion_cnn.pth` and generate training curves in the `results/` directory.*

### 3. Evaluate Model
To generate performance metrics (Accuracy, Precision, Recall, F1-Score, Confusion Matrix):
```bash
python evaluate.py
```

### 4. Run Demo
To run the full Emotion-Aware Object Detection pipeline on sample media:
```bash
# Run on sample images
python demo.py --images

# Run on a sample video
python demo.py
```

## 🛠️ Technology Stack
- **Deep Learning Framework:** PyTorch, torchvision
- **Object Detection:** Ultralytics YOLOv8 (Nano)
- **Face Detection:** OpenCV Haar Cascades
- **Data Manipulation:** NumPy, Pandas, Datasets
- **Visualization:** Matplotlib, Seaborn, OpenCV
