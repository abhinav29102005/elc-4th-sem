"""
Configuration file for Emotion-Aware Object Detection System.
Contains all hyperparameters, paths, and constants.
"""

import os
import torch

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DEMO_DIR = os.path.join(BASE_DIR, "demo_assets")

EMOTION_MODEL_PATH = os.path.join(MODEL_DIR, "emotion_cnn.pth")
FACE_CASCADE_PATH = os.path.join(MODEL_DIR, "haarcascade_frontalface_default.xml")

# ─── Device ───────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Emotion Classes ─────────────────────────────────────────────────────────
EMOTION_LABELS = [
    "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"
]
NUM_CLASSES = len(EMOTION_LABELS)

# Emotion colors (BGR for OpenCV)
EMOTION_COLORS = {
    "Angry":    (0, 0, 255),      # Red
    "Disgust":  (0, 128, 0),      # Dark Green
    "Fear":     (128, 0, 128),    # Purple
    "Happy":    (0, 255, 255),    # Yellow
    "Sad":      (255, 128, 0),    # Blue
    "Surprise": (0, 165, 255),    # Orange
    "Neutral":  (200, 200, 200),  # Gray
}

# ─── Training Hyperparameters ─────────────────────────────────────────────────
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 25
WEIGHT_DECAY = 1e-4
IMG_SIZE = 48  # FER2013 image size
PATIENCE = 7   # Early stopping patience

# ─── YOLOv8 Settings ─────────────────────────────────────────────────────────
YOLO_MODEL = "yolov8n.pt"  # Nano model for speed
YOLO_CONF_THRESHOLD = 0.4
YOLO_IOU_THRESHOLD = 0.45

# ─── Face Detection Settings ─────────────────────────────────────────────────
FACE_SCALE_FACTOR = 1.15
FACE_MIN_NEIGHBORS = 5
FACE_MIN_SIZE = (30, 30)

# ─── Video Settings ──────────────────────────────────────────────────────────
VIDEO_FPS = 24
SLIDE_DURATION = 8  # seconds per slide
VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080

# Create directories
for d in [DATA_DIR, MODEL_DIR, RESULTS_DIR, DEMO_DIR]:
    os.makedirs(d, exist_ok=True)
