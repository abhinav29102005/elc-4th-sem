"""
Emotion-Aware Object Detection Pipeline.
Combines YOLOv8, Haar Cascade face detection, and CNN emotion classification.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from ultralytics import YOLO

from config import (
    DEVICE, EMOTION_MODEL_PATH, EMOTION_LABELS, EMOTION_COLORS,
    YOLO_MODEL, YOLO_CONF_THRESHOLD, YOLO_IOU_THRESHOLD,
    FACE_SCALE_FACTOR, FACE_MIN_NEIGHBORS, FACE_MIN_SIZE, IMG_SIZE
)
from model import EmotionCNN


class EmotionAwareDetector:
    """Unified pipeline for Emotion-Aware Object Detection."""

    def __init__(self, emotion_model_path=None, yolo_model=None):
        print("[*] Initializing Emotion-Aware Object Detector...")

        # Load YOLOv8
        self.yolo = YOLO(yolo_model or YOLO_MODEL)

        # Load face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        # Load emotion classifier
        emo_path = emotion_model_path or EMOTION_MODEL_PATH
        self.emotion_model = EmotionCNN().to(DEVICE)
        checkpoint = torch.load(emo_path, map_location=DEVICE, weights_only=True)
        self.emotion_model.load_state_dict(checkpoint['model_state_dict'])
        self.emotion_model.eval()

        self.emotion_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        print("[+] Detector ready!")

    def detect_objects(self, frame):
        results = self.yolo(frame, conf=YOLO_CONF_THRESHOLD,
                            iou=YOLO_IOU_THRESHOLD, verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                detections.append({
                    'bbox': (x1, y1, x2, y2),
                    'class_name': self.yolo.names[int(box.cls[0])],
                    'confidence': float(box.conf[0]),
                    'type': 'object',
                })
        return detections

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=FACE_SCALE_FACTOR,
            minNeighbors=FACE_MIN_NEIGHBORS, minSize=FACE_MIN_SIZE,
        )
        return faces if len(faces) > 0 else []

    def classify_emotion(self, face_roi):
        try:
            tensor = self.emotion_transform(face_roi).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                logits = self.emotion_model(tensor)
                probs = F.softmax(logits, dim=1)
                conf, pred_idx = torch.max(probs, dim=1)
            emotion = EMOTION_LABELS[pred_idx.item()]
            all_probs = {EMOTION_LABELS[i]: probs[0, i].item()
                         for i in range(len(EMOTION_LABELS))}
            return emotion, conf.item(), all_probs
        except Exception:
            return "Unknown", 0.0, {}

    def process_frame(self, frame, draw_objects=True, draw_emotions=True):
        annotated = frame.copy()
        all_detections = []

        if draw_objects:
            for det in self.detect_objects(frame):
                all_detections.append(det)
                x1, y1, x2, y2 = det['bbox']
                label = f"{det['class_name']} {det['confidence']:.2f}"
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated, (x1, y1-th-8), (x1+tw+4, y1), (0,255,0), -1)
                cv2.putText(annotated, label, (x1+2, y1-4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

        if draw_emotions:
            for (fx, fy, fw, fh) in self.detect_faces(frame):
                face_roi = frame[fy:fy+fh, fx:fx+fw]
                if face_roi.size == 0:
                    continue
                emotion, confidence, all_probs = self.classify_emotion(face_roi)
                color = EMOTION_COLORS.get(emotion, (255,255,255))
                cv2.rectangle(annotated, (fx, fy), (fx+fw, fy+fh), color, 2)
                label = f"{emotion} ({confidence:.0%})"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated, (fx, fy-th-10), (fx+tw+4, fy), color, -1)
                cv2.putText(annotated, label, (fx+2, fy-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
                self._draw_emotion_bars(annotated, all_probs, fx+fw+5, fy)
                all_detections.append({
                    'bbox': (fx, fy, fx+fw, fy+fh), 'emotion': emotion,
                    'confidence': confidence, 'all_probs': all_probs, 'type': 'face',
                })

        return annotated, all_detections

    def _draw_emotion_bars(self, frame, probs, x, y, bar_w=80, bar_h=12):
        h, w = frame.shape[:2]
        if x + bar_w + 80 > w:
            return
        for i, (emo, prob) in enumerate(probs.items()):
            by = y + i * (bar_h + 4)
            if by + bar_h > h:
                break
            color = EMOTION_COLORS.get(emo, (200,200,200))
            cv2.putText(frame, emo[:3], (x, by+bar_h-2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1)
            bx = x + 30
            cv2.rectangle(frame, (bx, by), (bx+bar_w, by+bar_h), (50,50,50), -1)
            cv2.rectangle(frame, (bx, by), (bx+int(bar_w*prob), by+bar_h), color, -1)

    def process_video(self, input_path, output_path, max_frames=None):
        cap = cv2.VideoCapture(input_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 24
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total = min(total, max_frames)

        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'),
                              fps, (width, height))
        from tqdm import tqdm
        for i in tqdm(range(total), desc="Processing video"):
            ret, frame = cap.read()
            if not ret:
                break
            annotated, _ = self.process_frame(frame)
            out.write(annotated)
        cap.release()
        out.release()
        print(f"[+] Saved annotated video: {output_path}")
