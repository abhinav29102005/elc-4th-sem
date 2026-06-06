"""
Evaluation script for Emotion-Aware Object Detection.
Generates comprehensive metrics: accuracy, precision, recall, F1, confusion matrix.
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support
)
from tqdm import tqdm

from config import DEVICE, EMOTION_LABELS, EMOTION_MODEL_PATH, RESULTS_DIR
from model import EmotionCNN
from dataset import get_dataloaders


def evaluate_emotion_model():
    """Run full evaluation of the emotion classifier on the test set."""
    print("=" * 60)
    print("  Emotion Model Evaluation")
    print("=" * 60)

    # Load model
    model = EmotionCNN().to(DEVICE)
    ckpt = torch.load(EMOTION_MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Load test data
    _, _, test_loader = get_dataloaders()

    all_preds = []
    all_labels = []
    all_probs = []

    print("[*] Running inference on test set...")
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(DEVICE)
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            _, preds = torch.max(logits, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Overall accuracy
    accuracy = accuracy_score(all_labels, all_preds) * 100
    print(f"\n  Overall Accuracy: {accuracy:.2f}%")

    # Classification report
    report = classification_report(
        all_labels, all_preds,
        target_names=EMOTION_LABELS,
        output_dict=True
    )
    report_str = classification_report(
        all_labels, all_preds,
        target_names=EMOTION_LABELS
    )
    print(f"\n  Classification Report:\n{report_str}")

    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None
    )

    # Save metrics
    metrics = {
        'accuracy': accuracy,
        'per_class': {},
        'macro_avg': report['macro avg'],
        'weighted_avg': report['weighted avg'],
    }
    for i, name in enumerate(EMOTION_LABELS):
        metrics['per_class'][name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1_score': float(f1[i]),
            'support': int(support[i]),
        }

    metrics_path = os.path.join(RESULTS_DIR, "evaluation_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"[+] Metrics saved: {metrics_path}")

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    _plot_confusion_matrix(cm, os.path.join(RESULTS_DIR, "confusion_matrix.png"))

    # Per-class bar chart
    _plot_per_class_metrics(precision, recall, f1,
                            os.path.join(RESULTS_DIR, "per_class_metrics.png"))

    # Save text report
    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
    with open(report_path, 'w') as f:
        f.write("Emotion-Aware Object Detection — Evaluation Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Overall Accuracy: {accuracy:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(report_str)
    print(f"[+] Report saved: {report_path}")

    return metrics


def _plot_confusion_matrix(cm, save_path):
    """Plot and save confusion matrix."""
    fig, ax = plt.subplots(figsize=(10, 8))
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True) * 100

    sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='YlOrRd',
                xticklabels=EMOTION_LABELS, yticklabels=EMOTION_LABELS,
                ax=ax, cbar_kws={'label': 'Percentage (%)'})
    ax.set_xlabel('Predicted', fontsize=13)
    ax.set_ylabel('Actual', fontsize=13)
    ax.set_title('Confusion Matrix (Normalized %)', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[+] Confusion matrix saved: {save_path}")


def _plot_per_class_metrics(precision, recall, f1, save_path):
    """Plot per-class precision, recall, F1."""
    x = np.arange(len(EMOTION_LABELS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, precision * 100, width, label='Precision', color='#FF6B6B')
    ax.bar(x, recall * 100, width, label='Recall', color='#4ECDC4')
    ax.bar(x + width, f1 * 100, width, label='F1 Score', color='#45B7D1')

    ax.set_xlabel('Emotion Class', fontsize=12)
    ax.set_ylabel('Score (%)', fontsize=12)
    ax.set_title('Per-Class Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(EMOTION_LABELS, rotation=25)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 100)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[+] Per-class metrics plot saved: {save_path}")


if __name__ == "__main__":
    evaluate_emotion_model()
