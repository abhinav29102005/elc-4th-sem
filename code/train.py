"""
Training script for Emotion Classification CNN on FER2013.
Includes learning rate scheduling, early stopping, and training visualization.
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

from config import (
    DEVICE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    PATIENCE, EMOTION_MODEL_PATH, RESULTS_DIR, MODEL_DIR
)
from model import EmotionCNN, count_parameters
from dataset import get_dataloaders


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100. * correct / total:.1f}%'
        })

    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate model on validation/test set."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc


def plot_training_curves(history, save_path):
    """Plot and save training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    axes[0].plot(history['train_loss'], label='Train Loss', color='#FF6B6B', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', color='#4ECDC4', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # Accuracy curve
    axes[1].plot(history['train_acc'], label='Train Acc', color='#FF6B6B', linewidth=2)
    axes[1].plot(history['val_acc'], label='Val Acc', color='#4ECDC4', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[✓] Training curves saved to {save_path}")


def train():
    """Main training function."""
    print("=" * 60)
    print("  Emotion-Aware Object Detection — Training")
    print("=" * 60)
    print(f"  Device: {DEVICE}")
    print(f"  Epochs: {NUM_EPOCHS}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Early Stopping Patience: {PATIENCE}")
    print("=" * 60)

    # Load data
    print("\n[1/4] Loading FER2013 dataset...")
    train_loader, val_loader, test_loader = get_dataloaders()

    # Create model
    print("\n[2/4] Initializing model...")
    model = EmotionCNN().to(DEVICE)
    print(f"  Model parameters: {count_parameters(model):,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    # Training loop
    print("\n[3/4] Training...")
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    best_val_acc = 0.0
    patience_counter = 0
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )

        # Validate
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, DEVICE
        )

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']

        print(
            f"  Epoch {epoch:2d}/{NUM_EPOCHS} │ "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% │ "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% │ "
            f"LR: {current_lr:.6f} │ "
            f"Time: {epoch_time:.1f}s"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'history': history,
            }, EMOTION_MODEL_PATH)
            print(f"  ★ New best model saved! Val Acc: {val_acc:.1f}%")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\n  [!] Early stopping at epoch {epoch} (patience={PATIENCE})")
                break

    total_time = time.time() - start_time
    print(f"\n  Training complete in {total_time / 60:.1f} minutes")
    print(f"  Best validation accuracy: {best_val_acc:.1f}%")

    # Load best model and evaluate on test set
    print("\n[4/4] Evaluating on test set...")
    checkpoint = torch.load(EMOTION_MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])

    test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.1f}%")

    # Save training curves
    plot_training_curves(
        history,
        os.path.join(RESULTS_DIR, "training_curves.png")
    )

    # Save training summary
    summary = {
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'test_loss': test_loss,
        'total_epochs': len(history['train_loss']),
        'total_time_minutes': total_time / 60,
        'model_params': count_parameters(model),
        'device': str(DEVICE),
    }
    summary_path = os.path.join(RESULTS_DIR, "training_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"[✓] Training summary saved to {summary_path}")

    return model, history


if __name__ == "__main__":
    train()
