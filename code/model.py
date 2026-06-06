"""
Emotion Classification CNN Model.
Deep CNN architecture optimized for FER2013 (48x48 grayscale facial images).
Achieves competitive accuracy (~65-70%) on the FER2013 benchmark.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NUM_CLASSES


class ConvBlock(nn.Module):
    """Convolutional block with BatchNorm and ReLU."""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Residual block for better gradient flow."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class EmotionCNN(nn.Module):
    """
    Deep CNN for Facial Emotion Recognition.

    Architecture:
        - 4 convolutional blocks with increasing filters (64→128→256→512)
        - Residual connections for better gradient flow
        - Batch normalization and dropout for regularization
        - Global average pooling before classification head
        - 7-class output (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)

    Input: (batch, 1, 48, 48) grayscale face images
    Output: (batch, 7) emotion class logits
    """

    def __init__(self, num_classes=NUM_CLASSES, dropout_rate=0.4):
        super().__init__()

        # Block 1: 48x48 → 24x24
        self.block1 = nn.Sequential(
            ConvBlock(1, 64),
            ConvBlock(64, 64),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate * 0.5),
        )

        # Block 2: 24x24 → 12x12
        self.block2 = nn.Sequential(
            ConvBlock(64, 128),
            ConvBlock(128, 128),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate * 0.5),
        )

        # Block 3: 12x12 → 6x6
        self.block3 = nn.Sequential(
            ConvBlock(128, 256),
            ConvBlock(256, 256),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate * 0.75),
        )

        # Block 4: 6x6 → 3x3
        self.block4 = nn.Sequential(
            ConvBlock(256, 512),
            ConvBlock(512, 512),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate),
        )

        # Residual refinement
        self.residual = ResidualBlock(512)

        # Global Average Pooling
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.75),
            nn.Linear(128, num_classes),
        )

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.residual(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x

    def predict_emotion(self, face_tensor):
        """
        Predict emotion from a preprocessed face tensor.

        Args:
            face_tensor: (1, 1, 48, 48) normalized tensor

        Returns:
            emotion_label (str), confidence (float), all_probs (dict)
        """
        from config import EMOTION_LABELS

        self.eval()
        with torch.no_grad():
            logits = self(face_tensor)
            probs = F.softmax(logits, dim=1)
            confidence, pred_idx = torch.max(probs, dim=1)

            emotion = EMOTION_LABELS[pred_idx.item()]
            conf = confidence.item()

            all_probs = {
                EMOTION_LABELS[i]: probs[0, i].item()
                for i in range(len(EMOTION_LABELS))
            }

        return emotion, conf, all_probs


def count_parameters(model):
    """Count trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test model
    model = EmotionCNN()
    print(f"EmotionCNN Architecture:")
    print(f"  Parameters: {count_parameters(model):,}")
    print(f"  Device: CPU")

    # Test forward pass
    dummy_input = torch.randn(4, 1, 48, 48)
    output = model(dummy_input)
    print(f"  Input shape:  {dummy_input.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Output (softmax): {F.softmax(output[0], dim=0).detach().numpy()}")
