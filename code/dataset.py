"""
Dataset module for loading and preprocessing FER2013.
Downloads from HuggingFace datasets and creates PyTorch DataLoaders.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from config import (
    DATA_DIR, BATCH_SIZE, IMG_SIZE, EMOTION_LABELS, DEVICE
)


class FER2013Dataset(Dataset):
    """PyTorch Dataset for FER2013 emotion recognition data."""

    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]  # numpy array (48, 48)
        label = self.labels[idx]

        # Convert to PIL Image for transforms
        image = Image.fromarray(image.astype(np.uint8), mode='L')

        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)

        return image, label


def download_fer2013():
    """
    Download FER2013 dataset from HuggingFace.
    Returns train, validation, and test splits as numpy arrays.
    """
    print("=" * 60)
    print("  Downloading FER2013 Dataset from HuggingFace")
    print("=" * 60)

    cache_path = os.path.join(DATA_DIR, "fer2013_cache.npz")

    # Check if already cached locally
    if os.path.exists(cache_path):
        print(f"[✓] Loading cached dataset from {cache_path}")
        data = np.load(cache_path, allow_pickle=True)
        return {
            "train_images": data["train_images"],
            "train_labels": data["train_labels"],
            "val_images": data["val_images"],
            "val_labels": data["val_labels"],
            "test_images": data["test_images"],
            "test_labels": data["test_labels"],
        }

    try:
        from datasets import load_dataset

        print("[*] Downloading from HuggingFace datasets...")
        dataset = load_dataset("Aaryan333/fer2013_train_publicTest_privateTest")

        # Process training data
        train_data = dataset["train"]
        test_data = dataset["privateTest"] # Using privateTest as test
        val_data = dataset["publicTest"] # Using publicTest as validation

        print(f"[*] Processing {len(train_data)} training samples...")
        train_images = []
        train_labels = []
        for sample in tqdm(train_data, desc="Processing train"):
            pixels = np.array(sample["image"].convert('L'), dtype=np.uint8)
            train_images.append(pixels)
            train_labels.append(sample["label"])

        train_images = np.array(train_images)
        train_labels = np.array(train_labels)

        print(f"[*] Processing {len(val_data)} validation samples...")
        val_images = []
        val_labels = []
        for sample in tqdm(val_data, desc="Processing val"):
            pixels = np.array(sample["image"].convert('L'), dtype=np.uint8)
            val_images.append(pixels)
            val_labels.append(sample["label"])

        val_images = np.array(val_images)
        val_labels = np.array(val_labels)

        print(f"[*] Processing {len(test_data)} test samples...")
        test_images = []
        test_labels = []
        for sample in tqdm(test_data, desc="Processing test"):
            pixels = np.array(sample["image"].convert('L'), dtype=np.uint8)
            test_images.append(pixels)
            test_labels.append(sample["label"])

        test_images = np.array(test_images)
        test_labels = np.array(test_labels)
        # We use the provided publicTest as val_images directly
        
        # Cache for future use
        np.savez_compressed(
            cache_path,
            train_images=train_images,
            train_labels=train_labels,
            val_images=val_images,
            val_labels=val_labels,
            test_images=test_images,
            test_labels=test_labels,
        )
        print(f"[✓] Dataset cached at {cache_path}")

        result = {
            "train_images": train_images,
            "train_labels": train_labels,
            "val_images": val_images,
            "val_labels": val_labels,
            "test_images": test_images,
            "test_labels": test_labels,
        }

    except Exception as e:
        print(f"\n[!] HuggingFace download failed: {e}")
        print("[!] Attempting alternative download method...")
        result = _download_fer2013_csv()

    # Print dataset statistics
    print("\n" + "─" * 40)
    print("  Dataset Statistics")
    print("─" * 40)
    print(f"  Train:      {len(result['train_images']):,} samples")
    print(f"  Validation: {len(result['val_images']):,} samples")
    print(f"  Test:       {len(result['test_images']):,} samples")
    print(f"  Image size: {IMG_SIZE}x{IMG_SIZE} (grayscale)")
    print(f"  Classes:    {EMOTION_LABELS}")

    # Print class distribution
    for split_name in ["train", "val", "test"]:
        labels = result[f"{split_name}_labels"]
        print(f"\n  {split_name.capitalize()} distribution:")
        for i, name in enumerate(EMOTION_LABELS):
            count = np.sum(labels == i)
            pct = 100.0 * count / len(labels)
            print(f"    {name:>10s}: {count:5d} ({pct:5.1f}%)")

    return result


def _download_fer2013_csv():
    """Fallback: Download FER2013 from alternative sources."""
    import urllib.request
    import csv

    csv_path = os.path.join(DATA_DIR, "fer2013.csv")

    if not os.path.exists(csv_path):
        print("\n[!] FER2013 CSV not found.")
        print("[!] Please download fer2013.csv from:")
        print("    https://www.kaggle.com/datasets/msambare/fer2013")
        print(f"    Place it at: {csv_path}")
        raise FileNotFoundError(f"FER2013 CSV not found at {csv_path}")

    print(f"[*] Loading FER2013 from CSV: {csv_path}")

    images = {"Training": [], "PublicTest": [], "PrivateTest": []}
    labels = {"Training": [], "PublicTest": [], "PrivateTest": []}

    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in tqdm(reader, desc="Reading CSV"):
            pixels = np.array(row["pixels"].split(), dtype=np.uint8).reshape(48, 48)
            usage = row["Usage"]
            images[usage].append(pixels)
            labels[usage].append(int(row["emotion"]))

    train_images = np.array(images["Training"])
    train_labels = np.array(labels["Training"])

    # Use PublicTest as validation
    val_images = np.array(images["PublicTest"])
    val_labels = np.array(labels["PublicTest"])

    # Use PrivateTest as test
    test_images = np.array(images["PrivateTest"])
    test_labels = np.array(labels["PrivateTest"])

    cache_path = os.path.join(DATA_DIR, "fer2013_cache.npz")
    np.savez_compressed(
        cache_path,
        train_images=train_images, train_labels=train_labels,
        val_images=val_images, val_labels=val_labels,
        test_images=test_images, test_labels=test_labels,
    )

    return {
        "train_images": train_images, "train_labels": train_labels,
        "val_images": val_images, "val_labels": val_labels,
        "test_images": test_images, "test_labels": test_labels,
    }


def get_transforms(train=True):
    """Get data augmentation transforms for training or evaluation."""
    if train:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])


def get_dataloaders():
    """
    Download FER2013 and create PyTorch DataLoaders.
    Returns train_loader, val_loader, test_loader.
    """
    data = download_fer2013()

    train_dataset = FER2013Dataset(
        data["train_images"], data["train_labels"],
        transform=get_transforms(train=True)
    )
    val_dataset = FER2013Dataset(
        data["val_images"], data["val_labels"],
        transform=get_transforms(train=False)
    )
    test_dataset = FER2013Dataset(
        data["test_images"], data["test_labels"],
        transform=get_transforms(train=False)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test dataset loading
    data = download_fer2013()
    print(f"\n[✓] Dataset loaded successfully!")
    print(f"    Train shape: {data['train_images'].shape}")
    print(f"    Val shape:   {data['val_images'].shape}")
    print(f"    Test shape:  {data['test_images'].shape}")
