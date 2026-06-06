"""
Demo script — runs emotion-aware detection on a sample video.
Downloads a public domain video and processes it through the pipeline.
"""

import os
import sys
import urllib.request
import cv2
import numpy as np
from tqdm import tqdm

from config import DEMO_DIR, RESULTS_DIR, EMOTION_MODEL_PATH


# Public domain sample videos (people with visible faces)
SAMPLE_VIDEOS = [
    {
        "url": "https://www.pexels.com/download/video/3252128/",
        "filename": "people_walking.mp4",
        "desc": "People walking in public"
    },
    {
        "url": "https://www.pexels.com/download/video/5529539/",
        "filename": "people_talking.mp4",
        "desc": "People talking"
    },
]


def download_sample_video(index=0):
    """Download a sample video for demo purposes."""
    video_info = SAMPLE_VIDEOS[index % len(SAMPLE_VIDEOS)]
    save_path = os.path.join(DEMO_DIR, video_info["filename"])

    if os.path.exists(save_path):
        print(f"[+] Sample video already exists: {save_path}")
        return save_path

    print(f"[*] Downloading sample video: {video_info['desc']}")
    print(f"    URL: {video_info['url']}")

    try:
        req = urllib.request.Request(
            video_info["url"],
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            total_size = int(response.headers.get('content-length', 0))
            with open(save_path, 'wb') as f:
                downloaded = 0
                block_size = 8192
                while True:
                    data = response.read(block_size)
                    if not data:
                        break
                    f.write(data)
                    downloaded += len(data)
                    if total_size > 0:
                        pct = downloaded * 100 / total_size
                        print(f"\r    Progress: {pct:.1f}%", end="")
            print()

        print(f"[+] Downloaded: {save_path}")
        return save_path

    except Exception as e:
        print(f"[!] Download failed: {e}")
        print("[*] Creating synthetic test video with faces...")
        return create_test_video(save_path)


def create_test_video(save_path):
    """Create a test video with sample face images from the dataset."""
    from dataset import download_fer2013
    from config import EMOTION_LABELS

    data = download_fer2013()
    test_images = data['test_images']
    test_labels = data['test_labels']

    # Create a video montage of test faces
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_path, fourcc, 5, (640, 480))

    for i in range(min(100, len(test_images))):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face = test_images[i]
        face_color = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
        face_large = cv2.resize(face_color, (200, 200))

        # Center the face
        y_off, x_off = 140, 220
        frame[y_off:y_off+200, x_off:x_off+200] = face_large

        # Add label
        label = EMOTION_LABELS[test_labels[i]]
        cv2.putText(frame, f"Ground Truth: {label}", (180, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        for _ in range(3):  # 3 frames per image at 5fps = 0.6s per face
            out.write(frame)

    out.release()
    print(f"[+] Test video created: {save_path}")
    return save_path


def run_demo(video_path=None, output_name="demo_output.mp4", max_frames=150):
    """Run the full emotion-aware detection demo."""
    print("=" * 60)
    print("  Emotion-Aware Object Detection — Demo")
    print("=" * 60)

    # Check model exists
    if not os.path.exists(EMOTION_MODEL_PATH):
        print("[!] Emotion model not found. Please run train.py first.")
        sys.exit(1)

    # Get video
    if video_path is None:
        video_path = create_test_video(os.path.join(DEMO_DIR, "test_faces.mp4"))

    output_path = os.path.join(RESULTS_DIR, output_name)

    # Initialize detector
    from detector import EmotionAwareDetector
    detector = EmotionAwareDetector()

    # Process video
    detector.process_video(video_path, output_path, max_frames=max_frames)

    print(f"\n[+] Demo complete! Output: {output_path}")
    return output_path


def run_image_demo():
    """Run demo on sample images from FER2013 test set and save grid."""
    print("[*] Running image demo...")

    if not os.path.exists(EMOTION_MODEL_PATH):
        print("[!] Emotion model not found. Please run train.py first.")
        return

    from dataset import download_fer2013
    from detector import EmotionAwareDetector
    from config import EMOTION_LABELS

    detector = EmotionAwareDetector()
    data = download_fer2013()

    # Pick sample images (one per emotion class)
    samples = []
    for cls_idx in range(7):
        indices = np.where(data['test_labels'] == cls_idx)[0]
        if len(indices) > 0:
            idx = indices[np.random.RandomState(42).randint(0, len(indices))]
            samples.append((data['test_images'][idx], cls_idx))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Create result grid
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for i, (img, true_label) in enumerate(samples):
        if i >= 7:
            break
        # Convert to BGR for detector
        img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img_large = cv2.resize(img_bgr, (200, 200))

        # Classify
        emotion, conf, probs = detector.classify_emotion(img_large)
        true_name = EMOTION_LABELS[true_label]

        # Plot
        axes[i].imshow(img, cmap='gray')
        color = 'green' if emotion == true_name else 'red'
        axes[i].set_title(f"True: {true_name}\nPred: {emotion} ({conf:.0%})",
                         color=color, fontsize=11)
        axes[i].axis('off')

    if len(samples) < 8:
        axes[7].axis('off')

    plt.suptitle("Emotion Classification — Sample Predictions", fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, "sample_predictions.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[+] Sample predictions saved: {save_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run emotion detection demo")
    parser.add_argument("--video", type=str, default=None, help="Path to input video")
    parser.add_argument("--max-frames", type=int, default=150, help="Max frames to process")
    parser.add_argument("--images", action="store_true", help="Run image demo instead")
    args = parser.parse_args()

    if args.images:
        run_image_demo()
    else:
        run_demo(video_path=args.video, max_frames=args.max_frames)
