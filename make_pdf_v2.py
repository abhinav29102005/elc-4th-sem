import os
from fpdf import FPDF

# ==========================================
# CONFIGURATION - EDIT YOUR DETAILS HERE
# ==========================================
STUDENT_NAME = "abhinav"
ROLL_NUMBER = "1024030440"
COURSE_NAME = "ELC 2025-26"
PROJECT_TITLE = "Emotion-Aware\nObject Detection"
# ==========================================

# Paths
BG_IMG = "/home/bigboyaks/.gemini/antigravity/brain/54ba213e-fd69-4a75-aa35-9cd3baaeec56/ppt_background_1780768149934.png"
COVER_IMG = "/home/bigboyaks/.gemini/antigravity/brain/54ba213e-fd69-4a75-aa35-9cd3baaeec56/emotion_ai_cover_1780768162828.png"
ARCH_IMG = "/home/bigboyaks/.gemini/antigravity/brain/54ba213e-fd69-4a75-aa35-9cd3baaeec56/architecture_diagram_1780768174933.png"

RESULTS_DIR = "code/results"
SAMPLE_PREDS = os.path.join(RESULTS_DIR, "sample_predictions.png")
TRAIN_CURVES = os.path.join(RESULTS_DIR, "training_curves.png")
PER_CLASS = os.path.join(RESULTS_DIR, "per_class_metrics.png")
CONFUSION = os.path.join(RESULTS_DIR, "confusion_matrix.png")

class RichPresentationPDF(FPDF):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_auto_page_break(auto=False)
        
    def add_slide(self):
        self.add_page()
        # Add background to fill the A4 landscape (297x210)
        self.image(BG_IMG, x=0, y=0, w=297, h=210)

    def draw_header(self, title):
        self.set_y(15)
        self.set_font("helvetica", "B", 24)
        self.set_text_color(255, 255, 255)
        self.cell(0, 15, title, new_x="LMARGIN", new_y="NEXT", align="L")
        # Draw a line under the title
        self.set_draw_color(0, 204, 255)
        self.set_line_width(1)
        self.line(10, 32, 287, 32)
        self.set_y(40)

    def draw_footer(self, page_no):
        self.set_y(195)
        self.set_font("helvetica", "I", 10)
        self.set_text_color(180, 180, 180)
        self.cell(0, 10, f"{STUDENT_NAME} ({ROLL_NUMBER})  |  Slide {page_no}", align="R")

    def draw_bullets(self, bullets, x=15, y=None, width=267, line_height=8):
        if y is not None:
            self.set_y(y)
        self.set_x(x)
        self.set_font("helvetica", "", 16)
        self.set_text_color(230, 230, 230)
        for bullet in bullets:
            self.set_x(x)
            self.cell(8, line_height, "-", new_x="RIGHT", new_y="TOP")
            self.multi_cell(width - 8, line_height, bullet)
            self.ln(3)

def create_rich_presentation():
    pdf = RichPresentationPDF(orientation='L', unit='mm', format='A4')
    
    # ---------------------------------------------------------
    # Slide 1: Title Slide
    # ---------------------------------------------------------
    pdf.add_slide()
    # Left side: Text
    pdf.set_y(60)
    pdf.set_x(15)
    pdf.set_font("helvetica", "B", 36)
    pdf.set_text_color(0, 204, 255) # Cyan
    pdf.multi_cell(140, 15, PROJECT_TITLE)
    
    pdf.set_y(95)
    pdf.set_x(15)
    pdf.set_font("helvetica", "", 18)
    pdf.set_text_color(255, 255, 255)
    pdf.multi_cell(140, 8, "Real-Time Applications based on Computer Vision")
    
    pdf.set_y(130)
    pdf.set_x(15)
    pdf.set_font("helvetica", "I", 16)
    pdf.set_text_color(200, 200, 200)
    pdf.multi_cell(140, 8, f"Course: {COURSE_NAME}\nSubmitted by:\n{STUDENT_NAME}\nRoll No: {ROLL_NUMBER}")
    
    # Right side: Cover Image
    if os.path.exists(COVER_IMG):
        pdf.image(COVER_IMG, x=150, y=40, w=130, h=130)

    # ---------------------------------------------------------
    # Slide 2: Problem Statement
    # ---------------------------------------------------------
    pdf.add_slide()
    pdf.draw_header("Problem Statement & Objectives")
    bullets = [
        "Goal: Extend traditional object detection to include emotional and social context.",
        "Why?: Modern systems need to understand human interactions, not just locate bounding boxes. Standard object detection (like YOLO) tells us 'what' is there, but fails to capture human intent and feelings.",
        "Applications: Smart surveillance, retail analytics, public safety, and human-computer interaction.",
        "Our Approach: Combine deep learning vision models (YOLOv8 + Custom CNN) to create a hybrid system capable of simultaneously detecting objects and analyzing facial expressions in real-time."
    ]
    pdf.draw_bullets(bullets, y=50, line_height=10)
    pdf.draw_footer(2)

    # ---------------------------------------------------------
    # Slide 3: Proposed Architecture
    # ---------------------------------------------------------
    pdf.add_slide()
    pdf.draw_header("Proposed Architecture")
    pdf.set_font("helvetica", "", 16)
    pdf.set_text_color(230, 230, 230)
    pdf.multi_cell(120, 8, "A unified, three-tier pipeline:\n\n1. YOLOv8 (Ultralytics) for generalized object detection and tracking.\n\n2. OpenCV Haar Cascades for rapid and lightweight face localization.\n\n3. Custom PyTorch Deep CNN for facial emotion classification.")
    
    if os.path.exists(ARCH_IMG):
        pdf.image(ARCH_IMG, x=145, y=50, w=140, h=100)
    pdf.draw_footer(3)

    # ---------------------------------------------------------
    # Slide 4: Dataset Details
    # ---------------------------------------------------------
    pdf.add_slide()
    pdf.draw_header("Dataset Details (FER2013)")
    bullets = [
        "Dataset: FER2013 (Facial Expression Recognition 2013).",
        "Scope: ~35,000 real-world, non-synthetic facial images.",
        "Format: 48x48 pixel grayscale faces.",
        "Classes (7): Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral."
    ]
    pdf.draw_bullets(bullets, y=50, width=130)
    
    if os.path.exists(SAMPLE_PREDS):
        pdf.image(SAMPLE_PREDS, x=150, y=40, w=135)
    pdf.draw_footer(4)

    # ---------------------------------------------------------
    # Slide 5: Custom Emotion CNN
    # ---------------------------------------------------------
    pdf.add_slide()
    pdf.draw_header("Custom Emotion CNN Architecture")
    bullets = [
        "Built entirely in PyTorch without using pre-trained weights to demonstrate fundamental Deep Learning skills.",
        "4 Convolutional Blocks: Extracting hierarchical features from 64 up to 512 channels.",
        "Residual Connections: Added to bypass layers and improve gradient flow through the deep network.",
        "Regularization: Global Average Pooling (GAP), Batch Normalization, and extensive Dropout (up to 75%) to prevent overfitting on the complex FER2013 dataset.",
        "Output: Fully connected classifier yielding probabilities for the 7 emotion classes."
    ]
    pdf.draw_bullets(bullets, y=50, line_height=9)
    pdf.draw_footer(5)

    # ---------------------------------------------------------
    # Slide 6: Training Methodology & Curves
    # ---------------------------------------------------------
    pdf.add_slide()
    pdf.draw_header("Training Methodology & Convergence")
    bullets = [
        "Optimization: Adam optimizer with weight decay (1e-4).",
        "Scheduler: ReduceLROnPlateau drops learning rate by 0.5x on stagnation.",
        "Data Augmentation: Random rotations, horizontal flips, and affine translations."
    ]
    pdf.draw_bullets(bullets, y=45, width=267, line_height=8)
    
    if os.path.exists(TRAIN_CURVES):
        pdf.image(TRAIN_CURVES, x=45, y=90, w=200)
    pdf.draw_footer(6)

    # ---------------------------------------------------------
    # Slide 7: Inference Pipeline
    # ---------------------------------------------------------
    pdf.add_slide()
    pdf.draw_header("The Unified Inference Pipeline")
    bullets = [
        "Step 1: Frame captured from Video/Webcam.",
        "Step 2: YOLOv8 detects objects (cars, backpacks, ties) and extracts bounding boxes.",
        "Step 3: Haar Cascade isolates human faces efficiently.",
        "Step 4: The face ROI is converted to grayscale, resized to 48x48, normalized, and passed to the Custom CNN.",
        "Step 5: Visual annotations (bounding boxes + probability bar charts) are rendered via OpenCV in real-time."
    ]
    pdf.draw_bullets(bullets, y=55, line_height=12)
    pdf.draw_footer(7)

    # ---------------------------------------------------------
    # Slide 8: Performance Evaluation
    # ---------------------------------------------------------
    pdf.add_slide()
    pdf.draw_header("Performance Evaluation Metrics")
    bullets = [
        "Metrics tracked: Accuracy, Precision, Recall, and F1-Score.",
        "The model automatically generates Confusion Matrices to analyze common misclassifications (e.g., distinguishing 'Sad' vs 'Neutral')."
    ]
    pdf.draw_bullets(bullets, y=45, width=267, line_height=8)
    
    if os.path.exists(PER_CLASS):
        pdf.image(PER_CLASS, x=15, y=85, w=120)
    if os.path.exists(CONFUSION):
        pdf.image(CONFUSION, x=145, y=85, w=140)
    pdf.draw_footer(8)

    # ---------------------------------------------------------
    # Slide 9: Demo & Results
    # ---------------------------------------------------------
    pdf.add_slide()
    pdf.draw_header("Demonstration & Results")
    bullets = [
        "A complete demo script ('demo.py') is provided to test the pipeline on public domain videos and test images.",
        "The system achieves real-time capability (>24 FPS) by pairing the lightweight YOLOv8 Nano with the optimized Emotion CNN.",
        "Multi-face and multi-object simultaneous tracking is fully supported.",
        "Please see 'demo_output.mp4' in the results folder for the full working demonstration."
    ]
    pdf.draw_bullets(bullets, y=60, line_height=12)
    pdf.draw_footer(9)

    # ---------------------------------------------------------
    # Slide 10: Conclusion
    # ---------------------------------------------------------
    pdf.add_slide()
    pdf.draw_header("Conclusion & Future Scope")
    bullets = [
        "Conclusion: We successfully integrated deep learning vision models to create a context-aware system, relying purely on real-world datasets without synthetic data generation. The unified architecture successfully bridges spatial localization with emotional context.",
        "Future Scope:",
        "  - Deploying on Edge Devices (Raspberry Pi/Jetson Nano) using quantization techniques (TensorRT).",
        "  - Upgrading the face detector from Haar Cascades to MTCNN or RetinaFace to handle extreme facial angles and occlusion.",
        "  - Integrating temporal analysis (LSTMs) to track emotion changes over time."
    ]
    pdf.draw_bullets(bullets, y=60, line_height=10)
    pdf.draw_footer(10)

    pdf.output("Emotion_Aware_Object_Detection_Presentation.pdf")
    print("PDF Presentation successfully created as Emotion_Aware_Object_Detection_Presentation.pdf")

if __name__ == "__main__":
    create_rich_presentation()
