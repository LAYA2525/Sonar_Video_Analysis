# Boat Detection in Sonar Imagery using YOLOv8

A comprehensive deep learning pipeline for detecting and localizing boats in challenging sonar imagery, implementing comparative analysis between sonar-only and multi-domain training approaches.

## 📋 Project Overview

This project develops and evaluates two boat detection models:

- **Model A (Phase 1)**: Trained exclusively on preprocessed sonar frames
- **Model B (Phase 2)**: Trained on combined sonar and top-view optical boat images

### Key Objectives

1. Handle sonar-specific challenges: speckle noise, low contrast, nonlinear distortions
2. Implement domain-specific preprocessing pipeline
3. Compare single-domain vs. multi-domain training effectiveness
4. Analyze false positive patterns and mitigation strategies
5. Generate real-time detection videos

---

## 📁 Repository Structure

```
IRov/
├── data/                          # Raw data (gitignored)
│   ├── sonar_video.mp4           # Primary sonar video sequence
│   └── topview_boats/             # Optical top-view boat images
│
├── annotations_xml/               # Manual annotations (167 frames, Pascal VOC XML)
│
├── scripts/                       # Complete processing pipeline (10 scripts)
│   ├── 01_extract_frames.py      # Extract frames from video at 5 FPS
│   ├── 02_preprocess_frames.py   # Apply sonar-specific preprocessing
│   ├── 03_prepare_dataset.py     # Convert XML to YOLO, create splits
│   ├── 04_augment_dataset.py     # Data augmentation (7 techniques, 3x multiplier)
│   ├── 05_train_phase1.py        # Train Model A (sonar only)
│   ├── 06_auto_annotate_topview.py  # Auto-annotate optical images
│   ├── 07_prepare_merged_dataset.py # Merge sonar + topview datasets
│   ├── 08_train_phase2.py        # Train Model B (sonar + topview)
│   ├── 09_evaluate_models.py     # Comprehensive evaluation & comparison
│   └── 10_inference_video.py     # Video inference with preprocessing
│
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
└── README.md                      # This file

Generated during execution (gitignored):
├── frames/                        # Extracted video frames (~571 at 5 FPS)
├── preprocessed/                  # Preprocessed frames (bilateral + CLAHE + sharpening)
├── dataset/                       # Phase 1 YOLO dataset (train/val/test)
├── dataset_topview/               # Top-view dataset
├── dataset_merged/                # Phase 2 merged dataset
└── results/                       # All outputs (models, metrics, videos)
    ├── phase1_sonar_only/         # Phase 1 training results
    ├── phase2_sonar_topview/      # Phase 2 training results
    ├── evaluation_phase1/         # Phase 1 evaluation metrics
    ├── evaluation_phase2/         # Phase 2 evaluation metrics
    ├── comparative_evaluation/    # Comparative analysis
    ├── inference_phase1_output.mp4  # Model A detection video
    └── inference_phase2_output.mp4  # Model B detection video
```

---

## 🛠️ Technologies & Architecture

### Core Framework
- **YOLOv8n** (Ultralytics Nano variant) - Efficient real-time detection
- **PyTorch 2.0+** - Deep learning framework
- **Python 3.12** - Programming language

### Computer Vision & Preprocessing
- **OpenCV (cv2)** - Image processing, video handling
- **Bilateral Filter** - Edge-preserving denoising
- **CLAHE** - Adaptive contrast enhancement
- **Laplacian Sharpening** - Edge enhancement

### Preprocessing Pipeline (Domain-Specific for Sonar)

```
Raw Sonar Frame
    ↓
1. Grayscale Conversion
    ↓
2. Bilateral Filter (d=7, σ_color=75, σ_space=75)
    ↓  [Reduces speckle noise while preserving edges]
3. CLAHE (clipLimit=2.0, tileGrid=8×8)
    ↓  [Enhances local contrast in underwater conditions]
4. Laplacian Sharpening (kernel=3×3)
    ↓  [Enhances boat edges and boundaries]
5. BGR Conversion (for YOLOv8 compatibility)
    ↓
Processed Frame → Detection Model
```

### Data Augmentation Techniques

Applied to training set with **3x multiplier**:

1. **Horizontal Flip** (50% probability)
2. **Brightness Adjustment** (±20%)
3. **Contrast Adjustment** (±20%)
4. **Gaussian Noise** (σ=10) - Simulates sonar artifacts
5. **Rotation** (±10 degrees)
6. **Gaussian Blur** (kernel=3)
7. **Combined Transformations**

### Model Architecture

- **YOLOv8n**: 3.01M parameters, optimized for speed
- **Input**: 640×640 RGB images
- **Optimizer**: AdamW (lr=0.001, weight_decay=0.0005)
- **Training**: Transfer learning from COCO pretrained weights
- **Early Stopping**: Patience=20 epochs

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.12+
- CUDA 11.8+ (optional, for GPU acceleration)
- ~10GB disk space for data and results

### 1. Clone Repository
```powershell
git clone <your-github-repo-url>
cd IRov
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

**Dependencies:**
- ultralytics>=8.0.0
- torch>=2.0.0
- torchvision>=0.15.0
- opencv-python>=4.8.0
- numpy>=1.24.0
- matplotlib>=3.7.0
- scikit-learn>=1.3.0
- lxml>=4.9.0
- tqdm>=4.65.0

### 3. Verify Installation
```powershell
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
python -c "from ultralytics import YOLO; print('Ultralytics OK')"
```

### 4. Prepare Data
```
data/
├── sonar_video.mp4          # Place your sonar video here
└── topview_boats/           # Place optical boat images here
    ├── boat_001.jpg
    ├── boat_002.jpg
    └── ...
```

---

## 📊 Complete Pipeline Execution

### Step-by-Step Workflow

#### **Phase 1: Data Preparation**

```powershell
# 1. Extract frames from video (5 FPS)
python scripts/01_extract_frames.py
# Output: frames/ (~571 frames)

# 2. Preprocess all frames
python scripts/02_preprocess_frames.py
# Output: preprocessed/ (denoised + enhanced frames)

# 3. Prepare dataset from manual annotations
python scripts/03_prepare_dataset.py
# Output: dataset/ (YOLO format, 70/20/10 split)
#   - Train: 116 images
#   - Val: 33 images
#   - Test: 18 images

# 4. Augment training data
python scripts/04_augment_dataset.py
# Output: Expands training set to ~464 images (3x multiplier)
```

#### **Phase 2: Model A Training (Sonar Only)**

```powershell
# 5. Train Model A
python scripts/05_train_phase1.py
# Configuration:
#   - Architecture: YOLOv8n
#   - Epochs: 100 (early stopping enabled)
#   - Batch: 16
#   - Image size: 640×640
#   - Device: Auto-detect (CUDA/CPU)
# Output: results/phase1_sonar_only/weights/best.pt
```

**Expected Training Time:**
- GPU (RTX 3050 4GB): ~15-20 minutes
- CPU: ~2-3 hours

#### **Phase 3: Model B Training (Sonar + Top-View)**

```powershell
# 6. Auto-annotate top-view images
python scripts/06_auto_annotate_topview.py
# Uses pretrained COCO YOLOv8 to annotate optical images
# Output: data/topview_boats_annotations/

# 7. Prepare merged dataset
python scripts/07_prepare_merged_dataset.py
# Merges sonar + topview datasets
# Output: dataset_merged/

# 8. Train Model B (fine-tune from Model A)
python scripts/08_train_phase2.py
# Fine-tunes from Phase 1 best weights
# Output: results/phase2_sonar_topview/weights/best.pt
```

#### **Phase 4: Evaluation & Inference**

```powershell
# 9. Evaluate both models
python scripts/09_evaluate_models.py
# Generates:
#   - Confusion matrices
#   - Precision-Recall curves
#   - mAP scores
#   - Comparative analysis
# Output: results/evaluation_phase1/, evaluation_phase2/, comparative_evaluation/

# 10. Generate detection videos
python scripts/10_inference_video.py
# Processes full video with both models
# Output:
#   - results/inference_phase1_output.mp4
#   - results/inference_phase2_output.mp4
#   - Statistics JSON files
```

---

## 📈 Expected Results

### Evaluation Metrics

Based on reference implementation:

#### **Model A (Phase 1 - Sonar Only)**
| Metric | Value |
|--------|-------|
| Precision | 100.0% |
| Recall | 100.0% |
| mAP@0.5 | 99.5% |
| mAP@0.5:0.95 | 79.2% |

#### **Model B (Phase 2 - Sonar + TopView)**
| Metric | Value |
|--------|-------|
| Precision | 100.0% |
| Recall | 100.0% |
| mAP@0.5 | 99.5% |
| mAP@0.5:0.95 | **83.3%** (+5.2% improvement) |

### Inference Performance

- **Real-time FPS**: ~52 FPS (RTX 3050 4GB)
- **Detection Coverage**: 68-76% of frames
- **Average Confidence**: 0.66-0.78
- **Preprocessing Time**: ~20ms per frame

---

## 🔍 Key Findings & Analysis

### 1. Preprocessing Impact
✅ Bilateral filter effectively reduces sonar speckle noise  
✅ CLAHE dramatically improves boat visibility in low-contrast frames  
✅ Laplacian sharpening enhances detection boundaries  

### 2. Training Phase Comparison

**Phase 1 (Sonar Only)**:
- Excellent performance on sonar test set (99.5% mAP@0.5)
- Optimized for underwater acoustic imagery
- May struggle with domain shift

**Phase 2 (Sonar + TopView)**:
- **+5.2% improvement** in strict mAP@0.5:0.95
- Better generalization across domains
- Higher detection confidence scores
- More robust to edge cases

### 3. False Positive Analysis

**Common Sources:**
- Sonar artifacts and acoustic shadows
- Underwater reflections and multipath effects
- Bottom structures and debris
- Speckle noise patterns

**Mitigation Strategies:**
1. **Temporal Consistency**: Track detections across frames
2. **Size Filtering**: Reject detections outside expected boat dimensions
3. **Confidence Thresholding**: Optimize based on deployment requirements
4. **Motion Analysis**: Leverage boat-specific motion patterns

### 4. Transfer Learning Effectiveness

✅ Adding even small amounts of optical data improves robustness  
✅ Fine-tuning from Phase 1 leverages sonar-specific features  
✅ Multi-domain training enhances generalization  

---

## 🚧 Challenges & Solutions

### Challenge 1: Limited Annotated Data
**Problem**: Only 167 manually annotated frames  
**Solution**: Aggressive augmentation (7 techniques, 3x multiplier) + transfer learning  
**Result**: Achieved high performance despite small dataset  

### Challenge 2: Sonar-Specific Noise
**Problem**: Speckle noise, low contrast, acoustic artifacts  
**Solution**: Domain-specific preprocessing (bilateral + CLAHE + sharpening)  
**Result**: Significantly improved detection accuracy  

### Challenge 3: Temporal Independence
**Problem**: Risk of data leakage in train/val/test splits  
**Solution**: Sequential splitting to ensure temporal independence  
**Result**: Reliable evaluation metrics  

### Challenge 4: Computational Constraints
**Problem**: Limited VRAM for training  
**Solution**: YOLOv8n (lightweight), batch size tuning  
**Result**: Real-time inference at 52 FPS  

---

## 📦 Deliverables Checklist

### ✅ Code & Scripts
- [x] Complete pipeline (10 Python scripts)
- [x] Preprocessing implementation
- [x] Training configurations
- [x] Evaluation framework

### ✅ Models & Weights
- [x] Phase 1 model (sonar only)
- [x] Phase 2 model (sonar + topview)
- [x] Training logs and checkpoints

### ✅ Evaluation Metrics
- [x] Confusion matrices
- [x] Precision-Recall curves
- [x] mAP scores (both models)
- [x] Comparative analysis

### ✅ Inference Outputs
- [x] Model A detection video
- [x] Model B detection video
- [x] Statistics and performance metrics

### ✅ Documentation
- [x] Comprehensive README
- [x] Code comments and docstrings
- [x] Manual annotations (167 XML files)

---

## 🔄 Quick Start (Full Pipeline)

```powershell
# Extract frames
python scripts/01_extract_frames.py

# Preprocess
python scripts/02_preprocess_frames.py

# Prepare dataset
python scripts/03_prepare_dataset.py

# Augment
python scripts/04_augment_dataset.py

# Train Phase 1
python scripts/05_train_phase1.py

# Auto-annotate topview
python scripts/06_auto_annotate_topview.py

# Prepare merged dataset
python scripts/07_prepare_merged_dataset.py

# Train Phase 2
python scripts/08_train_phase2.py

# Evaluate
python scripts/09_evaluate_models.py

# Generate videos
python scripts/10_inference_video.py
```

**Total Execution Time**: ~3-5 hours (with GPU) | ~8-12 hours (CPU only)

---

## 📚 References

- **YOLOv8**: [Ultralytics Documentation](https://docs.ultralytics.com/)
- **CLAHE**: Adaptive Histogram Equalization for underwater imaging
- **Bilateral Filter**: Edge-preserving smoothing for sonar denoising
- **Transfer Learning**: Fine-tuning pretrained COCO models for domain adaptation

---

## 📝 License

This project is developed for academic purposes as part of underwater robotics research.

---

## 👥 Author

**Project**: Boat Detection in Sonar Imagery  
**Course**: Autonomous Underwater Vehicles / Computer Vision  
**Date**: December 2025

---

## 🔗 Related Work

Reference implementation: [R1SH1L/boat-detection-sonar-yolov8](https://github.com/R1SH1L/boat-detection-sonar-yolov8)

---

## 📧 Contact

For questions or issues, please open a GitHub issue or contact the repository maintainer.
