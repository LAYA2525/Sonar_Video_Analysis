"""
Script 05: Train Phase 1 Model (Sonar Only)
Trains YOLOv8 model on sonar frames only.

Model: YOLOv8n (Nano - lightweight and fast)
Training: Transfer learning from COCO pretrained weights
"""

import os
from ultralytics import YOLO
import torch
import yaml
from pathlib import Path

def train_phase1(dataset_yaml, epochs=100, batch=16, imgsz=640, patience=20):
    """Train Phase 1 model on sonar data only"""
    
    print("="*60)
    print("PHASE 1 TRAINING: SONAR ONLY")
    print("="*60)
    
    # Check CUDA availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load YOLOv8n model
    print("\nInitializing YOLOv8n (Nano) model...")
    model = YOLO('yolov8n.pt')
    
    # Training configuration
    print(f"\nTraining Configuration:")
    print(f"  Architecture: YOLOv8n (Nano)")
    print(f"  Dataset: {dataset_yaml}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch}")
    print(f"  Image size: {imgsz}x{imgsz}")
    print(f"  Patience: {patience} (early stopping)")
    print(f"  Optimizer: AdamW (lr=0.001)")
    print(f"  Device: {device}")
    
    # Create results directory
    output_dir = "results/phase1_sonar_only"
    os.makedirs(output_dir, exist_ok=True)
    
    # Train model
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60 + "\n")
    
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        patience=patience,
        device=device,
        project="results",
        name="phase1_sonar_only",
        exist_ok=True,
        
        # Optimizer settings
        optimizer='AdamW',
        lr0=0.001,
        weight_decay=0.0005,
        
        # Augmentation settings (Ultralytics built-in)
        mosaic=1.0,
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        flipud=0.0,
        fliplr=0.5,
        
        # Other settings
        save=True,
        save_period=10,
        plots=True,
        verbose=True
    )
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    
    # Print final metrics
    print(f"\nValidation Metrics:")
    print(f"  Precision: {results.box.p:.3f}")
    print(f"  Recall: {results.box.r:.3f}")
    print(f"  mAP@0.5: {results.box.map50:.3f}")
    print(f"  mAP@0.5:0.95: {results.box.map:.3f}")
    
    print(f"\nModel saved:")
    print(f"  Best weights: {output_dir}/weights/best.pt")
    print(f"  Last weights: {output_dir}/weights/last.pt")
    
    return model, results

if __name__ == "__main__":
    # Configuration
    DATASET_YAML = "dataset/dataset.yaml"
    EPOCHS = 10
    BATCH_SIZE = 16
    IMAGE_SIZE = 640
    PATIENCE = 20
    
    # Train model
    model, results = train_phase1(
        dataset_yaml=DATASET_YAML,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMAGE_SIZE,
        patience=PATIENCE
    )
