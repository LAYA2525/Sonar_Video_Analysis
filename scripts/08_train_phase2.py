"""
Script 08: Train Phase 2 Model (Sonar + Top-View)
Fine-tunes YOLOv8 model on merged dataset (sonar + optical images).

Model: YOLOv8n fine-tuned from Phase 1
Training: Transfer learning from Phase 1 best weights
"""

import os
from ultralytics import YOLO
import torch
from pathlib import Path

def train_phase2(dataset_yaml, phase1_weights, epochs=100, batch=16, imgsz=640, patience=20):
    """Train Phase 2 model on sonar + top-view data"""
    
    print("="*60)
    print("PHASE 2 TRAINING: SONAR + TOP-VIEW")
    print("="*60)
    
    # Check CUDA availability
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load Phase 1 best model for fine-tuning
    print(f"\nLoading Phase 1 model for fine-tuning...")
    print(f"  Weights: {phase1_weights}")
    
    if os.path.exists(phase1_weights):
        model = YOLO(phase1_weights)
        print("  ✓ Loaded Phase 1 weights")
    else:
        print(f"  ⚠ Phase 1 weights not found, using pretrained YOLOv8n")
        model = YOLO('yolov8n.pt')
    
    # Training configuration
    print(f"\nTraining Configuration:")
    print(f"  Architecture: YOLOv8n (fine-tuned from Phase 1)")
    print(f"  Dataset: {dataset_yaml}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch}")
    print(f"  Image size: {imgsz}x{imgsz}")
    print(f"  Patience: {patience} (early stopping)")
    print(f"  Optimizer: AdamW (lr=0.001)")
    print(f"  Device: {device}")
    
    # Create results directory
    output_dir = "results/phase2_sonar_topview"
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
        name="phase2_sonar_topview",
        exist_ok=True,
        
        # Optimizer settings
        optimizer='AdamW',
        lr0=0.001,
        weight_decay=0.0005,
        
        # Augmentation settings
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
    DATASET_YAML = "dataset_merged/dataset.yaml"
    PHASE1_WEIGHTS = "results/phase1_sonar_only/weights/best.pt"
    EPOCHS = 20
    BATCH_SIZE = 16
    IMAGE_SIZE = 640
    PATIENCE = 20
    
    # Train model
    model, results = train_phase2(
        dataset_yaml=DATASET_YAML,
        phase1_weights=PHASE1_WEIGHTS,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMAGE_SIZE,
        patience=PATIENCE
    )
