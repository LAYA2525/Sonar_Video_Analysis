"""
Script 04: Data Augmentation
Applies OpenCV-based augmentation techniques to expand the training dataset.

Augmentation Techniques:
1. Horizontal flip (50% probability)
2. Brightness adjustment (±20%)
3. Contrast adjustment (±20%)
4. Gaussian noise (σ=10)
5. Rotation (±10 degrees)
6. Gaussian blur (kernel=3)
7. Combined transformations

Multiplier: 3x (each original image generates 3 augmented versions)
"""

import cv2
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
import random

def augment_image_and_bbox(image, bbox_yolo):
    """Apply random augmentation to image and adjust bounding box"""
    
    h, w = image.shape[:2]
    augmented = image.copy()
    aug_bbox = bbox_yolo.copy()
    
    # Parse YOLO bbox (class_id, x_center, y_center, width, height)
    class_id = int(aug_bbox[0])
    cx, cy, bw, bh = aug_bbox[1:5]
    
    # Random augmentation selection
    aug_type = random.choice([0, 1, 2, 3, 4, 5, 6])
    
    # 1. Horizontal flip (50% probability)
    if aug_type == 0 and random.random() < 0.5:
        augmented = cv2.flip(image, 1)
        cx = 1.0 - cx  # Mirror x-coordinate
    
    # 2. Brightness adjustment (±20%)
    elif aug_type == 1:
        factor = random.uniform(0.8, 1.2)
        augmented = cv2.convertScaleAbs(image, alpha=factor, beta=0)
    
    # 3. Contrast adjustment (±20%)
    elif aug_type == 2:
        factor = random.uniform(0.8, 1.2)
        mean = np.mean(image)
        augmented = cv2.convertScaleAbs(image, alpha=factor, beta=(1-factor)*mean)
    
    # 4. Gaussian noise (σ=10)
    elif aug_type == 3:
        noise = np.random.normal(0, 10, image.shape).astype(np.uint8)
        augmented = cv2.add(image, noise)
    
    # 5. Rotation (±10 degrees)
    elif aug_type == 4:
        angle = random.uniform(-10, 10)
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        augmented = cv2.warpAffine(image, M, (w, h))
        
        # Transform bbox center
        cx_px = cx * w
        cy_px = cy * h
        cos_a = np.cos(np.radians(angle))
        sin_a = np.sin(np.radians(angle))
        cx_new = cos_a * (cx_px - center[0]) - sin_a * (cy_px - center[1]) + center[0]
        cy_new = sin_a * (cx_px - center[0]) + cos_a * (cy_px - center[1]) + center[1]
        cx = cx_new / w
        cy = cy_new / h
    
    # 6. Gaussian blur (kernel=3)
    elif aug_type == 5:
        augmented = cv2.GaussianBlur(image, (3, 3), 0)
    
    # 7. Combined transformations
    elif aug_type == 6:
        # Brightness + contrast
        factor_bright = random.uniform(0.9, 1.1)
        factor_contrast = random.uniform(0.9, 1.1)
        augmented = cv2.convertScaleAbs(image, alpha=factor_contrast, beta=factor_bright*10)
    
    # Update YOLO bbox
    aug_bbox[1:5] = [cx, cy, bw, bh]
    
    return augmented, aug_bbox

def augment_dataset(dataset_dir, multiplier=3):
    """Augment training dataset with multiple variations"""
    
    train_images_dir = os.path.join(dataset_dir, 'train', 'images')
    train_labels_dir = os.path.join(dataset_dir, 'train', 'labels')
    
    # Get all training images
    image_files = sorted([f for f in os.listdir(train_images_dir) if f.endswith('.jpg')])
    original_count = len(image_files)
    
    print(f"Augmenting training dataset...")
    print(f"  Original images: {original_count}")
    print(f"  Multiplier: {multiplier}x")
    print(f"  Expected total: {original_count * (1 + multiplier)}")
    print(f"\nAugmentation techniques:")
    print("  1. Horizontal flip (50% prob)")
    print("  2. Brightness ±20%")
    print("  3. Contrast ±20%")
    print("  4. Gaussian noise (σ=10)")
    print("  5. Rotation ±10°")
    print("  6. Gaussian blur (k=3)")
    print("  7. Combined transforms\n")
    
    augmented_count = 0
    
    for img_file in tqdm(image_files, desc="Augmenting"):
        # Read image
        img_path = os.path.join(train_images_dir, img_file)
        image = cv2.imread(img_path)
        if image is None:
            continue
        
        # Read corresponding label
        label_file = img_file.replace('.jpg', '.txt')
        label_path = os.path.join(train_labels_dir, label_file)
        
        if not os.path.exists(label_path):
            continue
        
        with open(label_path, 'r') as f:
            bbox_lines = f.readlines()
        
        # Generate augmented versions
        for aug_idx in range(multiplier):
            for bbox_line in bbox_lines:
                bbox_data = list(map(float, bbox_line.strip().split()))
                
                # Augment
                aug_image, aug_bbox = augment_image_and_bbox(image, bbox_data)
                
                # Save augmented image
                aug_img_file = img_file.replace('.jpg', f'_aug{aug_idx+1}.jpg')
                aug_img_path = os.path.join(train_images_dir, aug_img_file)
                cv2.imwrite(aug_img_path, aug_image)
                
                # Save augmented label
                aug_label_file = label_file.replace('.txt', f'_aug{aug_idx+1}.txt')
                aug_label_path = os.path.join(train_labels_dir, aug_label_file)
                with open(aug_label_path, 'w') as f:
                    f.write(f"{int(aug_bbox[0])} {aug_bbox[1]:.6f} {aug_bbox[2]:.6f} {aug_bbox[3]:.6f} {aug_bbox[4]:.6f}\n")
                
                augmented_count += 1
                break  # Only process first bbox per image
    
    # Count final images
    final_count = len([f for f in os.listdir(train_images_dir) if f.endswith('.jpg')])
    
    print(f"\n✓ Augmentation complete!")
    print(f"  Original: {original_count} images")
    print(f"  Augmented: {augmented_count} images")
    print(f"  Total: {final_count} images")

if __name__ == "__main__":
    # Configuration
    DATASET_DIR = "dataset"
    MULTIPLIER = 3
    
    # Augment dataset
    augment_dataset(DATASET_DIR, MULTIPLIER)
