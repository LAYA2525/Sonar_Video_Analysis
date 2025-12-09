"""
Script 02: Preprocess Sonar Frames
Applies domain-specific preprocessing to enhance sonar image quality.

Preprocessing Pipeline:
1. Grayscale conversion
2. Bilateral filter (edge-preserving denoising)
3. CLAHE (Contrast Limited Adaptive Histogram Equalization)
4. Laplacian sharpening
5. BGR conversion (for YOLOv8 compatibility)
"""

import cv2
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

def preprocess_sonar_frame(image):
    """Apply sonar-specific preprocessing pipeline"""
    
    # 1. Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    
    # 2. Bilateral filter - edge-preserving denoising
    # d=7: diameter of pixel neighborhood
    # sigmaColor=75: filter sigma in color space
    # sigmaSpace=75: filter sigma in coordinate space
    denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=75, sigmaSpace=75)
    
    # 3. CLAHE - adaptive histogram equalization
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    # 4. Laplacian sharpening
    laplacian = cv2.Laplacian(enhanced, cv2.CV_64F, ksize=3)
    laplacian = np.uint8(np.absolute(laplacian))
    sharpened = cv2.addWeighted(enhanced, 1.5, laplacian, -0.5, 0)
    
    # 5. Convert back to BGR (3-channel) for YOLOv8
    result = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    
    return result

def preprocess_all_frames(input_dir, output_dir):
    """Preprocess all frames in the input directory"""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image files
    image_files = sorted([f for f in os.listdir(input_dir) if f.endswith(('.jpg', '.png'))])
    
    print(f"Preprocessing {len(image_files)} frames...")
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")
    print("\nPreprocessing pipeline:")
    print("  1. Grayscale conversion")
    print("  2. Bilateral filter (d=7, σ_color=75, σ_space=75)")
    print("  3. CLAHE (clipLimit=2.0, tileGrid=8x8)")
    print("  4. Laplacian sharpening")
    print("  5. BGR conversion\n")
    
    # Process each frame
    for filename in tqdm(image_files, desc="Processing"):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        # Read image
        image = cv2.imread(input_path)
        if image is None:
            print(f"Warning: Could not read {filename}")
            continue
        
        # Preprocess
        processed = preprocess_sonar_frame(image)
        
        # Save
        cv2.imwrite(output_path, processed)
    
    print(f"\n✓ Successfully preprocessed {len(image_files)} frames")
    print(f"  Output directory: {output_dir}")

if __name__ == "__main__":
    # Configuration
    INPUT_DIR = "frames"
    OUTPUT_DIR = "preprocessed"
    
    # Preprocess frames
    preprocess_all_frames(INPUT_DIR, OUTPUT_DIR)
