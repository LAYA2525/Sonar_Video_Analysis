"""
Script 06: Auto-Annotate Top-View Boat Images
Uses pretrained COCO YOLOv8 model to auto-annotate top-view optical boat images.
"""

import os
from ultralytics import YOLO
import cv2
from pathlib import Path
from tqdm import tqdm

def auto_annotate_topview(images_dir, output_annotations_dir, confidence=0.5):
    """Auto-annotate top-view boat images using pretrained YOLO"""
    
    print("="*60)
    print("AUTO-ANNOTATION: TOP-VIEW BOAT IMAGES")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_annotations_dir, exist_ok=True)
    
    # Load pretrained YOLO model (COCO dataset)
    print("\nLoading pretrained YOLOv8n model...")
    model = YOLO('yolov8n.pt')
    
    # COCO class: boat = 8
    BOAT_CLASS_ID = 8
    
    # Get all image files
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        image_files.extend(Path(images_dir).glob(ext))
    image_files = sorted(image_files)
    
    print(f"Found {len(image_files)} images in {images_dir}")
    print(f"Confidence threshold: {confidence}")
    print(f"Target class: boat (COCO ID: {BOAT_CLASS_ID})")
    
    annotated_count = 0
    
    # Process each image
    print("\nAnnotating images...")
    for img_path in tqdm(image_files):
        # Read image
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        
        h, w = image.shape[:2]
        
        # Run detection
        results = model(image, verbose=False)[0]
        
        # Filter boat detections
        boat_detections = []
        for box in results.boxes:
            if int(box.cls[0]) == BOAT_CLASS_ID and float(box.conf[0]) >= confidence:
                # Get bbox in xyxy format
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                
                # Convert to YOLO format (normalized cx, cy, w, h)
                cx = (x1 + x2) / 2.0 / w
                cy = (y1 + y2) / 2.0 / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                
                boat_detections.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        
        # Save annotations if boats detected
        if boat_detections:
            annotation_file = img_path.stem + '.txt'
            annotation_path = os.path.join(output_annotations_dir, annotation_file)
            
            with open(annotation_path, 'w') as f:
                f.write('\n'.join(boat_detections))
            
            annotated_count += 1
    
    print(f"\n✓ Auto-annotation complete!")
    print(f"  Total images: {len(image_files)}")
    print(f"  Annotated: {annotated_count}")
    print(f"  Output: {output_annotations_dir}")
    
    return annotated_count

if __name__ == "__main__":
    # Configuration
    IMAGES_DIR = "data/topview_boats"
    OUTPUT_DIR = "data/topview_boats_annotations"
    CONFIDENCE = 0.5
    
    # Auto-annotate
    auto_annotate_topview(IMAGES_DIR, OUTPUT_DIR, CONFIDENCE)
