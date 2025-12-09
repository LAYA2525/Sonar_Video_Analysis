"""
Script 10: Video Inference with Preprocessing
Performs boat detection on the full sonar video with preprocessing applied.

Process:
1. Extract and preprocess each frame (bilateral + CLAHE + sharpening)
2. Run detection with trained model
3. Draw bounding boxes and confidence scores
4. Generate output video with detections
5. Save statistics (detections per frame, confidence, FPS)
"""

import cv2
import numpy as np
import os
from ultralytics import YOLO
from pathlib import Path
import time
import json
from tqdm import tqdm

def preprocess_frame(frame):
    """Apply same preprocessing as training data"""
    # Convert to grayscale
    if len(frame.shape) == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame
    
    # Bilateral filter
    denoised = cv2.bilateralFilter(gray, d=7, sigmaColor=75, sigmaSpace=75)
    
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    # Laplacian sharpening
    laplacian = cv2.Laplacian(enhanced, cv2.CV_64F, ksize=3)
    laplacian = np.uint8(np.absolute(laplacian))
    sharpened = cv2.addWeighted(enhanced, 1.5, laplacian, -0.5, 0)
    
    # Convert to BGR
    result = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    
    return result

def inference_video(video_path, model_path, output_path, phase_name, confidence=0.25):
    """Run inference on video with preprocessing"""
    
    print(f"\n{'='*60}")
    print(f"VIDEO INFERENCE: {phase_name}")
    print("="*60)
    
    # Load model
    print(f"\nLoading model: {model_path}")
    model = YOLO(model_path)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\nVideo Properties:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    print(f"  Total frames: {total_frames}")
    print(f"  Duration: {total_frames/fps:.2f}s")
    
    # Create output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Statistics
    stats = {
        'phase': phase_name,
        'total_frames': total_frames,
        'frames_with_detections': 0,
        'total_detections': 0,
        'confidences': [],
        'inference_times': [],
        'fps_avg': 0
    }
    
    print(f"\nProcessing frames...")
    print(f"  Confidence threshold: {confidence}")
    print(f"  Output: {output_path}")
    
    frame_idx = 0
    pbar = tqdm(total=total_frames, desc="Inference")
    
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Preprocess frame
        preprocessed = preprocess_frame(frame)
        
        # Run detection
        inference_start = time.time()
        results = model(preprocessed, conf=confidence, verbose=False)[0]
        inference_time = time.time() - inference_start
        stats['inference_times'].append(inference_time)
        
        # Draw detections on original frame (not preprocessed)
        detections_on_frame = 0
        for box in results.boxes:
            # Get bbox coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"boat {conf:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            detections_on_frame += 1
            stats['confidences'].append(conf)
        
        if detections_on_frame > 0:
            stats['frames_with_detections'] += 1
            stats['total_detections'] += detections_on_frame
        
        # Write frame
        out.write(frame)
        
        frame_idx += 1
        pbar.update(1)
    
    pbar.close()
    
    # Cleanup
    cap.release()
    out.release()
    
    # Calculate statistics
    total_time = time.time() - start_time
    stats['fps_avg'] = total_frames / total_time
    stats['avg_confidence'] = np.mean(stats['confidences']) if stats['confidences'] else 0
    stats['avg_inference_time'] = np.mean(stats['inference_times']) if stats['inference_times'] else 0
    stats['detection_percentage'] = (stats['frames_with_detections'] / total_frames * 100) if total_frames > 0 else 0
    
    # Remove raw lists (too large for JSON)
    del stats['confidences']
    del stats['inference_times']
    
    # Save statistics
    stats_file = output_path.replace('.mp4', '_stats.json')
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=4)
    
    print(f"\n{'='*60}")
    print("INFERENCE COMPLETE")
    print("="*60)
    print(f"\nStatistics:")
    print(f"  Total frames: {stats['total_frames']}")
    print(f"  Frames with detections: {stats['frames_with_detections']} ({stats['detection_percentage']:.1f}%)")
    print(f"  Total detections: {stats['total_detections']}")
    print(f"  Average confidence: {stats['avg_confidence']:.3f}")
    print(f"  Average FPS: {stats['fps_avg']:.1f}")
    print(f"  Average inference time: {stats['avg_inference_time']*1000:.1f}ms")
    print(f"\nOutput:")
    print(f"  Video: {output_path}")
    print(f"  Stats: {stats_file}")
    
    return stats

if __name__ == "__main__":
    # Configuration
    VIDEO_PATH = "data/sonar_video.mp4"
    PHASE1_MODEL = "results/phase1_sonar_only/weights/best.pt"
    PHASE2_MODEL = "results/phase2_sonar_topview/weights/best.pt"
    CONFIDENCE = 0.25
    
    # Create output directory
    os.makedirs("results", exist_ok=True)
    
    # Run inference for Phase 1
    print("\n" + "="*60)
    print("PHASE 1 INFERENCE")
    print("="*60)
    phase1_stats = inference_video(
        video_path=VIDEO_PATH,
        model_path=PHASE1_MODEL,
        output_path="results/inference_phase1_output.mp4",
        phase_name="Phase 1 (Sonar Only)",
        confidence=CONFIDENCE
    )
    
    # Run inference for Phase 2
    print("\n" + "="*60)
    print("PHASE 2 INFERENCE")
    print("="*60)
    phase2_stats = inference_video(
        video_path=VIDEO_PATH,
        model_path=PHASE2_MODEL,
        output_path="results/inference_phase2_output.mp4",
        phase_name="Phase 2 (Sonar + TopView)",
        confidence=CONFIDENCE
    )
    
    # Comparison
    print("\n" + "="*60)
    print("INFERENCE COMPARISON")
    print("="*60)
    print(f"\n{'Metric':<30} {'Phase 1':>15} {'Phase 2':>15}")
    print("-" * 60)
    print(f"{'Frames with detections':<30} {phase1_stats['frames_with_detections']:>15} {phase2_stats['frames_with_detections']:>15}")
    print(f"{'Detection %':<30} {phase1_stats['detection_percentage']:>14.1f}% {phase2_stats['detection_percentage']:>14.1f}%")
    print(f"{'Total detections':<30} {phase1_stats['total_detections']:>15} {phase2_stats['total_detections']:>15}")
    print(f"{'Avg confidence':<30} {phase1_stats['avg_confidence']:>15.3f} {phase2_stats['avg_confidence']:>15.3f}")
    print(f"{'FPS':<30} {phase1_stats['fps_avg']:>15.1f} {phase2_stats['fps_avg']:>15.1f}")
