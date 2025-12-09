"""
Script 01: Extract Frames from Sonar Video
Extracts frames at 5 FPS from the sonar video sequence.
"""

import cv2
import os
from pathlib import Path

def extract_frames(video_path, output_dir, fps=5):
    """Extract frames from video at specified FPS"""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    # Get video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / video_fps
    
    print(f"Video Properties:")
    print(f"  Total frames: {total_frames}")
    print(f"  FPS: {video_fps}")
    print(f"  Duration: {duration:.2f}s")
    print(f"  Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    
    # Calculate frame skip interval
    frame_skip = int(video_fps / fps)
    
    extracted_count = 0
    frame_idx = 0
    
    print(f"\nExtracting frames at {fps} FPS (every {frame_skip}th frame)...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Extract frame at specified interval
        if frame_idx % frame_skip == 0:
            frame_filename = f"frame_{extracted_count:05d}.jpg"
            frame_path = os.path.join(output_dir, frame_filename)
            cv2.imwrite(frame_path, frame)
            extracted_count += 1
            
            if extracted_count % 100 == 0:
                print(f"  Extracted {extracted_count} frames...")
        
        frame_idx += 1
    
    cap.release()
    
    print(f"\n✓ Successfully extracted {extracted_count} frames")
    print(f"  Output directory: {output_dir}")
    
    return extracted_count

if __name__ == "__main__":
    # Configuration
    VIDEO_PATH = "data/sonar_video.mp4"
    OUTPUT_DIR = "frames"
    EXTRACTION_FPS = 5
    
    # Extract frames
    extract_frames(VIDEO_PATH, OUTPUT_DIR, EXTRACTION_FPS)
