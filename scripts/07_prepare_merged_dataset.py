"""
Script 07: Prepare Phase 2 Dataset (Sonar + Top-View)
Merges sonar and top-view datasets for Phase 2 training.
"""

import os
import shutil
from pathlib import Path

def prepare_topview_dataset(topview_images_dir, topview_labels_dir, output_dir, train_ratio=0.7, val_ratio=0.2):
    """Prepare top-view dataset in YOLO format"""
    
    print("="*60)
    print("PREPARE TOP-VIEW DATASET")
    print("="*60)
    
    # Get all images with annotations
    label_files = sorted([f for f in os.listdir(topview_labels_dir) if f.endswith('.txt')])
    print(f"\nFound {len(label_files)} annotated top-view images")
    
    # Create splits
    train_count = int(len(label_files) * train_ratio)
    val_count = int(len(label_files) * val_ratio)
    test_count = len(label_files) - train_count - val_count
    
    print(f"Split: Train={train_count} | Val={val_count} | Test={test_count}")
    
    splits = {
        'train': label_files[:train_count],
        'val': label_files[train_count:train_count+val_count],
        'test': label_files[train_count+val_count:]
    }
    
    # Create directory structure
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'labels'), exist_ok=True)
    
    # Copy files
    for split_name, files in splits.items():
        for label_file in files:
            # Copy label
            src_label = os.path.join(topview_labels_dir, label_file)
            dst_label = os.path.join(output_dir, split_name, 'labels', label_file)
            shutil.copy2(src_label, dst_label)
            
            # Copy corresponding image
            img_file = label_file.replace('.txt', '.jpg')
            for ext in ['.jpg', '.jpeg', '.png']:
                src_img = os.path.join(topview_images_dir, label_file.replace('.txt', ext))
                if os.path.exists(src_img):
                    dst_img = os.path.join(output_dir, split_name, 'images', label_file.replace('.txt', ext))
                    shutil.copy2(src_img, dst_img)
                    break
    
    print(f"✓ Top-view dataset prepared: {output_dir}")
    
    return output_dir

def merge_datasets(sonar_dataset_dir, topview_dataset_dir, output_dir):
    """Merge sonar and top-view datasets"""
    
    print("\n" + "="*60)
    print("MERGE DATASETS: SONAR + TOP-VIEW")
    print("="*60)
    
    # Create output structure
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'labels'), exist_ok=True)
    
    total_merged = {'train': 0, 'val': 0, 'test': 0}
    
    # Copy sonar data
    print("\nCopying sonar dataset...")
    for split in ['train', 'val', 'test']:
        sonar_img_dir = os.path.join(sonar_dataset_dir, split, 'images')
        sonar_lbl_dir = os.path.join(sonar_dataset_dir, split, 'labels')
        
        if os.path.exists(sonar_img_dir):
            for img_file in os.listdir(sonar_img_dir):
                src_img = os.path.join(sonar_img_dir, img_file)
                dst_img = os.path.join(output_dir, split, 'images', 'sonar_' + img_file)
                shutil.copy2(src_img, dst_img)
                
                # Copy label
                label_file = img_file.replace('.jpg', '.txt')
                src_lbl = os.path.join(sonar_lbl_dir, label_file)
                dst_lbl = os.path.join(output_dir, split, 'labels', 'sonar_' + label_file)
                if os.path.exists(src_lbl):
                    shutil.copy2(src_lbl, dst_lbl)
                
                total_merged[split] += 1
    
    # Copy top-view data
    print("Copying top-view dataset...")
    for split in ['train', 'val', 'test']:
        topview_img_dir = os.path.join(topview_dataset_dir, split, 'images')
        topview_lbl_dir = os.path.join(topview_dataset_dir, split, 'labels')
        
        if os.path.exists(topview_img_dir):
            for img_file in os.listdir(topview_img_dir):
                src_img = os.path.join(topview_img_dir, img_file)
                dst_img = os.path.join(output_dir, split, 'images', 'topview_' + img_file)
                shutil.copy2(src_img, dst_img)
                
                # Copy label
                label_file = img_file.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt')
                src_lbl = os.path.join(topview_lbl_dir, label_file)
                dst_lbl = os.path.join(output_dir, split, 'labels', 'topview_' + label_file)
                if os.path.exists(src_lbl):
                    shutil.copy2(src_lbl, dst_lbl)
                
                total_merged[split] += 1
    
    print(f"\n✓ Merged dataset created!")
    print(f"  Train: {total_merged['train']}")
    print(f"  Val: {total_merged['val']}")
    print(f"  Test: {total_merged['test']}")
    print(f"  Output: {output_dir}")
    
    # Create dataset.yaml
    import yaml
    yaml_content = {
        'path': os.path.abspath(output_dir),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': 1,
        'names': ['boat']
    }
    
    yaml_path = os.path.join(output_dir, 'dataset.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)
    
    print(f"  Config: {yaml_path}")
    
    return output_dir

if __name__ == "__main__":
    # Configuration
    TOPVIEW_IMAGES_DIR = "data/topview_boats"
    TOPVIEW_LABELS_DIR = "data/topview_boats_annotations"
    TOPVIEW_DATASET_DIR = "dataset_topview"
    SONAR_DATASET_DIR = "dataset"
    MERGED_DATASET_DIR = "dataset_merged"
    
    # Step 1: Prepare top-view dataset
    prepare_topview_dataset(
        topview_images_dir=TOPVIEW_IMAGES_DIR,
        topview_labels_dir=TOPVIEW_LABELS_DIR,
        output_dir=TOPVIEW_DATASET_DIR
    )
    
    # Step 2: Merge datasets
    merge_datasets(
        sonar_dataset_dir=SONAR_DATASET_DIR,
        topview_dataset_dir=TOPVIEW_DATASET_DIR,
        output_dir=MERGED_DATASET_DIR
    )
