"""
Script 03: Prepare Dataset from Annotations
Converts Pascal VOC XML annotations to YOLO format and creates train/val/test splits.

Dataset Split: 70% train / 20% val / 10% test (temporal independence ensured)
"""

import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from sklearn.model_selection import train_test_split
import yaml

def parse_xml_annotation(xml_path):
    """Parse Pascal VOC XML annotation"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Get image dimensions
    size = root.find('size')
    img_width = int(size.find('width').text)
    img_height = int(size.find('height').text)
    
    # Get bounding box
    objects = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        bbox = obj.find('bndbox')
        xmin = int(bbox.find('xmin').text)
        ymin = int(bbox.find('ymin').text)
        xmax = int(bbox.find('xmax').text)
        ymax = int(bbox.find('ymax').text)
        
        objects.append({
            'name': name,
            'bbox': [xmin, ymin, xmax, ymax]
        })
    
    return img_width, img_height, objects

def convert_to_yolo_format(img_width, img_height, objects, class_mapping={'boat': 0}):
    """Convert Pascal VOC bbox to YOLO format (normalized cx, cy, w, h)"""
    yolo_annotations = []
    
    for obj in objects:
        class_id = class_mapping.get(obj['name'], 0)
        xmin, ymin, xmax, ymax = obj['bbox']
        
        # Calculate center and dimensions
        x_center = (xmin + xmax) / 2.0 / img_width
        y_center = (ymin + ymax) / 2.0 / img_height
        width = (xmax - xmin) / img_width
        height = (ymax - ymin) / img_height
        
        yolo_annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    return yolo_annotations

def prepare_dataset(annotations_dir, images_dir, output_dir, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    """Prepare YOLO format dataset with train/val/test splits"""
    
    # Get all XML annotation files
    xml_files = sorted([f for f in os.listdir(annotations_dir) if f.endswith('.xml')])
    print(f"Found {len(xml_files)} annotated frames")
    
    # Create dataset structure
    dataset_splits = {
        'train': int(len(xml_files) * train_ratio),
        'val': int(len(xml_files) * val_ratio),
        'test': len(xml_files)  # remaining
    }
    
    # Adjust test count
    dataset_splits['test'] = len(xml_files) - dataset_splits['train'] - dataset_splits['val']
    
    print(f"\nDataset split:")
    print(f"  Train: {dataset_splits['train']} ({train_ratio*100:.0f}%)")
    print(f"  Val: {dataset_splits['val']} ({val_ratio*100:.0f}%)")
    print(f"  Test: {dataset_splits['test']} ({test_ratio*100:.0f}%)")
    
    # Create directories
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'labels'), exist_ok=True)
    
    # Sequential split to ensure temporal independence
    train_end = dataset_splits['train']
    val_end = train_end + dataset_splits['val']
    
    splits = {
        'train': xml_files[:train_end],
        'val': xml_files[train_end:val_end],
        'test': xml_files[val_end:]
    }
    
    # Process each split
    total_converted = 0
    for split_name, files in splits.items():
        print(f"\nProcessing {split_name} split...")
        
        for xml_file in files:
            # Parse XML
            xml_path = os.path.join(annotations_dir, xml_file)
            img_width, img_height, objects = parse_xml_annotation(xml_path)
            
            # Convert to YOLO format
            yolo_annotations = convert_to_yolo_format(img_width, img_height, objects)
            
            # Get corresponding image filename
            base_name = xml_file.replace('.xml', '')
            img_file = base_name + '.jpg'
            
            # Copy image
            src_img = os.path.join(images_dir, img_file)
            dst_img = os.path.join(output_dir, split_name, 'images', img_file)
            if os.path.exists(src_img):
                shutil.copy2(src_img, dst_img)
            else:
                print(f"Warning: Image not found - {src_img}")
                continue
            
            # Save YOLO label
            label_file = base_name + '.txt'
            label_path = os.path.join(output_dir, split_name, 'labels', label_file)
            with open(label_path, 'w') as f:
                f.write('\n'.join(yolo_annotations))
            
            total_converted += 1
        
        print(f"  ✓ Processed {len(files)} files")
    
    # Create dataset.yaml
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
    
    print(f"\n✓ Dataset preparation complete!")
    print(f"  Total converted: {total_converted} annotations")
    print(f"  Output directory: {output_dir}")
    print(f"  Config file: {yaml_path}")
    
    return output_dir

if __name__ == "__main__":
    # Configuration
    ANNOTATIONS_DIR = "annotations_xml"
    IMAGES_DIR = "preprocessed"
    OUTPUT_DIR = "dataset"
    
    # Prepare dataset
    prepare_dataset(ANNOTATIONS_DIR, IMAGES_DIR, OUTPUT_DIR)
