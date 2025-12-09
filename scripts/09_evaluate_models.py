"""
Script 09: Evaluate and Compare Models
Evaluates both Phase 1 and Phase 2 models on test sets and generates comparative analysis.

Metrics:
- Confusion Matrix
- Precision, Recall, F1-score
- mAP@0.5 and mAP@0.5:0.95
- Precision-Recall curves
- Inference time analysis
"""

import os
from ultralytics import YOLO
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import json
import time

def evaluate_model(model_path, test_dataset_yaml, output_dir, phase_name):
    """Evaluate a trained model on test set"""
    
    print(f"\n{'='*60}")
    print(f"EVALUATING {phase_name}")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    # Run validation on test set
    print("Running evaluation on test set...")
    metrics = model.val(
        data=test_dataset_yaml,
        split='test',
        save_json=True,
        plots=True,
        project=output_dir,
        name='.',
        exist_ok=True
    )
    
    # Extract metrics
    results = {
        'phase': phase_name,
        'precision': float(metrics.box.p),
        'recall': float(metrics.box.r),
        'mAP50': float(metrics.box.map50),
        'mAP50_95': float(metrics.box.map),
        'f1_score': 2 * (float(metrics.box.p) * float(metrics.box.r)) / (float(metrics.box.p) + float(metrics.box.r)) if (float(metrics.box.p) + float(metrics.box.r)) > 0 else 0
    }
    
    # Save metrics
    metrics_file = os.path.join(output_dir, 'evaluation_results.json')
    with open(metrics_file, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\n{phase_name} Metrics:")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall: {results['recall']:.4f}")
    print(f"  F1-Score: {results['f1_score']:.4f}")
    print(f"  mAP@0.5: {results['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {results['mAP50_95']:.4f}")
    print(f"\n✓ Results saved: {metrics_file}")
    
    return results

def comparative_analysis(phase1_results, phase2_results, output_dir):
    """Generate comparative analysis between Phase 1 and Phase 2"""
    
    print(f"\n{'='*60}")
    print("COMPARATIVE ANALYSIS")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate improvements
    metrics_names = ['precision', 'recall', 'f1_score', 'mAP50', 'mAP50_95']
    
    comparison = {}
    for metric in metrics_names:
        p1_val = phase1_results[metric]
        p2_val = phase2_results[metric]
        diff = p2_val - p1_val
        pct_change = (diff / p1_val * 100) if p1_val > 0 else 0
        
        comparison[metric] = {
            'phase1': p1_val,
            'phase2': p2_val,
            'difference': diff,
            'percent_change': pct_change
        }
    
    # Print comparison table
    print("\nMetric Comparison:")
    print(f"{'Metric':<15} {'Phase 1':>10} {'Phase 2':>10} {'Diff':>10} {'Change':>10}")
    print("-" * 60)
    
    for metric, values in comparison.items():
        print(f"{metric:<15} {values['phase1']:>10.4f} {values['phase2']:>10.4f} "
              f"{values['difference']:>+10.4f} {values['percent_change']:>+9.2f}%")
    
    # Save comparison
    comparison_file = os.path.join(output_dir, 'comparative_analysis.json')
    with open(comparison_file, 'w') as f:
        json.dump(comparison, f, indent=4)
    
    # Generate comparison plots
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Bar chart
    metrics_display = ['Precision', 'Recall', 'F1-Score', 'mAP@0.5', 'mAP@0.5:0.95']
    phase1_vals = [comparison[m]['phase1'] for m in metrics_names]
    phase2_vals = [comparison[m]['phase2'] for m in metrics_names]
    
    x = np.arange(len(metrics_display))
    width = 0.35
    
    axes[0].bar(x - width/2, phase1_vals, width, label='Phase 1 (Sonar Only)', color='#3498db')
    axes[0].bar(x + width/2, phase2_vals, width, label='Phase 2 (Sonar + TopView)', color='#e74c3c')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Model Performance Comparison')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_display, rotation=45, ha='right')
    axes[0].legend()
    axes[0].set_ylim([0, 1.0])
    axes[0].grid(axis='y', alpha=0.3)
    
    # Improvement chart
    improvements = [comparison[m]['percent_change'] for m in metrics_names]
    colors = ['green' if i > 0 else 'red' for i in improvements]
    
    axes[1].barh(metrics_display, improvements, color=colors, alpha=0.7)
    axes[1].set_xlabel('Percentage Change (%)')
    axes[1].set_title('Phase 2 Improvement over Phase 1')
    axes[1].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'comparison_chart.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Comparison chart saved: {plot_path}")
    
    # Analysis text
    analysis_text = []
    analysis_text.append("COMPARATIVE ANALYSIS SUMMARY")
    analysis_text.append("=" * 60)
    analysis_text.append(f"\nPhase 1 (Sonar Only):")
    analysis_text.append(f"  mAP@0.5: {phase1_results['mAP50']:.4f}")
    analysis_text.append(f"  mAP@0.5:0.95: {phase1_results['mAP50_95']:.4f}")
    analysis_text.append(f"  Precision: {phase1_results['precision']:.4f}")
    analysis_text.append(f"  Recall: {phase1_results['recall']:.4f}")
    
    analysis_text.append(f"\nPhase 2 (Sonar + TopView):")
    analysis_text.append(f"  mAP@0.5: {phase2_results['mAP50']:.4f}")
    analysis_text.append(f"  mAP@0.5:0.95: {phase2_results['mAP50_95']:.4f}")
    analysis_text.append(f"  Precision: {phase2_results['precision']:.4f}")
    analysis_text.append(f"  Recall: {phase2_results['recall']:.4f}")
    
    analysis_text.append(f"\nKey Findings:")
    
    # mAP analysis
    map_diff = comparison['mAP50_95']['percent_change']
    if abs(map_diff) > 5:
        direction = "improvement" if map_diff > 0 else "degradation"
        analysis_text.append(f"  • Significant {direction} in mAP@0.5:0.95: {map_diff:+.2f}%")
    else:
        analysis_text.append(f"  • Similar mAP@0.5:0.95 performance (difference: {map_diff:+.2f}%)")
    
    # Precision/Recall analysis
    if comparison['precision']['percent_change'] > 2:
        analysis_text.append(f"  • Precision improved with top-view data")
    if comparison['recall']['percent_change'] > 2:
        analysis_text.append(f"  • Recall improved with top-view data")
    
    analysis_text.append(f"\nRecommendation:")
    if phase2_results['mAP50_95'] > phase1_results['mAP50_95']:
        analysis_text.append(f"  ✓ Phase 2 model shows better generalization")
        analysis_text.append(f"  ✓ Including top-view images improves detection accuracy")
    else:
        analysis_text.append(f"  • Phase 1 model sufficient for sonar-only deployment")
        analysis_text.append(f"  • Top-view data may not significantly benefit sonar detection")
    
    # Save analysis
    analysis_file = os.path.join(output_dir, 'comparative_analysis.txt')
    with open(analysis_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(analysis_text))
    
    print('\n'.join(analysis_text))
    print(f"\n✓ Analysis saved: {analysis_file}")

if __name__ == "__main__":
    # Configuration
    PHASE1_MODEL = "results/phase1_sonar_only/weights/best.pt"
    PHASE2_MODEL = "results/phase2_sonar_topview/weights/best.pt"
    PHASE1_DATASET = "dataset/dataset.yaml"
    PHASE2_DATASET = "dataset_merged/dataset.yaml"
    
    # Evaluate Phase 1
    phase1_results = evaluate_model(
        model_path=PHASE1_MODEL,
        test_dataset_yaml=PHASE1_DATASET,
        output_dir="results/evaluation_phase1",
        phase_name="Phase 1 (Sonar Only)"
    )
    
    # Evaluate Phase 2
    phase2_results = evaluate_model(
        model_path=PHASE2_MODEL,
        test_dataset_yaml=PHASE2_DATASET,
        output_dir="results/evaluation_phase2",
        phase_name="Phase 2 (Sonar + TopView)"
    )
    
    # Comparative analysis
    comparative_analysis(
        phase1_results=phase1_results,
        phase2_results=phase2_results,
        output_dir="results/comparative_evaluation"
    )
