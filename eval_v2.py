"""
Comprehensive evaluation script for multi-label tumor characterization.
Computes per-task metrics, confusion matrices, and ablation studies.
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from dataset_v2 import MultimodalBraTSDatasetV2, MultimodalBraTSDataset3DV2
from model_v2 import MultimodalFusionModelV2

TASK_NAMES = ['size_cat', 'enhancement', 'edema_cat', 'location', 'laterality', 'shape', 'mass_effect']
BINARY_TASKS = ['enhancement', 'mass_effect']
MULTI_CLASS_TASKS = ['size_cat', 'edema_cat', 'location', 'laterality', 'shape']


def evaluate_model(model: nn.Module, dataloader: DataLoader, device: torch.device,
                  mode: str = "fusion") -> dict:
    """
    Evaluate model in specified mode.
    
    Args:
        model: Trained model
        dataloader: Data loader
        device: Device
        mode: "fusion", "image_only", or "text_only"
    """
    model.eval()
    
    all_predictions = {task: [] for task in TASK_NAMES}
    all_labels = {task: [] for task in TASK_NAMES}
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Evaluating ({mode})"):
            image = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels_dict = batch['labels']
            
            # Forward pass based on mode
            if mode == "fusion":
                outputs = model(image, input_ids, attention_mask)
            elif mode == "image_only":
                outputs = model.forward_image_only(image)
            elif mode == "text_only":
                outputs = model.forward_text_only(input_ids, attention_mask)
            else:
                raise ValueError(f"Unknown mode: {mode}")
            
            # Collect predictions
            for task_name in TASK_NAMES:
                logits = outputs[task_name]
                labels = labels_dict[task_name].squeeze(1).cpu().numpy()
                
                # Check if binary (1 logit) or multi-class
                if logits.shape[1] == 1:
                    probs = torch.sigmoid(logits.squeeze(1))
                    preds = (probs > 0.5).long().cpu().numpy()
                else:
                    preds = torch.argmax(logits, dim=1).cpu().numpy()
                
                all_predictions[task_name].extend(preds)
                all_labels[task_name].extend(labels)
    
    # Compute metrics
    results = {}
    for task_name in TASK_NAMES:
        y_true = np.array(all_labels[task_name])
        y_pred = np.array(all_predictions[task_name])
        
        # Determine if binary based on number of unique classes
        num_unique = len(np.unique(y_true))
        if num_unique <= 2:
            # Binary classification
            accuracy = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
            results[task_name] = {
                'accuracy': accuracy,
                'f1': f1,
                'y_true': y_true,
                'y_pred': y_pred
            }
        else:
            # Multi-class classification
            accuracy = accuracy_score(y_true, y_pred)
            f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
            f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            results[task_name] = {
                'accuracy': accuracy,
                'f1_macro': f1_macro,
                'f1_weighted': f1_weighted,
                'y_true': y_true,
                'y_pred': y_pred
            }
    
    return results


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         class_names: list, task_name: str, output_path: str):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix: {task_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate multimodal tumor characterization model")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to trained model checkpoint")
    parser.add_argument("--pairs_file", type=str, required=True,
                       help="Path to pairs.jsonl file")
    parser.add_argument("--processed_dir", type=str, required=True,
                       help="Directory with processed .npy files")
    parser.add_argument("--output_dir", type=str, default="./evaluation",
                       help="Output directory for evaluation results")
    parser.add_argument("--image_encoder_type", type=str, default="2d",
                       choices=["2d", "3d"],
                       help="Image encoder type")
    parser.add_argument("--text_model_name", type=str, default="emilyalsentzer/Bio_ClinicalBERT",
                       help="HuggingFace model name")
    parser.add_argument("--embedding_dim", type=int, default=512,
                       help="Embedding dimension")
    parser.add_argument("--fusion_method", type=str, default="concat",
                       choices=["concat", "add"],
                       help="Fusion method")
    parser.add_argument("--batch_size", type=int, default=16,
                       help="Batch size")
    parser.add_argument("--use_2d_slices", action="store_true",
                       help="Use 2D slices")
    parser.add_argument("--run_ablation", action="store_true",
                       help="Run ablation study (image-only, text-only)")
    
    args = parser.parse_args()
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load dataset
    if args.image_encoder_type == "3d" and not args.use_2d_slices:
        dataset = MultimodalBraTSDataset3DV2(
            args.pairs_file,
            args.processed_dir,
            tokenizer_name=args.text_model_name
        )
    else:
        dataset = MultimodalBraTSDatasetV2(
            args.pairs_file,
            args.processed_dir,
            tokenizer_name=args.text_model_name,
            use_2d_slices=args.use_2d_slices
        )
    
    num_classes = dataset.get_num_classes()
    
    # Data loader
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    
    # Load model
    model = MultimodalFusionModelV2(
        image_encoder_type=args.image_encoder_type,
        in_channels=4,
        text_model_name=args.text_model_name,
        embedding_dim=args.embedding_dim,
        fusion_method=args.fusion_method,
        num_classes=num_classes
    ).to(device)
    
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded from {args.model_path}")
    
    # Evaluate fusion model
    print("\n" + "="*80)
    print("EVALUATING FUSION MODEL")
    print("="*80)
    fusion_results = evaluate_model(model, dataloader, device, mode="fusion")
    
    # Print results
    print("\nPer-Task Metrics (Fusion):")
    print("-" * 80)
    all_f1_scores = []
    for task in TASK_NAMES:
        result = fusion_results[task]
        print(f"\n{task.upper()}:")
        print(f"  Accuracy: {result['accuracy']:.4f}")
        if 'f1' in result:
            print(f"  F1 Score: {result['f1']:.4f}")
            all_f1_scores.append(result['f1'])
        else:
            print(f"  F1 Macro: {result['f1_macro']:.4f}")
            print(f"  F1 Weighted: {result['f1_weighted']:.4f}")
            all_f1_scores.append(result['f1_macro'])
    
    macro_f1 = np.mean(all_f1_scores)
    print(f"\n{'='*80}")
    print(f"MACRO F1 SCORE (ALL TASKS): {macro_f1:.4f}")
    print(f"{'='*80}")
    
    # Save results
    results_dict = {}
    for task in TASK_NAMES:
        result = fusion_results[task]
        results_dict[task] = {k: float(v) if isinstance(v, (np.ndarray, np.generic)) 
                            else v for k, v in result.items() if k not in ['y_true', 'y_pred']}
    
    with open(os.path.join(args.output_dir, 'fusion_results.json'), 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    # Plot confusion matrices
    print("\nGenerating confusion matrices...")
    from dataset_v2 import SIZE_CATEGORIES, EDEMA_CATEGORIES, LATERALITY_CATEGORIES, SHAPE_CATEGORIES
    
    class_mappings = {
        'size_cat': SIZE_CATEGORIES,
        'edema_cat': EDEMA_CATEGORIES,
        'laterality': LATERALITY_CATEGORIES,
        'shape': SHAPE_CATEGORIES,
        'enhancement': ['No', 'Yes'],
        'mass_effect': ['Absent', 'Present']
    }
    
    for task in TASK_NAMES:
        if task in class_mappings:
            class_names = class_mappings[task]
            y_true = fusion_results[task]['y_true']
            y_pred = fusion_results[task]['y_pred']
            
            # For location, we need to get class names from dataset
            if task == 'location':
                # Get unique locations from dataset
                all_locs = sorted(set([dataset.pairs[i]['labels'].get('location', 'unknown') 
                                      for i in range(len(dataset))]))
                class_names = all_locs
            
            plot_confusion_matrix(y_true, y_pred, class_names, task,
                               os.path.join(args.output_dir, f'cm_{task}.png'))
    
    # Ablation study
    if args.run_ablation:
        print("\n" + "="*80)
        print("RUNNING ABLATION STUDY")
        print("="*80)
        
        # Image-only
        print("\nEvaluating Image-Only Model...")
        image_results = evaluate_model(model, dataloader, device, mode="image_only")
        
        # Text-only
        print("\nEvaluating Text-Only Model...")
        text_results = evaluate_model(model, dataloader, device, mode="text_only")
        
        # Compare
        print("\n" + "="*80)
        print("ABLATION RESULTS")
        print("="*80)
        print(f"{'Task':<20} {'Fusion F1':<12} {'Image F1':<12} {'Text F1':<12}")
        print("-" * 80)
        
        ablation_data = {}
        for task in TASK_NAMES:
            fusion_f1 = fusion_results[task].get('f1', fusion_results[task].get('f1_macro', 0))
            image_f1 = image_results[task].get('f1', image_results[task].get('f1_macro', 0))
            text_f1 = text_results[task].get('f1', text_results[task].get('f1_macro', 0))
            
            print(f"{task:<20} {fusion_f1:<12.4f} {image_f1:<12.4f} {text_f1:<12.4f}")
            
            ablation_data[task] = {
                'fusion': float(fusion_f1),
                'image_only': float(image_f1),
                'text_only': float(text_f1)
            }
        
        # Save ablation results
        with open(os.path.join(args.output_dir, 'ablation_results.json'), 'w') as f:
            json.dump(ablation_data, f, indent=2)
        
        # Plot ablation comparison
        tasks = list(ablation_data.keys())
        fusion_scores = [ablation_data[t]['fusion'] for t in tasks]
        image_scores = [ablation_data[t]['image_only'] for t in tasks]
        text_scores = [ablation_data[t]['text_only'] for t in tasks]
        
        x = np.arange(len(tasks))
        width = 0.25
        
        plt.figure(figsize=(14, 6))
        plt.bar(x - width, fusion_scores, width, label='Fusion', alpha=0.8)
        plt.bar(x, image_scores, width, label='Image Only', alpha=0.8)
        plt.bar(x + width, text_scores, width, label='Text Only', alpha=0.8)
        
        plt.xlabel('Task')
        plt.ylabel('F1 Score')
        plt.title('Ablation Study: Fusion vs Image-Only vs Text-Only')
        plt.xticks(x, tasks, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, 'ablation_comparison.png'), dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"\nEvaluation complete! Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()

