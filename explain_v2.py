"""
Explainability module for multimodal multi-label tumor characterization.
Provides Grad-CAM visualization for MRI slices and BERT token importance.
Updated for v2 multi-task model.
"""

import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from transformers import AutoTokenizer
from typing import Tuple, Optional, Dict

from model_v2 import MultimodalFusionModelV2
from model_helpers import ImageEncoder2D, ImageEncoder3D


class GradCAM:
    """
    Grad-CAM implementation for CNN visualization.
    """
    
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        """
        Initialize Grad-CAM.
        
        Args:
            model: Trained model
            target_layer: Target convolutional layer for visualization
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Save activation maps."""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Save gradients."""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_image: torch.Tensor, task_name: str = 'size_cat', 
                    class_idx: int = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for a specific task.
        
        Args:
            input_image: Input image tensor (1, C, H, W) or (1, C, D, H, W)
            task_name: Task name to generate CAM for
            class_idx: Class index for which to generate CAM (None = use predicted class)
            
        Returns:
            CAM heatmap as numpy array
        """
        self.model.eval()
        
        # Forward pass - need dummy text inputs
        batch_size = input_image.shape[0]
        device = input_image.device
        
        # Create dummy text inputs
        dummy_input_ids = torch.zeros((batch_size, 128), dtype=torch.long, device=device)
        dummy_attention_mask = torch.ones((batch_size, 128), dtype=torch.long, device=device)
        
        # Forward through image encoder only
        image_embedding = self.model.get_image_embedding(input_image)
        
        # For full model forward (if needed for gradients)
        outputs = self.model(input_image, dummy_input_ids, dummy_attention_mask)
        
        # Get logits for the task
        logits = outputs[task_name]
        
        # Determine class index
        if class_idx is None:
            if logits.shape[1] == 1:  # Binary task
                class_idx = 0  # Single logit
            else:
                class_idx = torch.argmax(logits, dim=1)[0].item()
        
        # Backward pass
        self.model.zero_grad()
        if logits.shape[1] == 1:  # Binary
            logits[0, 0].backward()
        else:
            logits[0, class_idx].backward()
        
        # Compute CAM
        gradients = self.gradients[0]  # (C, H, W) or (C, D, H, W)
        activations = self.activations[0]  # (C, H, W) or (C, D, H, W)
        
        # Global average pooling of gradients
        if len(gradients.shape) == 3:  # 2D
            weights = torch.mean(gradients, dim=(1, 2))  # (C,)
            cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=device)
            for i, w in enumerate(weights):
                cam += w * activations[i]
        else:  # 3D
            weights = torch.mean(gradients, dim=(1, 2, 3))  # (C,)
            cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=device)
            for i, w in enumerate(weights):
                cam += w * activations[i]
        
        # Apply ReLU
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy()


def visualize_gradcam_2d(image: np.ndarray, cam: np.ndarray, 
                         slice_idx: int = None, output_path: str = None,
                         modality_names: list = None, task_name: str = "task"):
    """
    Visualize Grad-CAM for 2D MRI slice.
    
    Args:
        image: Image array (C, H, W) or (C, D, H, W)
        cam: CAM heatmap (H, W) or (D, H, W)
        slice_idx: Slice index if image is 3D
        output_path: Path to save visualization
        modality_names: Names of modalities
        task_name: Name of the task being visualized
    """
    if len(image.shape) == 4:  # (C, D, H, W)
        if slice_idx is None:
            slice_idx = image.shape[1] // 2
        image = image[:, slice_idx, :, :]  # (C, H, W)
        cam = cam[slice_idx, :, :] if len(cam.shape) == 3 else cam  # (H, W)
    
    num_modalities = image.shape[0]
    if modality_names is None:
        modality_names = ['T1w', 'T1gd', 'T2w', 'FLAIR']
    
    fig, axes = plt.subplots(2, num_modalities, figsize=(4 * num_modalities, 8))
    
    for i in range(num_modalities):
        # Original image
        img = image[i]
        img_normalized = (img - img.min()) / (img.max() - img.min() + 1e-8)
        
        axes[0, i].imshow(img_normalized, cmap='gray')
        axes[0, i].set_title(f'{modality_names[i]} (Original)')
        axes[0, i].axis('off')
        
        # Overlay CAM
        axes[1, i].imshow(img_normalized, cmap='gray', alpha=0.7)
        im = axes[1, i].imshow(cam, cmap='jet', alpha=0.5, interpolation='bilinear')
        axes[1, i].set_title(f'{modality_names[i]} (Grad-CAM: {task_name})')
        axes[1, i].axis('off')
        plt.colorbar(im, ax=axes[1, i], fraction=0.046)
    
    plt.suptitle(f'Grad-CAM Visualization: {task_name}', fontsize=14, y=0.98)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved Grad-CAM visualization to {output_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_bert_attention(model: MultimodalFusionModelV2, 
                            input_ids: torch.Tensor,
                            attention_mask: torch.Tensor,
                            tokenizer,
                            task_name: str = 'size_cat',
                            output_path: str = None,
                            top_k: int = 20):
    """
    Visualize BERT token importance using gradients for a specific task.
    
    Args:
        model: Trained model
        input_ids: Tokenized input IDs (1, L)
        attention_mask: Attention mask (1, L)
        tokenizer: Tokenizer used
        task_name: Task to visualize importance for
        output_path: Path to save visualization
        top_k: Number of top tokens to highlight
    """
    model.eval()
    device = input_ids.device
    
    # Enable gradient tracking for input embeddings
    input_ids.requires_grad = True
    model.zero_grad()
    
    # Forward pass (need dummy image)
    dummy_image = torch.zeros((1, 4, 128, 128), device=device)
    outputs = model(dummy_image, input_ids, attention_mask)
    
    # Get logits for the task
    logits = outputs[task_name]
    
    # Backward pass
    if logits.shape[1] == 1:  # Binary
        logits[0, 0].backward()
    else:
        # Use predicted class
        pred_class = torch.argmax(logits, dim=1)[0]
        logits[0, pred_class].backward()
    
    # Get token importance (gradient magnitude)
    # Note: This is a simplified approach using input embedding gradients
    # For full attention visualization, extract attention weights from BERT layers
    if hasattr(input_ids, 'grad') and input_ids.grad is not None:
        token_importance = input_ids.grad.abs().squeeze(0)  # (L,)
    else:
        # Fallback: use uniform importance
        token_importance = torch.ones(input_ids.shape[1], device=device)
    
    # Decode tokens
    tokens = [tokenizer.decode([tid]) for tid in input_ids.squeeze(0).cpu().numpy()]
    
    # Get top-k important tokens
    top_k_indices = torch.topk(token_importance, min(top_k, len(tokens))).indices
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot importance scores
    importance_scores = token_importance.cpu().numpy()
    colors = ['red' if i in top_k_indices else 'blue' for i in range(len(tokens))]
    
    ax.barh(range(len(tokens)), importance_scores, color=colors, alpha=0.6)
    ax.set_yticks(range(len(tokens)))
    ax.set_yticklabels(tokens, fontsize=8)
    ax.set_xlabel('Token Importance (Gradient Magnitude)')
    ax.set_title(f'BERT Token Importance for Task: {task_name}')
    ax.invert_yaxis()
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved BERT token importance visualization to {output_path}")
    else:
        plt.show()
    
    plt.close()
    
    # Print top tokens
    print(f"\nTop important tokens for {task_name}:")
    for idx in top_k_indices[:10]:
        print(f"  {tokens[idx]}: {importance_scores[idx]:.4f}")


def explain_prediction(model: MultimodalFusionModelV2,
                      image: torch.Tensor,
                      input_ids: torch.Tensor,
                      attention_mask: torch.Tensor,
                      tokenizer,
                      output_dir: str,
                      subject_id: str = "sample",
                      task_names: list = None):
    """
    Generate complete explanation for a prediction across all tasks.
    
    Args:
        model: Trained model
        image: Image tensor (1, C, H, W) or (1, C, D, H, W)
        input_ids: Tokenized text input IDs (1, L)
        attention_mask: Attention mask (1, L)
        tokenizer: Tokenizer used
        output_dir: Directory to save visualizations
        subject_id: Subject identifier
        task_names: List of tasks to explain (None = all tasks)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    model.eval()
    device = image.device
    
    if task_names is None:
        task_names = ['size_cat', 'enhancement', 'edema_cat', 'location', 'laterality', 'shape', 'mass_effect']
    
    # Get predictions
    with torch.no_grad():
        outputs = model(image, input_ids, attention_mask)
        predictions = {}
        for task in task_names:
            logits = outputs[task]
            if logits.shape[1] == 1:  # Binary
                probs = torch.sigmoid(logits)
                pred = (probs > 0.5).long().item()
                prob = probs[0, 0].item()
            else:
                probs = torch.softmax(logits, dim=1)
                pred = torch.argmax(logits, dim=1).item()
                prob = probs[0, pred].item()
            predictions[task] = {'pred': pred, 'prob': prob, 'logits': logits}
    
    print(f"\nPredictions for {subject_id}:")
    for task, pred_info in predictions.items():
        print(f"  {task}: pred={pred_info['pred']}, confidence={pred_info['prob']:.4f}")
    
    # Grad-CAM visualization for each task
    # Get the last convolutional layer from image encoder
    if isinstance(model.image_encoder, ImageEncoder2D):
        # Find a suitable layer for 2D
        target_layer = model.image_encoder.encoder[-3]  # Last conv layer before pooling
    elif isinstance(model.image_encoder, ImageEncoder3D):
        target_layer = model.image_encoder.encoder[-3]  # Last conv layer before pooling
    else:
        # Fallback
        target_layer = list(model.image_encoder.modules())[-1]
    
    # Generate Grad-CAM for each task
    for task in task_names[:3]:  # Limit to first 3 tasks to avoid too many images
        try:
            gradcam = GradCAM(model, target_layer)
            cam = gradcam.generate_cam(image, task_name=task)
            
            # Visualize
            image_np = image.squeeze(0).cpu().numpy()  # (C, H, W) or (C, D, H, W)
            
            if len(image_np.shape) == 4:  # 3D
                slice_idx = image_np.shape[1] // 2
                gradcam_path = os.path.join(output_dir, f"{subject_id}_gradcam_{task}.png")
                visualize_gradcam_2d(image_np, cam, slice_idx=slice_idx, 
                                    output_path=gradcam_path, task_name=task)
            else:  # 2D
                gradcam_path = os.path.join(output_dir, f"{subject_id}_gradcam_{task}.png")
                visualize_gradcam_2d(image_np, cam, output_path=gradcam_path, task_name=task)
        except Exception as e:
            print(f"Warning: Could not generate Grad-CAM for {task}: {e}")
    
    # BERT token importance for a key task
    try:
        bert_path = os.path.join(output_dir, f"{subject_id}_bert_importance.png")
        visualize_bert_attention(model, input_ids, attention_mask, tokenizer, 
                                task_name='size_cat', output_path=bert_path)
    except Exception as e:
        print(f"Warning: Could not generate BERT visualization: {e}")
    
    print(f"\nExplanations saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    from dataset_v2 import MultimodalBraTSDatasetV2
    
    parser = argparse.ArgumentParser(description="Generate model explanations")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to trained model checkpoint")
    parser.add_argument("--pairs_file", type=str, required=True,
                       help="Path to pairs.jsonl file")
    parser.add_argument("--processed_dir", type=str, required=True,
                       help="Directory with processed .npy files")
    parser.add_argument("--output_dir", type=str, default="./explanations",
                       help="Output directory for visualizations")
    parser.add_argument("--subject_id", type=str, default=None,
                       help="Specific subject ID to explain (None = random)")
    parser.add_argument("--num_samples", type=int, default=5,
                       help="Number of samples to explain")
    parser.add_argument("--image_encoder_type", type=str, default="2d",
                       choices=["2d", "3d"],
                       help="Image encoder type")
    parser.add_argument("--text_model_name", type=str, default="emilyalsentzer/Bio_ClinicalBERT",
                       help="Text model name")
    parser.add_argument("--embedding_dim", type=int, default=512,
                       help="Embedding dimension")
    parser.add_argument("--fusion_method", type=str, default="concat",
                       choices=["concat", "add"],
                       help="Fusion method")
    
    args = parser.parse_args()
    
    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.model_path, map_location=device)
    
    # Load dataset to get num_classes
    dataset = MultimodalBraTSDatasetV2(args.pairs_file, args.processed_dir, 
                                       use_2d_slices=(args.image_encoder_type == "2d"))
    num_classes = dataset.get_num_classes()
    tokenizer = dataset.tokenizer
    
    # Recreate model
    model = MultimodalFusionModelV2(
        image_encoder_type=args.image_encoder_type,
        embedding_dim=args.embedding_dim,
        text_model_name=args.text_model_name,
        fusion_method=args.fusion_method,
        num_classes=num_classes
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded from {args.model_path}")
    
    # Generate explanations
    if args.subject_id:
        # Find specific subject
        idx = next((i for i, pair in enumerate(dataset.pairs) 
                   if pair['id'] == args.subject_id), None)
        if idx is None:
            print(f"Subject {args.subject_id} not found")
            exit(1)
        indices = [idx]
    else:
        # Random samples
        import random
        indices = random.sample(range(len(dataset)), min(args.num_samples, len(dataset)))
    
    for i, idx in enumerate(indices):
        sample = dataset[idx]
        subject_id = sample['subject_id']
        
        image = sample['image'].unsqueeze(0).to(device)
        input_ids = sample['input_ids'].unsqueeze(0).to(device)
        attention_mask = sample['attention_mask'].unsqueeze(0).to(device)
        
        explain_prediction(
            model, image, input_ids, attention_mask, tokenizer,
            args.output_dir, subject_id
        )

