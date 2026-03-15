"""
Training script for multimodal multi-label tumor characterization.
Handles 7 tasks with separate losses and metrics.
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset_v2 import MultimodalBraTSDatasetV2, MultimodalBraTSDataset3DV2
from model_v2 import MultimodalFusionModelV2


# Task names and their loss types
TASK_NAMES = ['size_cat', 'enhancement', 'edema_cat', 'location', 'laterality', 'shape', 'mass_effect']
BINARY_TASKS = ['enhancement', 'mass_effect']
MULTI_CLASS_TASKS = ['size_cat', 'edema_cat', 'location', 'laterality', 'shape']


def create_loss_functions(num_classes: dict = None):
    """
    Create loss functions for each task.
    Tasks with num_classes==2 get BCE (1 logit), others get CrossEntropy.
    """
    losses = {}
    
    if num_classes is None:
        # Default: use BINARY_TASKS list
        for task in BINARY_TASKS:
            losses[task] = nn.BCEWithLogitsLoss()
        for task in MULTI_CLASS_TASKS:
            losses[task] = nn.CrossEntropyLoss()
    else:
        # Use num_classes to determine loss type
        for task in TASK_NAMES:
            if num_classes.get(task, 2) == 2:
                losses[task] = nn.BCEWithLogitsLoss()
            else:
                losses[task] = nn.CrossEntropyLoss()
    
    return losses


def compute_task_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                        task_name: str, num_classes: int) -> dict:
    """Compute metrics for a single task."""
    # Guard against empty arrays
    if y_true.size == 0 or y_pred.size == 0:
        # Return NaN metrics for empty arrays
        return {
            'accuracy': float('nan'),
            'f1': float('nan'),
            'f1_macro': float('nan'),
            'f1_weighted': float('nan')
        }
    
    # Ensure valid integers (handle NaNs)
    y_true = np.nan_to_num(y_true, nan=-1).astype(int)
    y_pred = np.nan_to_num(y_pred, nan=-1).astype(int)
    
    # Filter out invalid labels if any
    valid_mask = (y_true >= 0) & (y_pred >= 0)
    if valid_mask.sum() == 0:
        return {
            'accuracy': float('nan'),
            'f1': float('nan'),
            'f1_macro': float('nan'),
            'f1_weighted': float('nan')
        }
    
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]
    
    # Determine if binary based on number of unique classes in true labels
    num_unique = len(np.unique(y_true))
    if num_unique <= 2:
        # Binary classification
        accuracy = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)
        return {
            'accuracy': accuracy,
            'f1': f1
        }
    else:
        # Multi-class classification
        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        return {
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted
        }


def train_epoch(model: nn.Module, dataloader: DataLoader, 
                loss_functions: dict, optimizer: optim.Optimizer, 
                device: torch.device, task_weights: dict = None) -> dict:
    """Train for one epoch."""
    model.train()
    
    if task_weights is None:
        task_weights = {task: 1.0 for task in TASK_NAMES}
    
    # Accumulators for metrics
    all_predictions = {task: [] for task in TASK_NAMES}
    all_labels = {task: [] for task in TASK_NAMES}
    total_loss = 0.0
    task_losses = {task: 0.0 for task in TASK_NAMES}
    
    for batch in tqdm(dataloader, desc="Training"):
        image = batch['image'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels_dict = batch['labels']
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(image, input_ids, attention_mask)
        
        # Compute losses for each task
        batch_loss = 0.0
        for task_name in TASK_NAMES:
            logits = outputs[task_name]
            labels = labels_dict[task_name].squeeze(1).to(device)
            
            # Check if this is a binary task (1 logit output) or multi-class (multiple logits)
            if logits.shape[1] == 1:
                # Binary task: squeeze logits and use BCE
                logits = logits.squeeze(1)
                loss = loss_functions[task_name](logits, labels.float())
            else:
                # Multi-class: use CrossEntropy
                loss = loss_functions[task_name](logits, labels)
            
            weighted_loss = task_weights[task_name] * loss
            batch_loss += weighted_loss
            task_losses[task_name] += loss.item()
        
        # Backward pass
        batch_loss.backward()
        optimizer.step()
        
        total_loss += batch_loss.item()
        
        # Collect predictions for metrics
        for task_name in TASK_NAMES:
            logits = outputs[task_name]
            labels = labels_dict[task_name].squeeze(1).cpu().numpy()
            
            # Ensure labels are valid integers
            labels = np.nan_to_num(labels, nan=-1).astype(int)
            
            # Check if binary (1 logit) or multi-class
            if logits.shape[1] == 1:
                probs = torch.sigmoid(logits.squeeze(1))
                preds = (probs > 0.5).long().cpu().numpy()
            else:
                preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            # Ensure predictions are valid
            preds = np.nan_to_num(preds, nan=-1).astype(int)
            
            all_predictions[task_name].extend(preds)
            all_labels[task_name].extend(labels)
    
    # Compute metrics
    metrics = {}
    avg_loss = total_loss / len(dataloader)
    metrics['loss'] = avg_loss
    
    for task_name in TASK_NAMES:
        task_loss = task_losses[task_name] / len(dataloader)
        metrics[f'{task_name}_loss'] = task_loss
        
        y_true = np.array(all_labels[task_name])
        y_pred = np.array(all_predictions[task_name])
        
        # Debug: print counts per task
        if len(y_true) > 0:
            print(f"  [TRAIN] {task_name}: n_true={y_true.size}, n_pred={y_pred.size}, unique_true={np.unique(y_true)}")
        else:
            print(f"  [TRAIN] {task_name}: n_true={y_true.size}, n_pred={y_pred.size}, unique_true=[]")
        
        num_classes = model.num_classes[task_name]
        task_metrics = compute_task_metrics(y_true, y_pred, task_name, num_classes)
        
        for metric_name, metric_value in task_metrics.items():
            metrics[f'{task_name}_{metric_name}'] = metric_value
    
    return metrics


def validate(model: nn.Module, dataloader: DataLoader, 
            loss_functions: dict, device: torch.device,
            task_weights: dict = None) -> dict:
    """Validate model."""
    model.eval()
    
    if task_weights is None:
        task_weights = {task: 1.0 for task in TASK_NAMES}
    
    all_predictions = {task: [] for task in TASK_NAMES}
    all_labels = {task: [] for task in TASK_NAMES}
    total_loss = 0.0
    task_losses = {task: 0.0 for task in TASK_NAMES}
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            image = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels_dict = batch['labels']
            
            # Forward pass
            outputs = model(image, input_ids, attention_mask)
            
            # Compute losses
            batch_loss = 0.0
            for task_name in TASK_NAMES:
                logits = outputs[task_name]
                labels = labels_dict[task_name].squeeze(1).to(device)
                
                # Check if binary (1 logit) or multi-class
                if logits.shape[1] == 1:
                    logits = logits.squeeze(1)
                    loss = loss_functions[task_name](logits, labels.float())
                else:
                    loss = loss_functions[task_name](logits, labels)
                
                weighted_loss = task_weights[task_name] * loss
                batch_loss += weighted_loss
                task_losses[task_name] += loss.item()
            
            total_loss += batch_loss.item()
            
            # Collect predictions
            for task_name in TASK_NAMES:
                logits = outputs[task_name]
                labels = labels_dict[task_name].squeeze(1).cpu().numpy()
                
                # Ensure labels are valid integers
                labels = np.nan_to_num(labels, nan=-1).astype(int)
                
                # Check if binary (1 logit) or multi-class
                if logits.shape[1] == 1:
                    probs = torch.sigmoid(logits.squeeze(1))
                    preds = (probs > 0.5).long().cpu().numpy()
                else:
                    preds = torch.argmax(logits, dim=1).cpu().numpy()
                
                # Ensure predictions are valid
                preds = np.nan_to_num(preds, nan=-1).astype(int)
                
                all_predictions[task_name].extend(preds.tolist())
                all_labels[task_name].extend(labels.tolist())
    
    # Compute metrics
    metrics = {}
    avg_loss = total_loss / len(dataloader)
    metrics['loss'] = avg_loss
    
    for task_name in TASK_NAMES:
        task_loss = task_losses[task_name] / len(dataloader)
        metrics[f'{task_name}_loss'] = task_loss
        
        y_true = np.array(all_labels[task_name])
        y_pred = np.array(all_predictions[task_name])
        
        # Debug: print counts per task
        if len(y_true) > 0:
            print(f"  [VAL] {task_name}: n_true={y_true.size}, n_pred={y_pred.size}, unique_true={np.unique(y_true)}")
        else:
            print(f"  [VAL] {task_name}: n_true={y_true.size}, n_pred={y_pred.size}, unique_true=[]")
        
        num_classes = model.num_classes[task_name]
        task_metrics = compute_task_metrics(y_true, y_pred, task_name, num_classes)
        
        for metric_name, metric_value in task_metrics.items():
            metrics[f'{task_name}_{metric_name}'] = metric_value
    
    return metrics


def train(model: nn.Module,
         train_loader: DataLoader,
         val_loader: DataLoader,
         num_epochs: int,
         learning_rate: float,
         device: torch.device,
         output_dir: str,
         task_weights: dict = None,
         save_best: bool = True,
         resume_from: str = None):
    """Full training loop.
    
    Args:
        resume_from: Path to checkpoint file to resume from. If provided, loads model,
                    optimizer state, and continues from saved epoch.
    """
    
    # Setup
    loss_functions = create_loss_functions(model.num_classes)
    
    # Separate learning rates for image and text encoders
    image_params = list(model.image_encoder.parameters())
    text_params = list(model.text_encoder.parameters())
    fusion_params = list(model.fusion_layers.parameters()) + list(model.heads.parameters())
    
    optimizer = optim.AdamW([
        {'params': image_params, 'lr': learning_rate},
        {'params': text_params, 'lr': learning_rate * 0.1},  # Lower LR for pretrained BERT
        {'params': fusion_params, 'lr': learning_rate}
    ], weight_decay=1e-4)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=os.path.join(output_dir, 'tensorboard'))
    
    # Training history
    train_losses = []
    val_losses = []
    train_metrics_history = []
    val_metrics_history = []
    best_val_loss = float('inf')
    start_epoch = 0
    
    # Resume from checkpoint if provided
    if resume_from and os.path.exists(resume_from):
        print(f"\n🔄 Resuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from, map_location=device)
        
        # Load model state
        model.load_state_dict(checkpoint['model_state_dict'])
        print("  ✓ Loaded model weights")
        
        # Load optimizer state
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("  ✓ Loaded optimizer state")
        
        # Get starting epoch (epoch in checkpoint is 0-indexed, so add 1 for display)
        start_epoch = checkpoint.get('epoch', 0) + 1
        print(f"  ✓ Resuming from epoch {start_epoch}")
        
        # Load best validation loss if available
        if 'val_loss' in checkpoint:
            best_val_loss = checkpoint['val_loss']
            print(f"  ✓ Best validation loss so far: {best_val_loss:.4f}")
        
        # Try to load training history
        history_path = os.path.join(output_dir, 'training_history.json')
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)
                train_losses = history.get('train_losses', [])
                val_losses = history.get('val_losses', [])
                train_metrics_history = history.get('train_metrics', [])
                val_metrics_history = history.get('val_metrics', [])
            print(f"  ✓ Loaded training history ({len(train_losses)} epochs)")
        
        # Adjust scheduler if needed (restore LR from optimizer)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  ✓ Current learning rate: {current_lr:.6f}")
    else:
        if resume_from:
            print(f"⚠️  Warning: Checkpoint file not found: {resume_from}")
            print("   Starting training from scratch...")
    
    total_epochs = num_epochs  # Total epochs to train (including resumed)
    remaining_epochs = total_epochs - start_epoch
    
    if start_epoch > 0:
        print(f"\n📊 Training Summary:")
        print(f"   Already completed: {start_epoch} epochs")
        print(f"   Remaining epochs: {remaining_epochs}")
        print(f"   Total epochs (this run): {total_epochs}")
    else:
        print(f"\nStarting training for {num_epochs} epochs...")
    
    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")
    
    for epoch in range(start_epoch, total_epochs):
        print(f"\nEpoch {epoch + 1}/{total_epochs}")
        print("-" * 80)
        
        # Train
        train_metrics = train_epoch(model, train_loader, loss_functions, optimizer, device, task_weights)
        train_losses.append(train_metrics['loss'])
        train_metrics_history.append(train_metrics)
        
        print(f"Train - Loss: {train_metrics['loss']:.4f}")
        for task in TASK_NAMES:
            acc_key = f'{task}_accuracy'
            if acc_key in train_metrics:
                print(f"  {task}: Acc={train_metrics[acc_key]:.4f}, Loss={train_metrics[f'{task}_loss']:.4f}")
        
        # Validate
        val_metrics = validate(model, val_loader, loss_functions, device, task_weights)
        val_losses.append(val_metrics['loss'])
        val_metrics_history.append(val_metrics)
        
        print(f"Val   - Loss: {val_metrics['loss']:.4f}")
        for task in TASK_NAMES:
            acc_key = f'{task}_accuracy'
            if acc_key in val_metrics:
                print(f"  {task}: Acc={val_metrics[acc_key]:.4f}, Loss={val_metrics[f'{task}_loss']:.4f}")
        
        # Learning rate scheduling
        scheduler.step(val_metrics['loss'])
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning rate: {current_lr:.6f}")
        
        # TensorBoard logging (use epoch number for continuity)
        writer.add_scalar('Loss/Train', train_metrics['loss'], epoch)
        writer.add_scalar('Loss/Val', val_metrics['loss'], epoch)
        
        for task in TASK_NAMES:
            writer.add_scalar(f'Loss/{task}/Train', train_metrics[f'{task}_loss'], epoch)
            writer.add_scalar(f'Loss/{task}/Val', val_metrics[f'{task}_loss'], epoch)
            
            acc_key = f'{task}_accuracy'
            if acc_key in train_metrics:
                writer.add_scalar(f'Accuracy/{task}/Train', train_metrics[acc_key], epoch)
                writer.add_scalar(f'Accuracy/{task}/Val', val_metrics[acc_key], epoch)
        
        writer.add_scalar('LearningRate', current_lr, epoch)
        
        # Save best model
        if save_best and val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_metrics['loss'],
                'val_metrics': val_metrics,
                'num_classes': model.num_classes
            }, os.path.join(output_dir, 'best_model.pth'))
            print(f"Saved best model (val_loss: {best_val_loss:.4f})")
        
        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'num_classes': model.num_classes
        }, os.path.join(output_dir, 'checkpoint.pth'))
    
    writer.close()
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_metrics': train_metrics_history,
        'val_metrics': val_metrics_history
    }
    with open(os.path.join(output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"\nTraining complete! Results saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train multimodal multi-label tumor characterization model")
    parser.add_argument("--pairs_file", type=str, required=True,
                       help="Path to pairs.jsonl file")
    parser.add_argument("--processed_dir", type=str, required=True,
                       help="Directory with processed .npy files")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                       help="Output directory for models and logs")
    parser.add_argument("--image_encoder_type", type=str, default="2d",
                       choices=["2d", "3d"],
                       help="Image encoder type")
    parser.add_argument("--text_model_name", type=str, default="emilyalsentzer/Bio_ClinicalBERT",
                       help="HuggingFace model name for text encoder")
    parser.add_argument("--embedding_dim", type=int, default=512,
                       help="Embedding dimension")
    parser.add_argument("--fusion_method", type=str, default="concat",
                       choices=["concat", "add"],
                       help="Fusion method")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size")
    parser.add_argument("--num_epochs", type=int, default=50,
                       help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Learning rate")
    parser.add_argument("--val_split", type=float, default=0.2,
                       help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--use_2d_slices", action="store_true",
                       help="Use 2D slices instead of 3D volumes")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint file to resume training from")
    
    args = parser.parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save arguments
    with open(os.path.join(args.output_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    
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
    
    # Get number of classes from dataset
    num_classes = dataset.get_num_classes()
    
    # Split dataset
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Number of classes per task: {num_classes}")
    
    # Create model
    model = MultimodalFusionModelV2(
        image_encoder_type=args.image_encoder_type,
        in_channels=4,
        text_model_name=args.text_model_name,
        embedding_dim=args.embedding_dim,
        fusion_method=args.fusion_method,
        num_classes=num_classes
    ).to(device)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Task weights (can be adjusted for class imbalance)
    task_weights = {task: 1.0 for task in TASK_NAMES}
    
    # Train
    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        device=device,
        output_dir=args.output_dir,
        task_weights=task_weights,
        save_best=True,
        resume_from=args.resume
    )


if __name__ == "__main__":
    main()

