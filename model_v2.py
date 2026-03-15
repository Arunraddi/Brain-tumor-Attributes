"""
Multimodal fusion model for multi-label tumor characterization.
Combines CNN/3D CNN for image encoding with BERT for text encoding.
Has 7 output heads for multi-task learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from typing import Dict, Optional

# Import base encoders from helper module
from model_helpers import ImageEncoder2D, ImageEncoder3D, TextEncoder


class MultimodalFusionModelV2(nn.Module):
    """
    Multimodal fusion model with 7 output heads for tumor characterization.
    """
    
    def __init__(self,
                 image_encoder_type: str = "2d",
                 in_channels: int = 4,
                 text_model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
                 embedding_dim: int = 512,
                 fusion_method: str = "concat",
                 num_classes: Dict[str, int] = None):
        """
        Initialize multimodal model with multi-task heads.
        
        Args:
            image_encoder_type: "2d" or "3d"
            in_channels: Number of input image channels (modalities)
            text_model_name: HuggingFace model name for text encoder
            embedding_dim: Dimension of fused embeddings
            fusion_method: "concat" or "add"
            num_classes: Dictionary with number of classes for each task
        """
        super().__init__()
        
        self.fusion_method = fusion_method
        
        # Default number of classes for each task
        if num_classes is None:
            num_classes = {
                'size_cat': 3,      # Small, Medium, Large
                'enhancement': 2,   # Yes, No
                'edema_cat': 3,     # Mild, Moderate, Severe
                'location': 9,      # Various locations (will be set dynamically)
                'laterality': 3,   # Left, Right, Bilateral
                'shape': 2,        # Regular, Irregular
                'mass_effect': 2    # Present, Absent
            }
        
        self.num_classes = num_classes
        
        # Image encoder
        if image_encoder_type == "2d":
            self.image_encoder = ImageEncoder2D(in_channels, embedding_dim)
        elif image_encoder_type == "3d":
            self.image_encoder = ImageEncoder3D(in_channels, embedding_dim)
        else:
            raise ValueError(f"Unknown image_encoder_type: {image_encoder_type}")
        
        # Text encoder
        self.text_encoder = TextEncoder(text_model_name, embedding_dim)
        
        # Fusion
        if fusion_method == "concat":
            fusion_dim = embedding_dim * 2
        elif fusion_method == "add":
            fusion_dim = embedding_dim
        else:
            raise ValueError(f"Unknown fusion_method: {fusion_method}")
        
        # Shared fusion layers
        self.fusion_layers = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5)
        )
        
        # Task-specific heads (binary tasks -> 1 output logit)
        heads = {}
        for task, n in num_classes.items():
            if n == 2:
                heads[task] = nn.Linear(256, 1)   # single logit for BCEWithLogitsLoss
            else:
                heads[task] = nn.Linear(256, n)
        self.heads = nn.ModuleDict(heads)
    
    def forward(self, image: torch.Tensor, input_ids: torch.Tensor, 
                attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            image: Image tensor (B, C, H, W) or (B, C, D, H, W)
            input_ids: Tokenized text input IDs (B, L)
            attention_mask: Attention mask (B, L)
            
        Returns:
            Dictionary with logits for each task
        """
        # Encode image
        image_embedding = self.image_encoder(image)  # (B, embedding_dim)
        
        # Encode text
        text_embedding = self.text_encoder(input_ids, attention_mask)  # (B, embedding_dim)
        
        # Fuse
        if self.fusion_method == "concat":
            fused = torch.cat([image_embedding, text_embedding], dim=1)  # (B, 2*embedding_dim)
        elif self.fusion_method == "add":
            fused = image_embedding + text_embedding  # (B, embedding_dim)
        
        # Shared fusion processing
        shared_features = self.fusion_layers(fused)  # (B, 256)
        
        # Task-specific predictions
        outputs = {}
        for task_name, head in self.heads.items():
            outputs[task_name] = head(shared_features)  # (B, num_classes[task])
        
        return outputs
    
    def forward_image_only(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass with image only (for ablation)."""
        image_embedding = self.image_encoder(image)  # (B, embedding_dim)
        
        # Use zero text embedding
        batch_size = image_embedding.shape[0]
        device = image_embedding.device
        text_embedding = torch.zeros_like(image_embedding)
        
        # Fuse
        if self.fusion_method == "concat":
            fused = torch.cat([image_embedding, text_embedding], dim=1)
        else:
            fused = image_embedding + text_embedding
        
        shared_features = self.fusion_layers(fused)
        
        outputs = {}
        for task_name, head in self.heads.items():
            outputs[task_name] = head(shared_features)
        
        return outputs
    
    def forward_text_only(self, input_ids: torch.Tensor, 
                         attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass with text only (for ablation)."""
        text_embedding = self.text_encoder(input_ids, attention_mask)  # (B, embedding_dim)
        
        # Use zero image embedding
        batch_size = text_embedding.shape[0]
        device = text_embedding.device
        image_embedding = torch.zeros_like(text_embedding)
        
        # Fuse
        if self.fusion_method == "concat":
            fused = torch.cat([image_embedding, text_embedding], dim=1)
        else:
            fused = image_embedding + text_embedding
        
        shared_features = self.fusion_layers(fused)
        
        outputs = {}
        for task_name, head in self.heads.items():
            outputs[task_name] = head(shared_features)
        
        return outputs
    
    def get_image_embedding(self, image: torch.Tensor) -> torch.Tensor:
        """Get image embedding only (for explainability)."""
        return self.image_encoder(image)
    
    def get_text_embedding(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Get text embedding only (for explainability)."""
        return self.text_encoder(input_ids, attention_mask)
    
    def update_num_classes(self, num_classes: Dict[str, int]):
        """Update number of classes for each task (useful for location which varies)."""
        self.num_classes = num_classes
        
        # Recreate heads with new class counts (binary tasks -> 1 output logit)
        heads = {}
        for task, n in num_classes.items():
            if n == 2:
                heads[task] = nn.Linear(256, 1)   # single logit for BCEWithLogitsLoss
            else:
                heads[task] = nn.Linear(256, n)
        self.heads = nn.ModuleDict(heads)

