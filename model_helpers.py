"""
Helper modules for multimodal fusion model.
Provides ImageEncoder2D, ImageEncoder3D, and TextEncoder.
"""

import torch
import torch.nn as nn
from transformers import AutoModel
from typing import Optional


def init_weights(m):
    """Initialize weights for linear and convolutional layers."""
    if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv3d)):
        nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
        if getattr(m, 'bias', None) is not None:
            nn.init.constant_(m.bias, 0)


class ImageEncoder2D(nn.Module):
    """Lightweight 2D encoder for slice-mode. Input: (B, C, H, W) -> output: (B, embedding_dim)"""
    
    def __init__(self, in_channels: int = 4, embedding_dim: int = 512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1), 
            nn.BatchNorm2d(32), 
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), 
            nn.BatchNorm2d(64), 
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), 
            nn.BatchNorm2d(128), 
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(128, embedding_dim)
        self.apply(init_weights)
    
    def forward(self, x):
        # x: (B, C, H, W)
        h = self.encoder(x).view(x.size(0), -1)
        return self.fc(h)  # (B, embedding_dim)


class ImageEncoder3D(nn.Module):
    """Lightweight 3D encoder. Input: (B, C, D, H, W) -> output: (B, embedding_dim)"""
    
    def __init__(self, in_channels: int = 4, embedding_dim: int = 512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 16, 3, padding=1), 
            nn.BatchNorm3d(16), 
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(16, 32, 3, padding=1), 
            nn.BatchNorm3d(32), 
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, 3, padding=1), 
            nn.BatchNorm3d(64), 
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1)
        )
        self.fc = nn.Linear(64, embedding_dim)
        self.apply(init_weights)
    
    def forward(self, x):
        # x: (B, C, D, H, W)
        h = self.encoder(x).view(x.size(0), -1)
        return self.fc(h)  # (B, embedding_dim)


class TextEncoder(nn.Module):
    """Wraps a HuggingFace model and projects CLS token to embedding_dim."""
    
    def __init__(self, model_name: str = "bert-base-uncased", embedding_dim: int = 512, freeze: bool = False):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.proj = nn.Linear(hidden, embedding_dim)
        
        if freeze:
            for p in self.bert.parameters():
                p.requires_grad = False
        
        self.apply(init_weights)
    
    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # (B, hidden)
        return self.proj(cls)  # (B, embedding_dim)

