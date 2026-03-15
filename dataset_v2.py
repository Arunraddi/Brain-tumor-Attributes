"""
PyTorch Dataset for multimodal multi-label tumor characterization.
Handles image loading, text tokenization, and multi-label extraction.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from typing import Dict, Optional


# Label mappings for categorical attributes
SIZE_CATEGORIES = ['Small', 'Medium', 'Large']
EDEMA_CATEGORIES = ['Mild', 'Moderate', 'Severe']
# Note: LOCATION_CATEGORIES are built dynamically from dataset
LATERALITY_CATEGORIES = ['left', 'right', 'bilateral']
SHAPE_CATEGORIES = ['regular', 'irregular']


class MultimodalBraTSDatasetV2(Dataset):
    """
    Dataset for multimodal multi-label tumor characterization.
    Returns image tensors, tokenized text, and multi-label targets.
    """
    
    def __init__(self,
                 pairs_file: str,
                 processed_dir: str,
                 tokenizer_name: str = "emilyalsentzer/Bio_ClinicalBERT",
                 max_length: int = 128,
                 use_2d_slices: bool = False,
                 slice_idx: Optional[int] = None):
        """
        Initialize dataset.
        
        Args:
            pairs_file: Path to JSONL file with labels and reports
            processed_dir: Directory containing processed .npy files
            tokenizer_name: HuggingFace tokenizer name
            max_length: Maximum sequence length for tokenization
            use_2d_slices: If True, return 2D slices instead of 3D volumes
            slice_idx: If use_2d_slices=True, specific slice index (None = random)
        """
        self.processed_dir = processed_dir
        self.max_length = max_length
        self.use_2d_slices = use_2d_slices
        self.slice_idx = slice_idx
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load pairs
        self.pairs = []
        with open(pairs_file, 'r') as f:
            for line in f:
                if line.strip():
                    self.pairs.append(json.loads(line))
        
        # Build label mappings
        self._build_label_mappings()
        
        print(f"Loaded {len(self.pairs)} subject pairs")
        print(f"Size categories: {SIZE_CATEGORIES}")
        print(f"Edema categories: {EDEMA_CATEGORIES}")
        print(f"Location categories: {len(self.location_to_idx)} unique locations")
    
    def _build_label_mappings(self):
        """Build mappings for categorical labels."""
        # Collect all unique locations
        all_locations = set()
        for pair in self.pairs:
            if 'labels' in pair:
                loc = pair['labels'].get('location', 'unknown')
                all_locations.add(loc)
        
        # Create location mapping (handle unknown locations)
        self.location_to_idx = {}
        idx = 0
        for loc in sorted(all_locations):
            self.location_to_idx[loc] = idx
            idx += 1
        # Add 'unknown' if not present
        if 'unknown' not in self.location_to_idx:
            self.location_to_idx['unknown'] = len(self.location_to_idx)
        
        self.num_locations = len(self.location_to_idx)
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def _encode_labels(self, labels: Dict) -> Dict[str, torch.Tensor]:
        """
        Encode labels into tensor format for multi-task learning.
        
        Returns:
            Dictionary with encoded labels for each task
        """
        # 1. Size category (3-class)
        size_cat = labels.get('size_cat', 'Medium')
        size_idx = SIZE_CATEGORIES.index(size_cat) if size_cat in SIZE_CATEGORIES else 1
        size_label = torch.LongTensor([size_idx])
        
        # 2. Enhancement (binary)
        enhancement = labels.get('enhancement', False)
        enhancement_label = torch.LongTensor([1 if enhancement else 0])
        
        # 3. Edema category (3-class)
        edema_cat = labels.get('edema_cat', 'Mild')
        edema_idx = EDEMA_CATEGORIES.index(edema_cat) if edema_cat in EDEMA_CATEGORIES else 0
        edema_label = torch.LongTensor([edema_idx])
        
        # 4. Location (multi-class)
        location = labels.get('location', 'unknown')
        location_idx = self.location_to_idx.get(location, self.location_to_idx.get('unknown', 0))
        location_label = torch.LongTensor([location_idx])
        
        # 5. Laterality (3-class)
        laterality = labels.get('laterality', 'right')
        laterality_idx = LATERALITY_CATEGORIES.index(laterality) if laterality in LATERALITY_CATEGORIES else 1
        laterality_label = torch.LongTensor([laterality_idx])
        
        # 6. Shape (2-class)
        shape = labels.get('shape', 'regular')
        shape_idx = SHAPE_CATEGORIES.index(shape) if shape in SHAPE_CATEGORIES else 0
        shape_label = torch.LongTensor([shape_idx])
        
        # 7. Mass effect (binary)
        mass_effect = labels.get('mass_effect', False)
        mass_effect_label = torch.LongTensor([1 if mass_effect else 0])
        
        return {
            'size_cat': size_label,
            'enhancement': enhancement_label,
            'edema_cat': edema_label,
            'location': location_label,
            'laterality': laterality_label,
            'shape': shape_label,
            'mass_effect': mass_effect_label
        }
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            Dictionary with:
                - image: Image tensor (C, D, H, W) or (C, H, W) if 2D
                - input_ids: Tokenized text input IDs
                - attention_mask: Attention mask for text
                - labels: Dictionary with all 7 label tensors
        """
        pair = self.pairs[idx]
        subject_id = pair['id']
        
        # Load image
        image_path = pair.get('image_npy', os.path.join(self.processed_dir, f"{subject_id}_image.npy"))
        if not os.path.exists(image_path):
            # Try alternative path
            image_path = os.path.join(self.processed_dir, f"{subject_id}_image.npy")
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = np.load(image_path, allow_pickle=False)  # Shape: (4, D, H, W)
        
        if self.use_2d_slices:
            # Extract 2D slice
            if self.slice_idx is not None:
                slice_idx = self.slice_idx
            else:
                # Use middle slice or random slice during training
                slice_idx = image.shape[1] // 2
            
            image = image[:, slice_idx, :, :]  # Shape: (4, H, W)
        
        # Convert to tensor
        image = torch.FloatTensor(image)
        
        # Tokenize text
        # Handle report as string or dict with 'full_text' key
        full_text = pair.get('report', "")
        if isinstance(full_text, dict) and 'full_text' in full_text:
            full_text = full_text['full_text']
        if not full_text:
            full_text = "No report available."
        
        encoded = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].squeeze(0)
        attention_mask = encoded['attention_mask'].squeeze(0)
        
        # Encode labels
        labels = pair.get('labels', {})
        encoded_labels = self._encode_labels(labels)
        
        return {
            'image': image,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': encoded_labels,
            'subject_id': subject_id
        }
    
    def get_num_classes(self) -> Dict[str, int]:
        """Get number of classes for each task."""
        return {
            'size_cat': len(SIZE_CATEGORIES),
            'enhancement': 2,
            'edema_cat': len(EDEMA_CATEGORIES),
            'location': self.num_locations,
            'laterality': len(LATERALITY_CATEGORIES),
            'shape': len(SHAPE_CATEGORIES),
            'mass_effect': 2
        }


class MultimodalBraTSDataset3DV2(Dataset):
    """
    Alternative dataset that returns full 3D volumes for multi-label learning.
    """
    
    def __init__(self,
                 pairs_file: str,
                 processed_dir: str,
                 tokenizer_name: str = "emilyalsentzer/Bio_ClinicalBERT",
                 max_length: int = 128):
        """
        Initialize 3D dataset.
        
        Args:
            pairs_file: Path to JSONL file with labels and reports
            processed_dir: Directory containing processed .npy files
            tokenizer_name: HuggingFace tokenizer name
            max_length: Maximum sequence length for tokenization
        """
        self.processed_dir = processed_dir
        self.max_length = max_length
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load pairs
        self.pairs = []
        with open(pairs_file, 'r') as f:
            for line in f:
                if line.strip():
                    self.pairs.append(json.loads(line))
        
        # Build label mappings
        self._build_label_mappings()
        
        print(f"Loaded {len(self.pairs)} subject pairs (3D mode)")
    
    def _build_label_mappings(self):
        """Build mappings for categorical labels."""
        all_locations = set()
        for pair in self.pairs:
            if 'labels' in pair:
                loc = pair['labels'].get('location', 'unknown')
                all_locations.add(loc)
        
        self.location_to_idx = {}
        idx = 0
        for loc in sorted(all_locations):
            self.location_to_idx[loc] = idx
            idx += 1
        if 'unknown' not in self.location_to_idx:
            self.location_to_idx['unknown'] = len(self.location_to_idx)
        
        self.num_locations = len(self.location_to_idx)
    
    def _encode_labels(self, labels: Dict) -> Dict[str, torch.Tensor]:
        """Encode labels into tensor format."""
        size_cat = labels.get('size_cat', 'Medium')
        size_idx = SIZE_CATEGORIES.index(size_cat) if size_cat in SIZE_CATEGORIES else 1
        size_label = torch.LongTensor([size_idx])
        
        enhancement = labels.get('enhancement', False)
        enhancement_label = torch.LongTensor([1 if enhancement else 0])
        
        edema_cat = labels.get('edema_cat', 'Mild')
        edema_idx = EDEMA_CATEGORIES.index(edema_cat) if edema_cat in EDEMA_CATEGORIES else 0
        edema_label = torch.LongTensor([edema_idx])
        
        location = labels.get('location', 'unknown')
        location_idx = self.location_to_idx.get(location, self.location_to_idx.get('unknown', 0))
        location_label = torch.LongTensor([location_idx])
        
        laterality = labels.get('laterality', 'right')
        laterality_idx = LATERALITY_CATEGORIES.index(laterality) if laterality in LATERALITY_CATEGORIES else 1
        laterality_label = torch.LongTensor([laterality_idx])
        
        shape = labels.get('shape', 'regular')
        shape_idx = SHAPE_CATEGORIES.index(shape) if shape in SHAPE_CATEGORIES else 0
        shape_label = torch.LongTensor([shape_idx])
        
        mass_effect = labels.get('mass_effect', False)
        mass_effect_label = torch.LongTensor([1 if mass_effect else 0])
        
        return {
            'size_cat': size_label,
            'enhancement': enhancement_label,
            'edema_cat': edema_label,
            'location': location_label,
            'laterality': laterality_label,
            'shape': shape_label,
            'mass_effect': mass_effect_label
        }
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single 3D sample."""
        pair = self.pairs[idx]
        subject_id = pair['id']
        
        # Load image
        image_path = pair.get('image_npy', os.path.join(self.processed_dir, f"{subject_id}_image.npy"))
        if not os.path.exists(image_path):
            image_path = os.path.join(self.processed_dir, f"{subject_id}_image.npy")
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = np.load(image_path, allow_pickle=False)  # Shape: (4, D, H, W)
        image = torch.FloatTensor(image)
        
        # Tokenize text
        # Handle report as string or dict with 'full_text' key
        full_text = pair.get('report', "")
        if isinstance(full_text, dict) and 'full_text' in full_text:
            full_text = full_text['full_text']
        if not full_text:
            full_text = "No report available."
        
        encoded = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].squeeze(0)
        attention_mask = encoded['attention_mask'].squeeze(0)
        
        # Encode labels
        labels = pair.get('labels', {})
        encoded_labels = self._encode_labels(labels)
        
        return {
            'image': image,
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': encoded_labels,
            'subject_id': subject_id
        }
    
    def get_num_classes(self) -> Dict[str, int]:
        """Get number of classes for each task."""
        return {
            'size_cat': len(SIZE_CATEGORIES),
            'enhancement': 2,
            'edema_cat': len(EDEMA_CATEGORIES),
            'location': self.num_locations,
            'laterality': len(LATERALITY_CATEGORIES),
            'shape': len(SHAPE_CATEGORIES),
            'mass_effect': 2
        }

