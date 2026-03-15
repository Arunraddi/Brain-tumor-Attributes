"""
Streamlit app for multimodal brain tumor characterization inference.
Allows users to load data from pairs.jsonl or upload .npy files and text manually.
"""

import streamlit as st
import torch
import numpy as np
import json
import os
from typing import Dict, Optional
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch.nn.functional as F

# Import AutoTokenizer - handle import errors gracefully
try:
    from transformers import AutoTokenizer
except ImportError as e:
    import sys
    st.error(f"❌ **Import Error**: Could not import `AutoTokenizer` from `transformers`")
    st.error(f"Error details: {str(e)}")
    st.markdown("""
    **Solution**: Please run the following command in your terminal:
    ```bash
    pip install --upgrade transformers
    ```
    
    Or if using conda:
    ```bash
    conda install -c conda-forge transformers
    ```
    
    Then restart the Streamlit app.
    """)
    st.stop()

from model_v2 import MultimodalFusionModelV2
from dataset_v2 import MultimodalBraTSDatasetV2
from model_helpers import ImageEncoder2D, ImageEncoder3D

# Page config
st.set_page_config(
    page_title="Brain Tumor Characterization",
    page_icon="🧠",
    layout="wide"
)

# Task names and their label mappings
TASK_NAMES = ['size_cat', 'enhancement', 'edema_cat', 'location', 'laterality', 'shape', 'mass_effect']

SIZE_CATEGORIES = ['Small', 'Medium', 'Large']
EDEMA_CATEGORIES = ['Mild', 'Moderate', 'Severe']
LOCATION_CATEGORIES = []  # Will be loaded dynamically
LATERALITY_CATEGORIES = ['Left', 'Right', 'Bilateral']
SHAPE_CATEGORIES = ['Regular', 'Irregular']
ENHANCEMENT_CATEGORIES = ['No', 'Yes']
MASS_EFFECT_CATEGORIES = ['Absent', 'Present']

# Model configuration (from training args)
MODEL_CONFIG = {
    'image_encoder_type': '2d',
    'text_model_name': 'distilbert-base-uncased',
    'embedding_dim': 256,
    'fusion_method': 'concat',
    'use_2d_slices': True,
    'max_length': 128
}

@st.cache_resource
def load_model(model_path: str, num_classes: Dict[str, int]):
    """Load trained model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = MultimodalFusionModelV2(
        image_encoder_type=MODEL_CONFIG['image_encoder_type'],
        in_channels=4,
        text_model_name=MODEL_CONFIG['text_model_name'],
        embedding_dim=MODEL_CONFIG['embedding_dim'],
        fusion_method=MODEL_CONFIG['fusion_method'],
        num_classes=num_classes
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, device

@st.cache_resource
def load_tokenizer():
    """Load tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIG['text_model_name'])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

@st.cache_data
def load_pairs_jsonl(pairs_file: str):
    """Load pairs from JSONL file."""
    pairs = []
    if os.path.exists(pairs_file):
        with open(pairs_file, 'r') as f:
            for line in f:
                if line.strip():
                    pairs.append(json.loads(line))
    return pairs

def preprocess_image(image_npy: np.ndarray, use_2d_slices: bool = True, device: torch.device = None) -> torch.Tensor:
    """Preprocess image for inference."""
    if use_2d_slices:
        # Extract middle slice
        slice_idx = image_npy.shape[1] // 2
        image = image_npy[:, slice_idx, :, :]  # (4, H, W)
    else:
        image = image_npy  # (4, D, H, W)
    
    tensor = torch.FloatTensor(image).unsqueeze(0)  # Add batch dimension
    if device is not None:
        tensor = tensor.to(device)
    return tensor

def tokenize_text(text: str, tokenizer) -> Dict[str, torch.Tensor]:
    """Tokenize text for inference."""
    encoded = tokenizer(
        text,
        max_length=MODEL_CONFIG['max_length'],
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    return {
        'input_ids': encoded['input_ids'],
        'attention_mask': encoded['attention_mask']
    }

def predict(model, image: torch.Tensor, input_ids: torch.Tensor, 
            attention_mask: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
    """Make predictions."""
    image = image.to(device)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    
    with torch.no_grad():
        outputs = model(image, input_ids, attention_mask)
    
    return outputs

def get_prediction_labels(outputs: Dict[str, torch.Tensor], 
                         location_categories: list, 
                         location_to_idx: Dict[str, int]) -> Dict[str, str]:
    """Convert model outputs to human-readable labels."""
    predictions = {}
    
    # Size category
    size_logits = outputs['size_cat']
    size_pred = torch.argmax(size_logits, dim=1).item()
    predictions['size_cat'] = SIZE_CATEGORIES[size_pred]
    predictions['size_cat_prob'] = torch.softmax(size_logits, dim=1)[0, size_pred].item()
    
    # Enhancement (binary)
    enh_logits = outputs['enhancement']
    enh_prob = torch.sigmoid(enh_logits).item()
    predictions['enhancement'] = 'Yes' if enh_prob > 0.5 else 'No'
    predictions['enhancement_prob'] = enh_prob if enh_prob > 0.5 else 1 - enh_prob
    
    # Edema category
    edema_logits = outputs['edema_cat']
    edema_pred = torch.argmax(edema_logits, dim=1).item()
    predictions['edema_cat'] = EDEMA_CATEGORIES[edema_pred]
    predictions['edema_cat_prob'] = torch.softmax(edema_logits, dim=1)[0, edema_pred].item()
    
    # Location - need to map index back to location string
    location_logits = outputs['location']
    location_pred = torch.argmax(location_logits, dim=1).item()
    # Reverse mapping: idx -> location
    idx_to_location = {v: k for k, v in location_to_idx.items()}
    if location_pred in idx_to_location:
        predictions['location'] = idx_to_location[location_pred]
    else:
        predictions['location'] = f"Category {location_pred}"
    predictions['location_prob'] = torch.softmax(location_logits, dim=1)[0, location_pred].item()
    
    # Laterality
    laterality_logits = outputs['laterality']
    laterality_pred = torch.argmax(laterality_logits, dim=1).item()
    predictions['laterality'] = LATERALITY_CATEGORIES[laterality_pred]
    predictions['laterality_prob'] = torch.softmax(laterality_logits, dim=1)[0, laterality_pred].item()
    
    # Shape (binary)
    shape_logits = outputs['shape']
    shape_prob = torch.sigmoid(shape_logits).item()
    predictions['shape'] = 'Irregular' if shape_prob > 0.5 else 'Regular'
    predictions['shape_prob'] = shape_prob if shape_prob > 0.5 else 1 - shape_prob
    
    # Mass effect (binary)
    mass_logits = outputs['mass_effect']
    mass_prob = torch.sigmoid(mass_logits).item()
    predictions['mass_effect'] = 'Present' if mass_prob > 0.5 else 'Absent'
    predictions['mass_effect_prob'] = mass_prob if mass_prob > 0.5 else 1 - mass_prob
    
    return predictions

def visualize_image_slice(image_npy: np.ndarray, slice_idx: Optional[int] = None):
    """Visualize a 2D slice from the 3D volume."""
    if slice_idx is None:
        slice_idx = image_npy.shape[1] // 2
    
    # Extract slice for each modality
    t1w = image_npy[0, slice_idx, :, :]
    t1ce = image_npy[1, slice_idx, :, :]
    t2w = image_npy[2, slice_idx, :, :]
    flair = image_npy[3, slice_idx, :, :]
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    modalities = [t1w, t1ce, t2w, flair]
    titles = ['T1w', 'T1CE', 'T2w', 'FLAIR']
    
    for ax, mod, title in zip(axes, modalities, titles):
        ax.imshow(mod, cmap='gray')
        ax.set_title(title)
        ax.axis('off')
    
    plt.tight_layout()
    return fig


class GradCAM:
    """Grad-CAM implementation for CNN visualization."""
    
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.hook_handle_forward = self.target_layer.register_forward_hook(self.save_activation)
        self.hook_handle_backward = self.target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        """Save activation maps."""
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        """Save gradients."""
        if grad_output[0] is not None:
            self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_image: torch.Tensor, task_name: str = 'size_cat',
                     class_idx: int = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for a specific task.
        Note: Uses dummy text inputs internally (matching explain_v2.py)
        """
        self.model.eval()
        
        # Forward pass - need dummy text inputs
        batch_size = input_image.shape[0]
        device = input_image.device
        
        # Create dummy text inputs (matching explain_v2.py)
        dummy_input_ids = torch.zeros((batch_size, 128), dtype=torch.long, device=device)
        dummy_attention_mask = torch.ones((batch_size, 128), dtype=torch.long, device=device)
        
        # Forward through full model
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
        
        # Check if gradients and activations were captured
        if self.gradients is None or self.activations is None:
            raise ValueError("Gradients or activations not captured. Check target layer selection.")
        
        # Compute CAM
        gradients = self.gradients[0]  # (C, H, W) or (C, D, H, W)
        activations = self.activations[0]  # (C, H, W) or (C, D, H, W)
        
        # Global average pooling of gradients
        if len(gradients.shape) == 3:  # 2D: (C, H, W)
            weights = torch.mean(gradients, dim=(1, 2))  # (C,)
            cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=device)
            for i, w in enumerate(weights):
                cam += w * activations[i]
        else:  # 3D: (C, D, H, W)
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
    
    def __del__(self):
        """Clean up hooks."""
        if hasattr(self, 'hook_handle_forward'):
            self.hook_handle_forward.remove()
        if hasattr(self, 'hook_handle_backward'):
            self.hook_handle_backward.remove()


def visualize_gradcam_overlay(image_npy: np.ndarray, cam: np.ndarray, 
                               slice_idx: int, task_name: str):
    """Visualize Grad-CAM overlay on MRI slice."""
    # Extract slice for each modality
    t1w = image_npy[0, slice_idx, :, :]
    t1ce = image_npy[1, slice_idx, :, :]
    t2w = image_npy[2, slice_idx, :, :]
    flair = image_npy[3, slice_idx, :, :]
    
    modalities = [t1w, t1ce, t2w, flair]
    titles = ['T1w', 'T1CE', 'T2w', 'FLAIR']
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    for i, (mod, title) in enumerate(zip(modalities, titles)):
        # Normalize image
        img_norm = (mod - mod.min()) / (mod.max() - mod.min() + 1e-8)
        
        # Original
        axes[0, i].imshow(img_norm, cmap='gray')
        axes[0, i].set_title(f'{title} (Original)')
        axes[0, i].axis('off')
        
        # Overlay CAM
        axes[1, i].imshow(img_norm, cmap='gray', alpha=0.7)
        im = axes[1, i].imshow(cam, cmap='jet', alpha=0.5, interpolation='bilinear')
        axes[1, i].set_title(f'{title} (Grad-CAM)')
        axes[1, i].axis('off')
        plt.colorbar(im, ax=axes[1, i], fraction=0.046)
    
    plt.suptitle(f'Grad-CAM Visualization: {task_name}', fontsize=14, y=0.98)
    plt.tight_layout()
    return fig

# Main app
def main():
    # Check imports at startup
    try:
        from transformers import AutoTokenizer
        tokenizer_test = AutoTokenizer.from_pretrained("distilbert-base-uncased", use_fast=False)
    except Exception as e:
        st.error(f"❌ **Critical Error**: Cannot import or use AutoTokenizer")
        st.error(f"Error: {str(e)}")
        st.markdown("""
        **Please try the following:**
        
        1. **Clear Streamlit cache**:
           ```bash
           streamlit cache clear
           ```
        
        2. **Reinstall transformers**:
           ```bash
           pip uninstall transformers -y
           pip install transformers>=4.30.0
           ```
        
        3. **Restart Streamlit**:
           - Stop the app (Ctrl+C)
           - Run `streamlit run streamlit_app.py` again
        
        4. **Check Python environment**:
           Make sure Streamlit is using the same Python as your terminal.
           Check with: `streamlit --version` and `python --version`
        """)
        st.stop()
    
    st.title("🧠 Multimodal Brain Tumor Characterization")
    st.markdown("Upload MRI data and radiology reports to predict tumor characteristics")
    
    # Sidebar for model loading
    with st.sidebar:
        st.header("⚙️ Model Configuration")
        model_path = st.text_input(
            "Model Path",
            value="outputs_debug/best_model.pth",
            help="Path to trained model checkpoint"
        )
        
        pairs_file = st.text_input(
            "Pairs JSONL File",
            value="pairs.jsonl",
            help="Path to pairs.jsonl file"
        )
        
        processed_dir = st.text_input(
            "Processed Data Directory",
            value="data/processed",
            help="Directory containing processed .npy files"
        )
    
    # Load pairs if file exists
    pairs = []
    if os.path.exists(pairs_file):
        pairs = load_pairs_jsonl(pairs_file)
        st.sidebar.success(f"✅ Loaded {len(pairs)} subjects from {pairs_file}")
    
    # Build location mapping from pairs
    location_to_idx = {}
    if pairs:
        # Collect unique locations
        locations = set()
        for pair in pairs:
            if 'labels' in pair and 'location' in pair['labels']:
                locations.add(pair['labels']['location'])
        # Build mapping (same as dataset does)
        for idx, loc in enumerate(sorted(locations)):
            location_to_idx[loc] = idx
        if 'unknown' not in location_to_idx:
            location_to_idx['unknown'] = len(location_to_idx)
    
    # Load model (need num_classes from checkpoint or dataset)
    if os.path.exists(model_path):
        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            num_classes = checkpoint.get('num_classes', {
                'size_cat': 3,
                'enhancement': 2,
                'edema_cat': 3,
                'location': len(location_to_idx) if location_to_idx else 7,
                'laterality': 3,
                'shape': 2,
                'mass_effect': 2
            })
            
            model, device = load_model(model_path, num_classes)
            tokenizer = load_tokenizer()
            st.sidebar.success("✅ Model loaded successfully")
        except Exception as e:
            st.sidebar.error(f"❌ Error loading model: {str(e)}")
            st.stop()
    else:
        st.sidebar.error(f"❌ Model file not found: {model_path}")
        st.info("Please ensure the model path is correct in the sidebar.")
        st.stop()
    
    # Initialize session state for predictions
    if 'predictions_pairs' not in st.session_state:
        st.session_state.predictions_pairs = None
        st.session_state.image_tensor_pairs = None
        st.session_state.image_npy_pairs = None
        st.session_state.text_tokens_pairs = None
        st.session_state.slice_idx_pairs = None
    
    if 'predictions_upload' not in st.session_state:
        st.session_state.predictions_upload = None
        st.session_state.image_tensor_upload = None
        st.session_state.image_npy_upload = None
        st.session_state.text_tokens_upload = None
        st.session_state.slice_idx_upload = None
    
    # Main content area
    tab1, tab2 = st.tabs(["📋 Load from pairs.jsonl", "📤 Upload Files"])
    
    with tab1:
        st.header("Select from pairs.jsonl")
        
        if not pairs:
            st.warning(f"No pairs found in {pairs_file}. Please check the file path.")
        else:
            # Subject selection
            subject_ids = [pair['id'] for pair in pairs]
            selected_id = st.selectbox("Select Subject ID", subject_ids, key="subject_select_pairs")
            
            # Clear predictions if subject changed
            if 'last_selected_id_pairs' not in st.session_state:
                st.session_state.last_selected_id_pairs = None
            if st.session_state.last_selected_id_pairs != selected_id:
                st.session_state.predictions_pairs = None
                st.session_state.last_selected_id_pairs = selected_id
            
            if selected_id:
                # Find selected pair
                selected_pair = next((p for p in pairs if p['id'] == selected_id), None)
                
                if selected_pair:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("📊 Subject Information")
                        st.write(f"**Subject ID:** {selected_pair['id']}")
                        
                        if 'labels' in selected_pair:
                            st.write("**Ground Truth Labels:**")
                            labels = selected_pair['labels']
                            st.json(labels)
                    
                    with col2:
                        st.subheader("📝 Radiology Report")
                        report = selected_pair.get('report', 'No report available')
                        st.text_area("Report", report, height=200, disabled=True)
                    
                    # Load and display image
                    image_path = selected_pair.get('image_npy', 
                                                   os.path.join(processed_dir, f"{selected_id}_image.npy"))
                    
                    if os.path.exists(image_path):
                        image_npy = np.load(image_path, allow_pickle=False)
                        
                        st.subheader("🖼️ MRI Slice Visualization")
                        slice_idx = st.slider("Slice Index", 0, image_npy.shape[1] - 1, 
                                             image_npy.shape[1] // 2)
                        fig = visualize_image_slice(image_npy, slice_idx)
                        st.pyplot(fig)
                        
                        # Make prediction
                        if st.button("🔮 Predict", type="primary"):
                            with st.spinner("Making predictions..."):
                                # Preprocess
                                image_tensor = preprocess_image(image_npy, 
                                                               MODEL_CONFIG['use_2d_slices'],
                                                               device=device)
                                text_tokens = tokenize_text(report, tokenizer)
                                
                                # Predict
                                outputs = predict(model, image_tensor, 
                                                text_tokens['input_ids'],
                                                text_tokens['attention_mask'],
                                                device)
                                
                                # Get predictions
                                predictions = get_prediction_labels(outputs, [], location_to_idx)
                                
                                # Store in session state
                                st.session_state.predictions_pairs = predictions
                                st.session_state.image_tensor_pairs = image_tensor
                                st.session_state.image_npy_pairs = image_npy
                                st.session_state.text_tokens_pairs = text_tokens
                                st.session_state.slice_idx_pairs = slice_idx
                        
                        # Display predictions if they exist in session state
                        if st.session_state.predictions_pairs is not None:
                            predictions = st.session_state.predictions_pairs
                            image_tensor = st.session_state.image_tensor_pairs
                            image_npy = st.session_state.image_npy_pairs
                            text_tokens = st.session_state.text_tokens_pairs
                            slice_idx = st.session_state.slice_idx_pairs
                            
                            # Display results
                            st.subheader("🎯 Predictions")
                            
                            cols = st.columns(3)
                            with cols[0]:
                                st.metric("Size Category", 
                                        predictions['size_cat'],
                                        f"{predictions['size_cat_prob']:.1%}")
                                st.metric("Enhancement", 
                                        predictions['enhancement'],
                                        f"{predictions['enhancement_prob']:.1%}")
                            
                            with cols[1]:
                                st.metric("Edema Severity", 
                                        predictions['edema_cat'],
                                        f"{predictions['edema_cat_prob']:.1%}")
                                st.metric("Location", 
                                        predictions['location'],
                                        f"{predictions['location_prob']:.1%}")
                            
                            with cols[2]:
                                st.metric("Laterality", 
                                        predictions['laterality'],
                                        f"{predictions['laterality_prob']:.1%}")
                                st.metric("Shape", 
                                        predictions['shape'],
                                        f"{predictions['shape_prob']:.1%}")
                            
                            st.metric("Mass Effect", 
                                    predictions['mass_effect'],
                                    f"{predictions['mass_effect_prob']:.1%}")
                                
                            # Explainability section
                            with st.expander("🔍 View Explainability (Grad-CAM)", expanded=True):
                                st.subheader("Grad-CAM Visualizations")
                                st.info("Grad-CAM shows which regions of the MRI the model focuses on for each prediction.")
                                
                                selected_task = st.selectbox(
                                    "Select task to visualize",
                                    ['size_cat', 'enhancement', 'edema_cat'],
                                    key="gradcam_task_pairs"
                                )
                                
                                if st.button("Generate Grad-CAM", key="gradcam_btn_pairs"):
                                    with st.spinner("Generating Grad-CAM visualization..."):
                                        try:
                                            # Get target layer from image encoder
                                            # For 2D encoder, we want the last conv layer before pooling
                                            if isinstance(model.image_encoder, ImageEncoder2D):
                                                # encoder[-3] is the last Conv2d before AdaptiveAvgPool2d
                                                # encoder structure: Conv2d -> BN -> ReLU -> MaxPool -> Conv2d -> BN -> ReLU -> MaxPool -> Conv2d -> BN -> ReLU -> AdaptiveAvgPool2d
                                                # We want the Conv2d at index -3 (before the last ReLU and pooling)
                                                encoder_modules = list(model.image_encoder.encoder.children())
                                                # Find the last Conv2d layer
                                                target_layer = None
                                                for module in reversed(encoder_modules):
                                                    if isinstance(module, torch.nn.Conv2d):
                                                        target_layer = module
                                                        break
                                                if target_layer is None:
                                                    raise ValueError("Could not find Conv2d layer in encoder")
                                            elif isinstance(model.image_encoder, ImageEncoder3D):
                                                # Similar for 3D
                                                encoder_modules = list(model.image_encoder.encoder.children())
                                                target_layer = None
                                                for module in reversed(encoder_modules):
                                                    if isinstance(module, torch.nn.Conv3d):
                                                        target_layer = module
                                                        break
                                                if target_layer is None:
                                                    raise ValueError("Could not find Conv3d layer in encoder")
                                            else:
                                                raise ValueError(f"Unknown encoder type: {type(model.image_encoder)}")
                                            
                                            # Create GradCAM
                                            gradcam = GradCAM(model, target_layer)
                                            
                                            # Generate CAM (no need to pass text inputs - uses dummy internally)
                                            cam = gradcam.generate_cam(image_tensor, task_name=selected_task)
                                            
                                            # Resize CAM to match image slice dimensions if needed
                                            if cam.shape != (image_npy.shape[2], image_npy.shape[3]):
                                                import torch.nn.functional as F
                                                cam_tensor = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)
                                                cam_tensor = F.interpolate(
                                                    cam_tensor,
                                                    size=(image_npy.shape[2], image_npy.shape[3]),
                                                    mode='bilinear',
                                                    align_corners=False
                                                )
                                                cam = cam_tensor.squeeze().numpy()
                                            
                                            # Visualize
                                            fig = visualize_gradcam_overlay(
                                                image_npy,
                                                cam,
                                                slice_idx,
                                                selected_task
                                            )
                                            st.pyplot(fig)
                                            
                                        except Exception as e:
                                            import traceback
                                            st.error(f"Error generating Grad-CAM: {str(e)}")
                                            error_details = traceback.format_exc()
                                            if st.checkbox("Show full error details", key="show_error_pairs"):
                                                st.code(error_details)
                                            st.info("💡 Tip: Make sure the model is loaded correctly and supports gradient computation.")
                    else:
                        st.error(f"Image file not found: {image_path}")
    
    with tab2:
        st.header("Upload Files Manually")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📁 Upload Image (.npy)")
            uploaded_file = st.file_uploader(
                "Choose a .npy file",
                type=['npy'],
                help="Upload a preprocessed image file with shape (4, D, H, W)"
            )
        
        with col2:
            st.subheader("📝 Enter Radiology Report")
            text_input = st.text_area(
                "Radiology Report",
                height=200,
                placeholder="Enter the radiology report text here..."
            )
        
        if uploaded_file is not None and text_input:
            try:
                # Load image
                image_npy = np.load(uploaded_file, allow_pickle=False)
                
                if len(image_npy.shape) != 4 or image_npy.shape[0] != 4:
                    st.error("Image must have shape (4, D, H, W) - 4 modalities × depth × height × width")
                else:
                    st.success(f"✅ Image loaded: {image_npy.shape}")
                    
                    # Visualize
                    st.subheader("🖼️ MRI Slice Visualization")
                    slice_idx = st.slider("Slice Index", 0, image_npy.shape[1] - 1, 
                                         image_npy.shape[1] // 2, key="upload_slice")
                    fig = visualize_image_slice(image_npy, slice_idx)
                    st.pyplot(fig)
                    
                    # Make prediction
                    if st.button("🔮 Predict", type="primary", key="predict_upload"):
                        with st.spinner("Making predictions..."):
                            # Preprocess
                            image_tensor = preprocess_image(image_npy, 
                                                           MODEL_CONFIG['use_2d_slices'],
                                                           device=device)
                            text_tokens = tokenize_text(text_input, tokenizer)
                            
                            # Predict
                            outputs = predict(model, image_tensor, 
                                            text_tokens['input_ids'],
                                            text_tokens['attention_mask'],
                                            device)
                            
                            # Get predictions
                            predictions = get_prediction_labels(outputs, [], location_to_idx)
                            
                            # Store in session state
                            st.session_state.predictions_upload = predictions
                            st.session_state.image_tensor_upload = image_tensor
                            st.session_state.image_npy_upload = image_npy
                            st.session_state.text_tokens_upload = text_tokens
                            st.session_state.slice_idx_upload = slice_idx
                    
                    # Display predictions if they exist in session state
                    if st.session_state.predictions_upload is not None:
                        predictions = st.session_state.predictions_upload
                        image_tensor = st.session_state.image_tensor_upload
                        image_npy = st.session_state.image_npy_upload
                        text_tokens = st.session_state.text_tokens_upload
                        slice_idx = st.session_state.slice_idx_upload
                        
                        # Display results
                        st.subheader("🎯 Predictions")
                        
                        cols = st.columns(3)
                        with cols[0]:
                            st.metric("Size Category", 
                                    predictions['size_cat'],
                                    f"{predictions['size_cat_prob']:.1%}")
                            st.metric("Enhancement", 
                                    predictions['enhancement'],
                                    f"{predictions['enhancement_prob']:.1%}")
                        
                        with cols[1]:
                            st.metric("Edema Severity", 
                                    predictions['edema_cat'],
                                    f"{predictions['edema_cat_prob']:.1%}")
                            st.metric("Location", 
                                    predictions['location'],
                                    f"{predictions['location_prob']:.1%}")
                        
                        with cols[2]:
                            st.metric("Laterality", 
                                    predictions['laterality'],
                                    f"{predictions['laterality_prob']:.1%}")
                            st.metric("Shape", 
                                    predictions['shape'],
                                    f"{predictions['shape_prob']:.1%}")
                        
                        st.metric("Mass Effect", 
                                predictions['mass_effect'],
                                f"{predictions['mass_effect_prob']:.1%}")
                            
                        # Explainability section
                        with st.expander("🔍 View Explainability (Grad-CAM)", expanded=True):
                            st.subheader("Grad-CAM Visualizations")
                            st.info("Grad-CAM shows which regions of the MRI the model focuses on for each prediction.")
                            
                            selected_task = st.selectbox(
                                "Select task to visualize",
                                ['size_cat', 'enhancement', 'edema_cat'],
                                key="gradcam_task_upload"
                            )
                            
                            if st.button("Generate Grad-CAM", key="gradcam_btn_upload"):
                                    with st.spinner("Generating Grad-CAM visualization..."):
                                        try:
                                            # Get target layer from image encoder (matching explain_v2.py)
                                            if isinstance(model.image_encoder, ImageEncoder2D):
                                                # Use encoder[-3] which is the last conv layer before pooling
                                                # encoder structure: Conv2d -> BN -> ReLU -> MaxPool -> Conv2d -> BN -> ReLU -> MaxPool -> Conv2d -> BN -> ReLU -> AdaptiveAvgPool2d
                                                # encoder[-3] should be the last Conv2d (index -3 from the end)
                                                encoder_modules = list(model.image_encoder.encoder.children())
                                                # Find the last Conv2d layer
                                                target_layer = None
                                                for module in reversed(encoder_modules):
                                                    if isinstance(module, torch.nn.Conv2d):
                                                        target_layer = module
                                                        break
                                                if target_layer is None:
                                                    # Fallback: try encoder[-3] directly
                                                    if len(encoder_modules) >= 3:
                                                        target_layer = encoder_modules[-3]
                                                    else:
                                                        raise ValueError("Could not find suitable Conv2d layer in encoder")
                                            elif isinstance(model.image_encoder, ImageEncoder3D):
                                                encoder_modules = list(model.image_encoder.encoder.children())
                                                target_layer = None
                                                for module in reversed(encoder_modules):
                                                    if isinstance(module, torch.nn.Conv3d):
                                                        target_layer = module
                                                        break
                                                if target_layer is None:
                                                    if len(encoder_modules) >= 3:
                                                        target_layer = encoder_modules[-3]
                                                    else:
                                                        raise ValueError("Could not find suitable Conv3d layer in encoder")
                                            else:
                                                raise ValueError(f"Unknown encoder type: {type(model.image_encoder)}")
                                            
                                            # Create GradCAM
                                            gradcam = GradCAM(model, target_layer)
                                            
                                            # Generate CAM (no need to pass text inputs - uses dummy internally)
                                            cam = gradcam.generate_cam(image_tensor, task_name=selected_task)
                                            
                                            # Resize CAM to match image slice dimensions if needed
                                            if cam.shape != (image_npy.shape[2], image_npy.shape[3]):
                                                import torch.nn.functional as F
                                                cam_tensor = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)
                                                cam_tensor = F.interpolate(
                                                    cam_tensor,
                                                    size=(image_npy.shape[2], image_npy.shape[3]),
                                                    mode='bilinear',
                                                    align_corners=False
                                                )
                                                cam = cam_tensor.squeeze().numpy()
                                            
                                            # Visualize
                                            fig = visualize_gradcam_overlay(
                                                image_npy,
                                                cam,
                                                slice_idx,
                                                selected_task
                                            )
                                            st.pyplot(fig)
                                            
                                        except Exception as e:
                                            import traceback
                                            st.error(f"Error generating Grad-CAM: {str(e)}")
                                            error_details = traceback.format_exc()
                                            if st.checkbox("Show full error details", key="show_error_pairs"):
                                                st.code(error_details)
                                            st.info("💡 Tip: Make sure the model is loaded correctly and supports gradient computation.")
            except Exception as e:
                st.error(f"Error processing image: {str(e)}")
        elif uploaded_file is None:
            st.info("👆 Please upload a .npy image file")
        elif not text_input:
            st.info("👆 Please enter a radiology report")

if __name__ == "__main__":
    main()

