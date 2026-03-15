# Quick Start Guide

## Step-by-Step Workflow

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Organize Your Data
Ensure your BraTS dataset follows this structure. The code supports multiple naming conventions:

**Option 1: Standard naming:**
```
data/brats/
  sub-00001/
    sub-00001_T1w.nii.gz
    sub-00001_T1gd.nii.gz
    sub-00001_T2w.nii.gz
    sub-00001_FLAIR.nii.gz
    sub-00001_seg.nii.gz
```

**Option 2: BraTS naming convention (e.g., BraTS-GLI-00000-000):**
```
data/brats/
  BraTS-GLI-00000-000/
    BraTS-GLI-00000-000-t1n.nii.gz    # T1w
    BraTS-GLI-00000-000-t1c.nii.gz    # T1gd/T1ce
    BraTS-GLI-00000-000-t2w.nii.gz    # T2w
    BraTS-GLI-00000-000-t2f.nii.gz    # FLAIR
    BraTS-GLI-00000-000-seg.nii.gz    # Segmentation
```

The code automatically detects both naming conventions!

### 3. Preprocess Dataset
```bash
python preprocess.py \
    --data_dir data/brats \
    --output_dir data/processed \
    --target_shape 128 128 128 \
    --normalize_method zscore
```

This will:
- Load all NIfTI files
- Normalize volumes (z-score)
- Resample to 128×128×128
- Save as compressed .npy files (C×D×H×W format)

### 4. Generate Synthetic Reports
```bash
python synth_text.py \
    --data_dir data/brats \
    --output_file pairs.jsonl \
    --processed_dir data/processed
```

This creates `pairs.jsonl` with:
- Tumor metrics (volume, diameter, location)
- Synthetic radiology reports (Findings + Impression)

### 5. Train Model
```bash
python train.py \
    --pairs_file pairs.jsonl \
    --processed_dir data/processed \
    --output_dir outputs \
    --image_encoder_type 2d \
    --batch_size 8 \
    --num_epochs 50 \
    --use_2d_slices
```

**Key Arguments:**
- `--use_2d_slices`: Use 2D slices (recommended for memory efficiency)
- `--image_encoder_type 3d`: Use full 3D volumes (requires more GPU memory)
- `--batch_size`: Adjust based on GPU memory

### 6. Generate Explanations
```bash
python explain.py \
    --model_path outputs/best_model.pth \
    --pairs_file pairs.jsonl \
    --processed_dir data/processed \
    --output_dir explanations \
    --num_samples 5
```

## Expected Outputs

### Preprocessing
- `data/processed/{subject_id}_image.npy`: 4-channel image stack (4, 128, 128, 128)
- `data/processed/{subject_id}_seg.npy`: Segmentation mask (128, 128, 128)

### Training
- `outputs/best_model.pth`: Best model checkpoint
- `outputs/checkpoint.pth`: Latest checkpoint
- `outputs/loss_curves.png`: Loss visualization
- `outputs/metrics_curves.png`: Metrics visualization
- `outputs/training_history.json`: Full training history
- `outputs/tensorboard/`: TensorBoard logs

### Explainability
- `explanations/{subject_id}_gradcam.png`: Grad-CAM heatmaps
- `explanations/{subject_id}_bert_importance.png`: Token importance

## Model Architecture Summary

```
Input: 
  - Image: (B, 4, H, W) or (B, 4, D, H, W)
  - Text: Tokenized radiology report

Image Encoder (2D/3D ResNet):
  → Image Embedding (B, 512)

Text Encoder (BERT):
  → Text Embedding (B, 512)

Fusion:
  → Concatenate/Add → (B, 1024) or (B, 512)

Classifier (MLP):
  → Logits (B, 2)

Output:
  - Class 0: No Tumor
  - Class 1: Tumor Present
```

## Tips

1. **Memory Management**: Use `--use_2d_slices` for 2D training (less memory)
2. **Normalization**: Z-score normalization works well for medical imaging
3. **Text Model**: Bio_ClinicalBERT is pre-trained on clinical text
4. **Batch Size**: Start with 8, reduce if OOM errors occur
5. **Learning Rate**: Default 1e-4 works well, adjust if needed

## Troubleshooting

**Out of Memory (OOM)**
- Reduce batch size
- Use `--use_2d_slices`
- Use smaller embedding_dim (256 instead of 512)

**Slow Training**
- Use GPU (CUDA)
- Reduce num_workers in DataLoader
- Use smaller model (embedding_dim=256)

**Poor Performance**
- Check data quality
- Increase training epochs
- Try different normalization methods
- Adjust learning rate

## Next Steps

1. Experiment with different fusion methods (concat vs add)
2. Try 3D models for full spatial information
3. Fine-tune BERT on radiology reports
4. Add data augmentation
5. Implement cross-validation

