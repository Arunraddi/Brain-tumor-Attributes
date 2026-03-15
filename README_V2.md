# Multimodal Multi-Label Brain Tumor Characterization System

A complete multimodal deep learning system for **clinically relevant tumor attribute prediction** using BraTS 2023 dataset. This system predicts 7 clinically meaningful tumor characteristics by combining MRI imaging (T1w, T1gd, T2w, FLAIR) with synthetic radiology reports.

## 🎯 Key Features

- **Multi-Label Prediction**: Predicts 7 clinically relevant tumor attributes (not just binary classification)
- **Multi-Task Learning**: Separate output heads for each attribute with optimized losses
- **Preprocessing**: NIfTI loading, normalization, resampling, metadata extraction
- **Automatic Label Generation**: Computes all attributes from segmentation masks
- **Synthetic Report Generation**: Realistic radiology reports with 6+ template variants
- **Multimodal Fusion**: CNN/3D CNN for images + BERT for text
- **Comprehensive Evaluation**: Per-task metrics, confusion matrices, ablation studies
- **Explainability**: Grad-CAM for MRI visualization and BERT token importance

## 📊 The 7 Tumor Attributes

1. **Size Category**: Small (<20 cc), Medium (20-60 cc), Large (>60 cc)
2. **Enhancement Presence**: Yes/No (contrast enhancement detection)
3. **Edema Severity**: Mild, Moderate, Severe
4. **Tumor Location**: Lobe-level (frontal, temporal, parietal, occipital, etc.)
5. **Laterality**: Left, Right, Bilateral
6. **Tumor Shape**: Regular, Irregular
7. **Mass Effect**: Present/Absent (midline shift)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Preprocess Dataset

```bash
python preprocess.py \
    --data_dir data/brats/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData \
    --output_dir data/processed \
    --target_shape 128 128 128 \
    --normalize_method zscore
```

This creates:
- `{subject_id}_image.npy`: 4-channel image stack (4, 128, 128, 128)
- `{subject_id}_seg.npy`: Segmentation mask (128, 128, 128)
- `{subject_id}_meta.json`: Metadata (affine, voxel spacing, etc.)

### 3. Generate Labels

```bash
python label_gen.py \
    --processed_dir data/processed \
    --output_file labels.jsonl
```

This computes all 7 attributes from segmentation masks and saves to `labels.jsonl`.

### 4. Generate Synthetic Reports

```bash
python synth_text_v2.py \
    --labels_file labels.jsonl \
    --output_file pairs.jsonl
```

This adds synthetic radiology reports to the labels file.

### 5. Train Model

```bash
python train_v2.py \
    --pairs_file pairs.jsonl \
    --processed_dir data/processed \
    --output_dir outputs \
    --image_encoder_type 2d \
    --batch_size 8 \
    --num_epochs 50 \
    --learning_rate 1e-4 \
    --use_2d_slices
```

**Key Arguments:**
- `--use_2d_slices`: Use 2D slices (recommended for memory efficiency)
- `--image_encoder_type 3d`: Use full 3D volumes (requires more GPU memory)
- `--batch_size`: Adjust based on GPU memory

### 6. Evaluate Model

```bash
python eval_v2.py \
    --model_path outputs/best_model.pth \
    --pairs_file pairs.jsonl \
    --processed_dir data/processed \
    --output_dir evaluation \
    --run_ablation
```

The `--run_ablation` flag runs image-only and text-only baselines for comparison.

## 📁 File Structure

```
.
├── preprocess.py          # Preprocessing (updated with metadata)
├── label_gen.py           # Label generation from masks
├── synth_text_v2.py      # Synthetic report generation
├── dataset_v2.py         # Multi-label dataset
├── model_v2.py            # Multi-task model with 7 heads
├── train_v2.py            # Multi-label training
├── eval_v2.py             # Comprehensive evaluation
├── requirements.txt       # Dependencies
└── README_V2.md           # This file
```

## 🏗️ Model Architecture

```
Input:
  - Image: (B, 4, D, H, W) or (B, 4, H, W) for 2D
  - Text: Tokenized report (B, L)

Image Encoder (2D/3D ResNet):
  → Image Embedding (B, 512)

Text Encoder (BERT):
  → Text Embedding (B, 512)

Fusion:
  → Concatenate/Add → (B, 1024) or (B, 512)
  → Shared MLP → (B, 256)

Multi-Task Heads:
  → Head 1: Size Category (3 classes)
  → Head 2: Enhancement (2 classes)
  → Head 3: Edema Category (3 classes)
  → Head 4: Location (N classes)
  → Head 5: Laterality (3 classes)
  → Head 6: Shape (2 classes)
  → Head 7: Mass Effect (2 classes)
```

## 📈 Evaluation Metrics

For each task:
- **Accuracy**: Classification accuracy
- **F1 Score**: F1 score (macro for multi-class, binary for binary tasks)
- **Confusion Matrix**: Per-task confusion matrices

Overall:
- **Macro F1**: Average F1 across all tasks
- **Ablation Results**: Fusion vs Image-only vs Text-only

## 🔬 Label Generation Details

All labels are automatically computed from segmentation masks:

- **Size**: Volume in cc from whole tumor mask
- **Enhancement**: T1ce/T1w intensity ratio within mask
- **Edema**: Volume of label 2 (edema) in BraTS segmentation
- **Location**: Centroid mapping to brain lobes
- **Laterality**: X-coordinate relative to midline
- **Shape**: Irregularity metric (perimeter² / area)
- **Mass Effect**: Midline shift detection

Thresholds are configurable in `label_gen.py`.

## 📝 Synthetic Report Generation

Reports use 6+ template variants with phrase variations:
- Size descriptions: "small", "moderately sized", "large"
- Enhancement: "heterogeneous enhancement", "minimal enhancement"
- Edema: "mild surrounding edema", "extensive peritumoral edema"
- Shape: "irregular margins", "well-defined borders"
- Mass effect: Various clinical descriptions

## 🎓 Why This Approach is Superior

✅ **Clinically Relevant**: Predicts attributes doctors actually use  
✅ **Multi-Task Learning**: Shared representations improve all tasks  
✅ **Multimodal Fusion**: Image + text provides complementary information  
✅ **Research-Grade**: Suitable for academic publications  
✅ **Unique**: Most projects do binary classification; this does fine-grained characterization  

## 📊 Expected Outputs

### Training
- `best_model.pth`: Best model checkpoint
- `checkpoint.pth`: Latest checkpoint
- `training_history.json`: Full training history
- `tensorboard/`: TensorBoard logs

### Evaluation
- `fusion_results.json`: Per-task metrics
- `ablation_results.json`: Ablation study results
- `cm_*.png`: Confusion matrices for each task
- `ablation_comparison.png`: Visual comparison

## ⚙️ Configuration

### Label Thresholds (in `label_gen.py`)
```python
SIZE_THRESHOLDS = {'small': 20.0, 'medium': 60.0}  # cc
EDEMA_THRESHOLDS = {'mild': 10.0, 'moderate': 40.0}  # cc
ENHANCEMENT_RATIO_THRESHOLD = 1.15
IRREGULARITY_THRESHOLD = 1.5
MASS_EFFECT_SHIFT_THRESHOLD_MM = 2.0
```

### Task Weights (in `train_v2.py`)
Adjust `task_weights` dictionary to balance importance of different tasks.

## 🐛 Troubleshooting

**Out of Memory**
- Use `--use_2d_slices`
- Reduce `--batch_size`
- Use smaller `--embedding_dim` (256 instead of 512)

**Poor Performance**
- Check label distribution (may need class weights)
- Adjust learning rates for image vs text encoders
- Try different fusion methods (concat vs add)

**Missing Labels**
- Ensure segmentation masks are properly loaded
- Check metadata files contain affine information
- Verify label generation completed successfully

## 📚 Citation

If you use this code, please cite:
- BraTS 2023 Challenge
- Bio_ClinicalBERT (Alsentzer et al., 2019)

## 📄 License

[Specify your license here]

