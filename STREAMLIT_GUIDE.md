# Streamlit App Guide

## 🚀 Quick Start

### 1. Install Streamlit (if not already installed)
```bash
pip install streamlit
```

Or install all requirements:
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit App
```bash
streamlit run streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`

## 📋 Features

### Tab 1: Load from pairs.jsonl
- **Select Subject**: Choose from a dropdown of all subjects in `pairs.jsonl`
- **View Ground Truth**: See the actual labels for the selected subject
- **View Report**: Display the radiology report
- **Visualize MRI**: View all 4 modalities (T1w, T1CE, T2w, FLAIR) with adjustable slice
- **Make Predictions**: Click "Predict" to get model predictions for all 7 tumor attributes

### Tab 2: Upload Files
- **Upload .npy File**: Upload a preprocessed image file (shape: 4, D, H, W)
- **Enter Report**: Type or paste a radiology report
- **Visualize**: View the MRI slice
- **Make Predictions**: Get model predictions

## ⚙️ Configuration

In the sidebar, you can configure:
- **Model Path**: Path to `best_model.pth` (default: `outputs_debug/best_model.pth`)
- **Pairs JSONL File**: Path to `pairs.jsonl` (default: `pairs.jsonl`)
- **Processed Data Directory**: Directory with `.npy` files (default: `data/processed`)

## 📊 Prediction Output

The app displays predictions for all 7 tumor characterization attributes:

1. **Size Category**: Small, Medium, or Large (with confidence %)
2. **Enhancement**: Yes or No (with confidence %)
3. **Edema Severity**: Mild, Moderate, or Severe (with confidence %)
4. **Location**: Brain lobe location (with confidence %)
5. **Laterality**: Left, Right, or Bilateral (with confidence %)
6. **Shape**: Regular or Irregular (with confidence %)
7. **Mass Effect**: Present or Absent (with confidence %)

## 🔧 Troubleshooting

### Model not loading?
- Check that `outputs_debug/best_model.pth` exists
- Verify the model path in the sidebar

### No subjects in dropdown?
- Check that `pairs.jsonl` exists and is readable
- Verify the pairs file path in the sidebar

### Image not found?
- Ensure `.npy` files are in `data/processed/`
- Check that the subject ID matches the filename pattern

### Predictions look wrong?
- Make sure the model was trained with the same configuration
- Check that `pairs.jsonl` matches your training data

## 💡 Tips

- Use the slice slider to view different brain slices
- Compare predictions with ground truth labels (in Tab 1)
- Upload your own `.npy` files to test on new data
- The app caches the model and tokenizer for faster reloads

