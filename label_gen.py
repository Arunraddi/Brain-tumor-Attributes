"""
Label generation module for tumor characterization.
Computes all 7 clinically relevant tumor attributes from segmentation masks.
"""

import os
import json
import numpy as np
from scipy import ndimage
from typing import Dict, Tuple, Optional
import argparse
from tqdm import tqdm


# Configuration thresholds (can be tuned)
SIZE_THRESHOLDS = {
    'small': 20.0,   # cc
    'medium': 60.0   # cc
}

EDEMA_THRESHOLDS = {
    'mild': 10.0,    # cc
    'moderate': 40.0 # cc
}

ENHANCEMENT_RATIO_THRESHOLD = 1.15  # T1ce/T1w ratio

IRREGULARITY_THRESHOLD = 1.5  # perimeter^2 / (4*pi*area)

MASS_EFFECT_SHIFT_THRESHOLD_MM = 2.0  # mm


def compute_voxel_volume_mm3(affine: np.ndarray) -> float:
    """Compute voxel volume in mm^3 from affine matrix."""
    voxel_dims = np.linalg.norm(affine[:3, :3], axis=0)
    return np.prod(voxel_dims)


def compute_volume_cc(mask: np.ndarray, voxel_mm3: float) -> float:
    """Compute volume in cc from binary mask."""
    voxel_count = np.sum(mask > 0)
    volume_mm3 = voxel_count * voxel_mm3
    volume_cc = volume_mm3 / 1000.0
    return volume_cc


def compute_size_category(volume_cc: float) -> str:
    """Categorize tumor size."""
    if volume_cc < SIZE_THRESHOLDS['small']:
        return 'Small'
    elif volume_cc < SIZE_THRESHOLDS['medium']:
        return 'Medium'
    else:
        return 'Large'


def compute_enhancement_presence(t1w: np.ndarray, t1ce: np.ndarray, 
                                 mask: np.ndarray) -> bool:
    """
    Detect enhancement by comparing T1w and T1ce intensities within mask.
    
    Args:
        t1w: T1-weighted volume
        t1ce: T1-weighted with contrast volume
        mask: Tumor mask
        
    Returns:
        True if enhancement is present
    """
    mask_binary = mask > 0
    if np.sum(mask_binary) == 0:
        return False
    
    # Compute mean intensities within mask
    mean_t1w = np.mean(t1w[mask_binary])
    mean_t1ce = np.mean(t1ce[mask_binary])
    
    # Enhancement ratio
    enh_ratio = mean_t1ce / (mean_t1w + 1e-8)
    
    return enh_ratio > ENHANCEMENT_RATIO_THRESHOLD


def compute_edema_severity(seg_mask: np.ndarray, voxel_mm3: float) -> Tuple[float, str]:
    """
    Compute edema volume and severity category.
    
    BraTS segmentation labels:
    0: Background
    1: Necrotic core (NCR)
    2: Peritumoral edematous/invaded tissue (ED)
    3: Enhancing tumor (ET)
    
    Args:
        seg_mask: Segmentation mask
        voxel_mm3: Voxel volume in mm^3
        
    Returns:
        (edema_cc, edema_category)
    """
    # Edema is label 2 in BraTS
    edema_mask = (seg_mask == 2)
    edema_cc = compute_volume_cc(edema_mask, voxel_mm3)
    
    # Categorize
    if edema_cc < EDEMA_THRESHOLDS['mild']:
        category = 'Mild'
    elif edema_cc < EDEMA_THRESHOLDS['moderate']:
        category = 'Moderate'
    else:
        category = 'Severe'
    
    return edema_cc, category


def compute_location(seg_mask: np.ndarray, affine: np.ndarray) -> str:
    """
    Determine tumor location (lobe) based on centroid.
    Uses voxel coordinates returned by np.where: (z, y, x).
    Returns e.g. "right frontal".
    
    Args:
        seg_mask: Segmentation mask
        affine: Affine transformation matrix (not used but kept for compatibility)
        
    Returns:
        Location string (e.g., "right frontal")
    """
    mask_binary = (seg_mask > 0) & (seg_mask <= 3)  # Whole tumor
    if np.sum(mask_binary) == 0:
        return "unknown"
    
    coords = np.where(mask_binary)
    # np.where returns (z, y, x) for 3D arrays
    centroid_voxel = np.array([np.mean(coords[0]), np.mean(coords[1]), np.mean(coords[2])])  # z, y, x
    shape = seg_mask.shape
    
    # Hemisphere: use x coordinate (last axis, index 2)
    hemi = "left" if centroid_voxel[2] < (shape[2] / 2) else "right"
    
    # frac along anterior-posterior (use y axis as proxy) or axial (z)
    z_frac = centroid_voxel[0] / shape[0]  # depth
    y_frac = centroid_voxel[1] / shape[1]  # anterior-posterior
    
    # Simplified lobe mapping using axial position (z_frac) — keep as heuristic
    if z_frac < 0.35:
        lobe = "frontal"
    elif z_frac < 0.6:
        lobe = "parietal"
    elif z_frac < 0.8:
        lobe = "temporal"
    else:
        lobe = "occipital"
    
    return f"{hemi} {lobe}"


def compute_laterality(seg_mask: np.ndarray) -> str:
    """
    Determine laterality: left, right, or bilateral.
    Uses x-axis (last axis) as left/right.
    
    Args:
        seg_mask: Segmentation mask
        
    Returns:
        "left", "right", or "bilateral"
    """
    mask_binary = (seg_mask > 0) & (seg_mask <= 3)
    if np.sum(mask_binary) == 0:
        return "unknown"
    
    coords = np.where(mask_binary)
    x_coords = coords[2]  # x is last axis (index 2)
    
    shape = seg_mask.shape
    midline = shape[2] / 2
    
    left_voxels = np.sum(x_coords < midline)
    right_voxels = np.sum(x_coords >= midline)
    total = left_voxels + right_voxels
    if total == 0:
        return "unknown"
    
    if left_voxels > 0.1 * total and right_voxels > 0.1 * total:
        return "bilateral"
    elif left_voxels > right_voxels:
        return "left"
    else:
        return "right"


def compute_shape_irregularity(seg_mask: np.ndarray) -> str:
    """
    Compute tumor shape irregularity.
    
    Args:
        seg_mask: Segmentation mask
        
    Returns:
        "regular" or "irregular"
    """
    mask_binary = (seg_mask > 0) & (seg_mask <= 3)
    if np.sum(mask_binary) == 0:
        return "unknown"
    
    # Compute area (volume in 3D)
    area = np.sum(mask_binary)
    
    # Estimate surface area (perimeter in 3D)
    # Use binary erosion to find boundary
    eroded = ndimage.binary_erosion(mask_binary)
    boundary = mask_binary & (~eroded)
    perimeter_estimate = np.sum(boundary)
    
    # Compactness measure: irregularity = perimeter^2 / (4*pi*area)
    # For sphere: irregularity ≈ 1, higher = more irregular
    if area > 0:
        irregularity = (perimeter_estimate ** 2) / (4 * np.pi * area)
    else:
        irregularity = 0
    
    if irregularity > IRREGULARITY_THRESHOLD:
        return "irregular"
    else:
        return "regular"


def compute_mass_effect(seg_mask: np.ndarray, voxel_dims_mm: np.ndarray) -> bool:
    """
    Detect mass effect (midline shift).
    
    Simplified: Check if tumor significantly crosses midline or causes shift.
    Uses x-axis (last axis) for left/right determination.
    
    Args:
        seg_mask: Segmentation mask
        voxel_dims_mm: Voxel dimensions in mm
        
    Returns:
        True if mass effect is present
    """
    mask_binary = (seg_mask > 0) & (seg_mask <= 3)
    if np.sum(mask_binary) == 0:
        return False
    
    coords = np.where(mask_binary)
    x_coords = coords[2]  # x is last axis (index 2)
    
    shape = seg_mask.shape
    midline = shape[2] / 2  # Use x-axis (last dimension)
    
    # Compute tumor extent
    min_x = np.min(x_coords)
    max_x = np.max(x_coords)
    
    # Check if tumor crosses midline significantly
    crosses_midline = (min_x < midline) and (max_x > midline)
    
    if not crosses_midline:
        # Check distance from midline
        centroid_x = np.mean(x_coords)
        distance_from_midline = abs(centroid_x - midline) * voxel_dims_mm[2]  # Use x-axis dimension
        
        # Large tumors far from midline can still cause mass effect
        tumor_size_mm = (max_x - min_x) * voxel_dims_mm[2]  # Use x-axis dimension
        if tumor_size_mm > 30:  # Large tumor threshold
            return True
    
    # If crosses midline, check shift magnitude
    if crosses_midline:
        # Simplified: if tumor is large and crosses midline, likely mass effect
        tumor_size_mm = (max_x - min_x) * voxel_dims_mm[2]  # Use x-axis dimension
        if tumor_size_mm > 20:  # Threshold for significant mass
            return True
    
    return False


def generate_labels(seg_path: str, meta_path: str, 
                   image_path: str) -> Dict:
    """
    Generate all labels for a subject.
    
    Args:
        seg_path: Path to segmentation .npy file
        meta_path: Path to metadata .json file
        image_path: Path to image stack .npy file (contains all 4 modalities: T1w, T1gd, T2w, FLAIR)
        
    Returns:
        Dictionary with all labels
    """
    # Load segmentation
    seg_mask = np.load(seg_path, allow_pickle=False)
    
    # Load metadata
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    
    affine = np.array(meta['affine'])
    voxel_dims_mm = np.array(meta['voxel_dims_mm'])
    voxel_mm3 = meta['voxel_mm3']
    
    # Load images for enhancement detection
    # The image stack contains all 4 modalities: [T1w, T1gd, T2w, FLAIR]
    image_stack = np.load(image_path, allow_pickle=False)
    # Image stack is (4, D, H, W): [T1w, T1gd, T2w, FLAIR]
    t1w = image_stack[0]
    t1ce = image_stack[1]
    
    # Compute all attributes
    whole_tumor_mask = (seg_mask > 0) & (seg_mask <= 3)
    volume_cc = compute_volume_cc(whole_tumor_mask, voxel_mm3)
    size_cat = compute_size_category(volume_cc)
    
    enhancement = compute_enhancement_presence(t1w, t1ce, whole_tumor_mask)
    
    edema_cc, edema_cat = compute_edema_severity(seg_mask, voxel_mm3)
    
    location = compute_location(seg_mask, affine)
    
    laterality = compute_laterality(seg_mask)
    
    shape = compute_shape_irregularity(seg_mask)
    
    mass_effect = compute_mass_effect(seg_mask, voxel_dims_mm)
    
    labels = {
        "size_cc": float(volume_cc),
        "size_cat": size_cat,
        "enhancement": bool(enhancement),
        "edema_cc": float(edema_cc),
        "edema_cat": edema_cat,
        "location": location,
        "laterality": laterality,
        "shape": shape,
        "mass_effect": bool(mass_effect)
    }
    
    return labels


def process_all_subjects(processed_dir: str, output_file: str):
    """
    Process all subjects and generate labels for all.
    
    Args:
        processed_dir: Directory with processed .npy files
        output_file: Output JSONL file path
    """
    # Find all subject IDs
    subject_ids = set()
    for file in os.listdir(processed_dir):
        if file.endswith('_image.npy'):
            subject_id = file.replace('_image.npy', '')
            subject_ids.add(subject_id)
    
    subject_ids = sorted(list(subject_ids))
    
    print(f"Processing {len(subject_ids)} subjects...")
    
    all_data = []
    successful = 0
    failed = 0
    
    for subject_id in tqdm(subject_ids):
        seg_path = os.path.join(processed_dir, f"{subject_id}_seg.npy")
        meta_path = os.path.join(processed_dir, f"{subject_id}_meta.json")
        image_path = os.path.join(processed_dir, f"{subject_id}_image.npy")
        
        if not all(os.path.exists(p) for p in [seg_path, meta_path, image_path]):
            print(f"Missing files for {subject_id}")
            failed += 1
            continue
        
        try:
            labels = generate_labels(seg_path, meta_path, image_path)
            
            entry = {
                "id": subject_id,
                "image_npy": image_path,
                "seg_npy": seg_path,
                "meta": meta_path,
                "labels": labels
            }
            
            all_data.append(entry)
            successful += 1
        except Exception as e:
            print(f"Error processing {subject_id}: {e}")
            failed += 1
    
    # Save to JSONL
    with open(output_file, 'w') as f:
        for entry in all_data:
            f.write(json.dumps(entry) + '\n')
    
    print(f"\nLabel generation complete!")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output saved to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate tumor characterization labels")
    parser.add_argument("--processed_dir", type=str, required=True,
                       help="Directory with processed .npy files")
    parser.add_argument("--output_file", type=str, default="labels.jsonl",
                       help="Output JSONL file path")
    
    args = parser.parse_args()
    
    process_all_subjects(args.processed_dir, args.output_file)

