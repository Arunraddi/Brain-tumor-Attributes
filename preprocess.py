#!/usr/bin/env python3
"""
Preprocess BraTS 2023 dataset (improved).
- Loads NIfTI files (.nii/.nii.gz)
- Normalizes, optional skull-strip, resamples to target shape (D,H,W)
- Saves image stack as <id>_image.npy (dtype=float32) shaped (4, D, H, W)
- Saves segmentation as <id>_seg.npy (dtype=uint8) shaped (D, H, W)
- Saves metadata <id>_meta.json with affine, voxel dims, seg_labels, file mapping
"""

import os
import json
import numpy as np
import nibabel as nib
from scipy import ndimage
from typing import Tuple, Optional, List, Dict
import argparse
from tqdm import tqdm
import warnings

# ---------------------------
# Utilities
# ---------------------------

def load_nifti(filepath: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Load NIfTI file and return volume, affine, and header info dict.
    Accepts both .nii and .nii.gz.
    """
    nii = nib.load(filepath)
    data = nii.get_fdata(dtype=np.float32)
    affine = nii.affine
    hdr = nii.header
    header_info = {
        "dim": list(hdr.get_data_shape()),
        "pixdim": hdr.get_zooms(),
        "datatype": str(hdr.get_data_dtype())
    }
    return data, affine, header_info


def normalize_volume(volume: np.ndarray, method: str = 'zscore') -> np.ndarray:
    """Normalize volume using specified method; ignores zeros as background."""
    vol = volume.copy()
    nonzero = vol > 0
    if nonzero.sum() == 0:
        return vol
    
    if method == 'zscore':
        vals = vol[nonzero]
        mean = float(vals.mean())
        std = float(vals.std())
        if std > 0:
            vol[nonzero] = (vol[nonzero] - mean) / std
    elif method == 'minmax':
        vals = vol[nonzero]
        vmin = float(vals.min())
        vmax = float(vals.max())
        if vmax > vmin:
            vol[nonzero] = (vol[nonzero] - vmin) / (vmax - vmin)
    elif method == 'robust':
        vals = vol[nonzero]
        p2, p98 = np.percentile(vals, [2, 98])
        clipped = np.clip(vol[nonzero], p2, p98)
        vol[nonzero] = (clipped - p2) / (p98 - p2 + 1e-8)
    else:
        raise ValueError(f"Unknown normalize method: {method}")
    return vol


def resample_volume(volume: np.ndarray,
                   target_shape: Tuple[int, int, int],
                   order: int = 3) -> np.ndarray:
    """Resample 3D `volume` to `target_shape` (D,H,W) using scipy.ndimage.zoom."""
    current_shape = tuple(int(x) for x in volume.shape)
    if len(current_shape) != 3:
        raise ValueError(f"Volume must be 3D, got shape {current_shape}")
    zoom = [float(target_shape[i]) / current_shape[i] for i in range(3)]
    resampled = ndimage.zoom(volume, zoom, order=order, mode='nearest')
    return resampled


def skull_strip_simple(volume: np.ndarray, threshold_percentile: float = 1.0) -> np.ndarray:
    """Very simple skull strip; keep largest connected component above threshold."""
    vol = volume.copy()
    nonzero = vol > 0
    if nonzero.sum() == 0:
        return vol
    thr = np.percentile(vol[nonzero], threshold_percentile)
    mask = vol > thr
    labeled, n = ndimage.label(mask)
    if n > 0:
        sizes = np.bincount(labeled.ravel())
        # skip background index 0
        largest = np.argmax(sizes[1:]) + 1
        mask = labeled == largest
    return vol * mask


def remove_small_components(mask: np.ndarray, min_voxels: int = 10) -> np.ndarray:
    """Remove connected components smaller than min_voxels from binary mask."""
    labeled, num = ndimage.label(mask)
    if num == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    remove = np.zeros_like(mask, dtype=bool)
    for i, c in enumerate(counts):
        if i == 0:
            continue
        if c < min_voxels:
            remove |= (labeled == i)
    mask = mask & (~remove)
    return mask


def find_modality_file(subject_dir: str, patterns: List[str]) -> Optional[str]:
    """Return first matching file in subject_dir that contains any of the patterns (case-insensitive)."""
    files = os.listdir(subject_dir)
    for f in files:
        low = f.lower()
        for p in patterns:
            if p.lower() in low and (low.endswith('.nii') or low.endswith('.nii.gz')):
                return os.path.join(subject_dir, f)
    return None


# ---------------------------
# Main processing
# ---------------------------

def process_subject(subject_dir: str,
                   output_dir: str,
                   target_shape: Tuple[int, int, int] = (128, 128, 128),
                   normalize_method: str = 'zscore',
                   apply_skull_strip: bool = False,
                   clean_seg_min_voxels: int = 0) -> bool:
    """
    Process single subject directory. Returns True on success.
    """
    subject_id = os.path.basename(subject_dir.rstrip("/\\"))
    
    modalities = {
        'T1w': ['t1w', 't1n', 't1'],
        'T1gd': ['t1gd', 't1ce', 't1c'],
        'T2w': ['t2w', 't2'],
        'FLAIR': ['flair', 't2f', 't2_flair', 'flair_axial'],
        'seg': ['seg', 'segmentation']
    }
    
    found = {}
    affines = {}
    headers = {}
    volumes = {}
    
    # Find files
    for mod, pats in modalities.items():
        path = find_modality_file(subject_dir, pats)
        if path is None:
            print(f"[WARN] {subject_id}: missing modality {mod}")
            return False
        try:
            vol, aff, hdr = load_nifti(path)
            volumes[mod] = vol
            affines[mod] = aff
            headers[mod] = hdr
            found[mod] = os.path.basename(path)
        except Exception as e:
            print(f"[ERROR] {subject_id}: failed loading {path}: {e}")
            return False
    
    # Use segmentation affine as reference if present
    reference_affine = affines.get('seg', next(iter(affines.values())))
    
    # compute voxel dims (mm) along axes and voxel volume mm^3
    voxel_dims = np.linalg.norm(reference_affine[:3, :3], axis=0).tolist()
    voxel_mm3 = float(np.prod(voxel_dims))
    
    processed = {}
    
    # Process modalities
    for mod, vol in volumes.items():
        if mod != 'seg':
            v = normalize_volume(vol, method=normalize_method)
            if apply_skull_strip:
                v = skull_strip_simple(v)
        else:
            v = vol  # segmentation kept as-is
        
        # resample
        order = 0 if mod == 'seg' else 3
        try:
            r = resample_volume(v, target_shape, order=order)
        except Exception as e:
            print(f"[ERROR] {subject_id}: resample failed for {mod}: {e}")
            return False
        
        # postprocess segmentation
        if mod == 'seg':
            # round & cast to uint8
            r = np.round(r).astype(np.uint8)
            if clean_seg_min_voxels > 0:
                # clean small islands for each label >0
                cleaned = np.zeros_like(r, dtype=bool)
                labels = np.unique(r)
                for lab in labels:
                    if lab == 0:
                        continue
                    mask = r == lab
                    mask = remove_small_components(mask, min_voxels=clean_seg_min_voxels)
                    cleaned |= mask
                # try to preserve labels (simple fallback: binary tumor mask)
                if cleaned.sum() > 0:
                    r = (cleaned.astype(np.uint8)) * 1  # label 1
        else:
            # ensure float32
            r = r.astype(np.float32)
        
        processed[mod] = r
    
    # Stack images in order: T1w, T1gd, T2w, FLAIR => (C, D, H, W)
    image_stack = np.stack([processed['T1w'], processed['T1gd'], processed['T2w'], processed['FLAIR']], axis=0)
    
    # Ensure consistent dtypes
    image_stack = image_stack.astype(np.float32)
    seg_arr = processed['seg'].astype(np.uint8)
    
    # Save
    os.makedirs(output_dir, exist_ok=True)
    image_path = os.path.join(output_dir, f"{subject_id}_image.npy")
    seg_path = os.path.join(output_dir, f"{subject_id}_seg.npy")
    meta_path = os.path.join(output_dir, f"{subject_id}_meta.json")
    
    try:
        np.save(image_path, image_stack)
        np.save(seg_path, seg_arr)
    except Exception as e:
        print(f"[ERROR] {subject_id}: failed to save arrays: {e}")
        return False
    
    # compute seg_labels
    seg_labels = np.unique(seg_arr).tolist()
    
    # intensity stats (per modality) - use pre-resample original volumes if available
    intensity_stats = {}
    for mod in ['T1w', 'T1gd', 'T2w', 'FLAIR']:
        arr = processed[mod]
        nonzero = arr[arr != 0]
        if nonzero.size > 0:
            intensity_stats[mod] = {
                "min": float(nonzero.min()),
                "max": float(nonzero.max()),
                "mean": float(nonzero.mean())
            }
        else:
            intensity_stats[mod] = {"min": 0.0, "max": 0.0, "mean": 0.0}
    
    meta = {
        "id": subject_id,
        "files": found,
        "affine": reference_affine.tolist(),
        "voxel_dims_mm": voxel_dims,
        "voxel_mm3": voxel_mm3,
        "seg_labels": seg_labels,
        "original_shapes": {k: list(volumes[k].shape) for k in volumes},
        "target_shape": list(target_shape),
        "normalize_method": normalize_method,
        "intensity_stats": intensity_stats
    }
    
    try:
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
    except Exception as e:
        print(f"[WARN] {subject_id}: failed to write meta: {e}")
    
    return True


def preprocess_dataset(data_dir: str,
                      output_dir: str,
                      target_shape: Tuple[int, int, int] = (128, 128, 128),
                      normalize_method: str = 'zscore',
                      apply_skull_strip: bool = False,
                      clean_seg_min_voxels: int = 0):
    """
    Preprocess all subject folders in data_dir and save to output_dir.
    target_shape is (D, H, W).
    """
    # find subject subfolders (direct children directories)
    subject_dirs = [os.path.join(data_dir, d) for d in os.listdir(data_dir)
                   if os.path.isdir(os.path.join(data_dir, d))]
    
    # create output dir upfront so summary write will succeed even if all subjects fail
    os.makedirs(output_dir, exist_ok=True)
    
    summary = {"total": len(subject_dirs), "successful": [], "failed": []}
    
    print(f"Processing {len(subject_dirs)} subjects...")
    for subject_dir in tqdm(subject_dirs):
        ok = process_subject(subject_dir,
                            output_dir,
                            target_shape=target_shape,
                            normalize_method=normalize_method,
                            apply_skull_strip=apply_skull_strip,
                            clean_seg_min_voxels=clean_seg_min_voxels)
        sid = os.path.basename(subject_dir.rstrip("/\\"))
        if ok:
            summary["successful"].append(sid)
        else:
            summary["failed"].append(sid)
    
    # save summary
    try:
        with open(os.path.join(output_dir, "preprocess_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
    except Exception as e:
        print(f"[WARN] Could not save preprocess summary: {e}")
    
    print(f"\nPreprocessing complete! Successful: {len(summary['successful'])}, Failed: {len(summary['failed'])}")
    if len(summary['failed']) > 0:
        print("Failed subjects:", summary['failed'][:10])


# ---------------------------
# CLI
# ---------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess BraTS dataset (improved)")
    parser.add_argument("--data_dir", type=str, required=True,
                       help="Root directory with subject subfolders")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Directory to save processed .npy files")
    parser.add_argument("--target_shape", type=int, nargs=3, default=[128, 128, 128],
                       help="Target shape (D H W)")
    parser.add_argument("--normalize_method", type=str, default="zscore",
                       choices=["zscore", "minmax", "robust"])
    parser.add_argument("--skull_strip", action="store_true",
                       help="Apply simple skull stripping")
    parser.add_argument("--clean_seg_min_voxels", type=int, default=0,
                       help="Remove small seg components smaller than this (voxels). 0 = disabled.")
    
    args = parser.parse_args()
    
    preprocess_dataset(
        args.data_dir,
        args.output_dir,
        target_shape=tuple(args.target_shape),
        normalize_method=args.normalize_method,
        apply_skull_strip=args.skull_strip,
        clean_seg_min_voxels=args.clean_seg_min_voxels
    )
