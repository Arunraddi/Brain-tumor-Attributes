import nibabel as nib
import matplotlib.pyplot as plt
import numpy as np
import os

# ----- Your subject path -----
SUBJECT = r"C:\Users\arunr\Documents\brats\data\brats\ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData\BraTS-GLI-00000-000"

# Helper function
def load_vol(name):
    path = os.path.join(SUBJECT, name)
    if os.path.exists(path):
        print("Loaded:", name)
        return nib.load(path).get_fdata()
    else:
        print("Missing:", name)
        return None

# Load all modalities
t1n   = load_vol("BraTS-GLI-00000-000-t1n.nii.gz")    # T1w
t1c   = load_vol("BraTS-GLI-00000-000-t1c.nii.gz")    # T1 contrast
t2w   = load_vol("BraTS-GLI-00000-000-t2w.nii.gz")    # T2
t2f   = load_vol("BraTS-GLI-00000-000-t2f.nii.gz")    # FLAIR

# Try to find segmentation
seg = None
for cand in [
    "BraTS-GLI-00000-000-seg.nii.gz",
    "BraTS-GLI-00000-000_seg.nii.gz",
    "BraTS-GLI-00000-000-label.nii.gz"
]:
    temp = os.path.join(SUBJECT, cand)
    if os.path.exists(temp):
        seg = nib.load(temp).get_fdata()
        print("Loaded segmentation:", cand)
        break

# Choose middle slice
example_vol = next(v for v in [t1n, t1c, t2w, t2f] if v is not None)
mid = example_vol.shape[2] // 2

# Plot grid
plt.figure(figsize=(14,10))

idx = 1
names = [("T1n", t1n), ("T1c", t1c), ("T2w", t2w), ("FLAIR", t2f), ("Seg", seg)]
for name, vol in names:
    if vol is None: continue
    plt.subplot(2,3,idx)
    plt.title(f"{name} (slice {mid})")
    plt.imshow(vol[:,:,mid], cmap='gray')
    idx += 1

plt.tight_layout()
plt.show()
