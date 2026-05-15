"""
Preprocess ACDC dataset from NIfTI to npz (train slices) + h5 (test volumes).

Follows the same format as Synapse dataset for compatibility.
Standard split: 70 train, 10 val, 20 test (from 100 training patients).
Labels: 0=background, 1=RV, 2=Myo, 3=LV → 4 classes.

Usage:
    python preprocess_acdc.py
"""
import os
import numpy as np
import nibabel as nib
import h5py
from pathlib import Path


def load_nifti(path):
    """Load NIfTI file and return numpy array."""
    return nib.load(str(path)).get_fdata()


def normalize_image(image):
    """Normalize image to zero mean and unit variance per volume."""
    mean = np.mean(image)
    std = np.std(image)
    if std > 0:
        image = (image - mean) / std
    return image


def process_acdc():
    raw_dir = Path('../dataset/ACDC/training')
    out_dir = Path('../dataset/ACDC_processed')

    train_npz_dir = out_dir / 'train_npz'
    test_vol_dir = out_dir / 'test_vol_h5'
    list_dir = out_dir / 'lists'

    train_npz_dir.mkdir(parents=True, exist_ok=True)
    test_vol_dir.mkdir(parents=True, exist_ok=True)
    list_dir.mkdir(parents=True, exist_ok=True)

    # Get all patient directories
    patients = sorted([d for d in raw_dir.iterdir()
                       if d.is_dir() and d.name.startswith('patient')])
    print(f'Found {len(patients)} patients')

    # Standard split: 70 train, 10 val (used as part of train), 20 test
    train_patients = patients[:70]
    val_patients = patients[70:80]
    test_patients = patients[80:100]

    print(f'Train: {len(train_patients)}, Val: {len(val_patients)}, Test: {len(test_patients)}')

    train_slices = []
    test_volumes = []

    # Process training patients → 2D slices as npz
    for patient_dir in train_patients + val_patients:
        patient_name = patient_dir.name
        # Find ED and ES frames
        frame_files = sorted(patient_dir.glob('*_frame[0-9]*.nii.gz'))
        frame_files = [f for f in frame_files if '_gt' not in f.name and '_4d' not in f.name]

        for frame_file in frame_files:
            gt_file = str(frame_file).replace('.nii.gz', '_gt.nii.gz')
            if not os.path.exists(gt_file):
                continue

            image = load_nifti(frame_file)   # (H, W, D)
            label = load_nifti(gt_file)      # (H, W, D)
            image = normalize_image(image)

            # Extract 2D slices
            for s in range(image.shape[2]):
                img_slice = image[:, :, s]
                lbl_slice = label[:, :, s]

                # Skip empty slices (no foreground)
                if lbl_slice.max() == 0:
                    continue

                frame_id = frame_file.stem.split('_')[-1]  # e.g., 'frame01'
                slice_name = f'{patient_name}_{frame_id}_slice{s:03d}'
                np.savez(train_npz_dir / f'{slice_name}.npz',
                         image=img_slice.astype(np.float32),
                         label=lbl_slice.astype(np.uint8))
                train_slices.append(slice_name)

    print(f'Total training slices: {len(train_slices)}')

    # Process test patients → 3D volumes as h5
    for patient_dir in test_patients:
        patient_name = patient_dir.name
        frame_files = sorted(patient_dir.glob('*_frame[0-9]*.nii.gz'))
        frame_files = [f for f in frame_files if '_gt' not in f.name and '_4d' not in f.name]

        for frame_file in frame_files:
            gt_file = str(frame_file).replace('.nii.gz', '_gt.nii.gz')
            if not os.path.exists(gt_file):
                continue

            image = load_nifti(frame_file)
            label = load_nifti(gt_file)
            image = normalize_image(image)

            frame_id = frame_file.stem.split('_')[-1]
            vol_name = f'{patient_name}_{frame_id}'

            # Save as h5 with shape (D, H, W) to match Synapse format
            image_3d = np.transpose(image, (2, 0, 1)).astype(np.float32)
            label_3d = np.transpose(label, (2, 0, 1)).astype(np.uint8)

            with h5py.File(test_vol_dir / f'{vol_name}.npy.h5', 'w') as f:
                f.create_dataset('image', data=image_3d)
                f.create_dataset('label', data=label_3d)
            test_volumes.append(vol_name)

    print(f'Total test volumes: {len(test_volumes)}')

    # Write list files
    with open(list_dir / 'train.txt', 'w') as f:
        for name in sorted(train_slices):
            f.write(name + '\n')

    with open(list_dir / 'test_vol.txt', 'w') as f:
        for name in sorted(test_volumes):
            f.write(name + '\n')

    print(f'Lists written to {list_dir}')
    print('Done!')


if __name__ == '__main__':
    process_acdc()
