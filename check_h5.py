from pathlib import Path
import h5py
from PIL import Image
import re
import numpy as np


H5_DIR = Path("/fs/ess/PDE0022/jiaxiang/trident_processed_hancock_titan/20x_512px_0px_overlap/patches")
THUMBNAIL_DIR = Path("/fs/ess/PDE0022/jiaxiang/trident_processed_hancock_titan/thumbnails")


def extract_patient_id(name):
    m = re.search(r"PrimaryTumor_HE_(\d+)_patches\.h5$", name)
    if m is None:
        return None
    return m.group(1)


def find_thumbnail(patient_id):
    for ext in [".jpg", ".jpeg", ".png"]:
        p = THUMBNAIL_DIR / f"PrimaryTumor_HE_{patient_id}{ext}"
        if p.exists():
            return p
    return None


for h5_path in sorted(H5_DIR.glob("PrimaryTumor_HE_*_patches.h5"))[:10]:
    patient_id = extract_patient_id(h5_path.name)
    thumb_path = find_thumbnail(patient_id)

    print("=" * 100)
    print("H5:", h5_path.name)
    print("Patient ID:", patient_id)
    print("Thumbnail:", thumb_path)

    with h5py.File(h5_path, "r") as f:
        print("H5 keys:", list(f.keys()))

        print("\nFile attrs:")
        for k, v in f.attrs.items():
            print(f"  {k}: {v}")

        if "coords" in f:
            coords = f["coords"][:]
            print("\ncoords shape:", coords.shape)
            print("coords dtype:", coords.dtype)
            print("coords min:", np.min(coords, axis=0))
            print("coords max:", np.max(coords, axis=0))
            print("first 5 coords:")
            print(coords[:5])

            print("\ncoords attrs:")
            for k, v in f["coords"].attrs.items():
                print(f"  {k}: {v}")

    if thumb_path is not None:
        img = Image.open(thumb_path)
        print("\nThumbnail size:", img.size)