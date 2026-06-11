import argparse
import re
from pathlib import Path

import h5py
import openslide
from PIL import Image


# =========================
# Config
# =========================
H5_DIR = Path("/fs/ess/PDE0022/jiaxiang/trident_processed_hancock_titan/20x_512px_0px_overlap/patches")

WSI_DIR = Path("/fs/ess/PDE0022/ysadek/data_he/WSI_PrimaryTumor_All_svs")

OUTPUT_DIR = Path("/fs/scratch/PDE0022/jiaxiang_data")

OUTPUT_PATCH_SIZE = 512


def normalize_patient_id(patient_id: str) -> str:
    """
    Accept:
        1 -> 001
        001 -> 001
    """
    return str(patient_id).zfill(3)


def get_h5_path(patient_id: str) -> Path:
    patient_id = normalize_patient_id(patient_id)
    h5_path = H5_DIR / f"PrimaryTumor_HE_{patient_id}_patches.h5"

    if not h5_path.exists():
        raise FileNotFoundError(f"H5 file not found: {h5_path}")

    return h5_path


def get_wsi_path(patient_id: str) -> Path:
    patient_id = normalize_patient_id(patient_id)
    wsi_path = WSI_DIR / f"PrimaryTumor_HE_{patient_id}.svs"

    if not wsi_path.exists():
        raise FileNotFoundError(f"WSI file not found: {wsi_path}")

    return wsi_path


def read_h5_coords_and_attrs(h5_path: Path):
    with h5py.File(h5_path, "r") as f:
        if "coords" not in f:
            raise KeyError(f"'coords' dataset not found in {h5_path}")

        coords = f["coords"][:]
        attrs = dict(f["coords"].attrs)

    required_attrs = [
        "level0_width",
        "level0_height",
        "patch_size",
        "patch_size_level0",
        "target_magnification",
    ]

    for key in required_attrs:
        if key not in attrs:
            raise KeyError(f"Missing coords attr '{key}' in {h5_path}")

    return coords, attrs


def crop_patch_from_wsi(
    slide: openslide.OpenSlide,
    x_level0: int,
    y_level0: int,
    patch_size_level0: int,
    output_size: int = 512,
) -> Image.Image:
    patch = slide.read_region(
        location=(int(x_level0), int(y_level0)),
        level=0,
        size=(int(patch_size_level0), int(patch_size_level0)),
    )

    patch = patch.convert("RGB")

    if patch.size != (output_size, output_size):
        patch = patch.resize(
            (output_size, output_size),
            Image.Resampling.BICUBIC,
        )

    return patch


def process_one_patient(patient_id: str):
    patient_id = normalize_patient_id(patient_id)

    h5_path = get_h5_path(patient_id)
    wsi_path = get_wsi_path(patient_id)

    patient_output_dir = OUTPUT_DIR / patient_id
    patient_output_dir.mkdir(parents=True, exist_ok=True)

    coords, attrs = read_h5_coords_and_attrs(h5_path)

    level0_width = int(attrs["level0_width"])
    level0_height = int(attrs["level0_height"])
    patch_size_target = int(attrs["patch_size"])
    patch_size_level0 = int(attrs["patch_size_level0"])
    target_magnification = attrs["target_magnification"]

    slide = openslide.OpenSlide(str(wsi_path))
    slide_w, slide_h = slide.dimensions

    print("=" * 100)
    print(f"Patient ID: {patient_id}")
    print(f"H5: {h5_path}")
    print(f"WSI: {wsi_path}")
    print(f"Output dir: {patient_output_dir}")
    print(f"Coords shape: {coords.shape}")
    print(f"H5 level0 size: ({level0_width}, {level0_height})")
    print(f"SVS level0 size: {slide.dimensions}")
    print(f"Patch size at target magnification: {patch_size_target}")
    print(f"Patch size at level0: {patch_size_level0}")
    print(f"Target magnification: {target_magnification}")

    if (slide_w != level0_width) or (slide_h != level0_height):
        print("[WARNING] H5 level0 size does not match SVS dimensions.")
        print("          This may indicate mismatched WSI or coordinate system.")
        print("          The script will still continue.")

    saved = 0
    skipped_existing = 0
    failed = 0

    for i, coord in enumerate(coords):
        x_level0 = int(coord[0])
        y_level0 = int(coord[1])

        out_name = f"patch_{i:06d}_x{x_level0}_y{y_level0}.jpg"
        out_path = patient_output_dir / out_name

        # 避免重跑时重复生成已经存在的 patch
        if out_path.exists():
            skipped_existing += 1
            continue

        try:
            patch = crop_patch_from_wsi(
                slide=slide,
                x_level0=x_level0,
                y_level0=y_level0,
                patch_size_level0=patch_size_level0,
                output_size=OUTPUT_PATCH_SIZE,
            )

            patch.save(out_path, quality=95)
            saved += 1

        except Exception as e:
            failed += 1
            print(
                f"[FAILED PATCH] patient={patient_id}, "
                f"index={i}, coord=({x_level0}, {y_level0}), error={e}"
            )

    slide.close()

    print("-" * 100)
    print(f"Patient ID: {patient_id}")
    print(f"Saved patches: {saved}")
    print(f"Skipped existing patches: {skipped_existing}")
    print(f"Failed patches: {failed}")
    print("Done.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--patient_id",
        required=True,
        help="Patient ID, e.g. 001 or 1",
    )

    args = parser.parse_args()

    process_one_patient(args.patient_id)


if __name__ == "__main__":
    main()