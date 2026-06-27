"""Download ShapeNetPart airplane (with normals) and extract the airplane subset.

Source: HuggingFace dataset `zhangtao-whu/point_cloud_datasets` (ungated).
Set HTTPS_PROXY if you need a proxy.

Usage: uv run python scripts/download_data.py
"""
import os
import zipfile

from huggingface_hub import hf_hub_download

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "raw")
SYNSET = "02691156"  # airplane
ZIP_NAME = "shapenetcore_partanno_segmentation_benchmark_v0_normal"


def main():
    os.makedirs(RAW, exist_ok=True)
    print("downloading ShapeNetPart-normal (707 MB) ...", flush=True)
    zpath = hf_hub_download(
        repo_id="zhangtao-whu/point_cloud_datasets",
        repo_type="dataset",
        filename=f"pcm/ShapeNetPart/{ZIP_NAME}.zip",
        local_dir=RAW,
    )
    print("extracting airplane subset + splits ...", flush=True)
    with zipfile.ZipFile(zpath) as zf:
        members = [m for m in zf.namelist()
                   if f"{ZIP_NAME}/{SYNSET}/" in m
                   or f"{ZIP_NAME}/train_test_split/" in m]
        zf.extractall(RAW, members=members)
    dst = os.path.join(RAW, ZIP_NAME, SYNSET)
    print(f"done. airplane files: {len(os.listdir(dst))} in {dst}", flush=True)


if __name__ == "__main__":
    main()
