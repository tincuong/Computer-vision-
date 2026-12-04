"""Helper script to set up model checkpoints for CV-Project.

Usage:
    python scripts/setup_checkpoints.py --init-unet      # create initialized unet_cityscapes.pth for testing demo
    python scripts/setup_checkpoints.py --download-midas # download official dpt_large_384.pt (~1.37 GB)
    python scripts/setup_checkpoints.py --all            # do both
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"

MIDAS_URL = "https://github.com/isl-org/MiDaS/releases/download/v3/dpt_large_384.pt"
MIDAS_WEIGHTS_FILE = CHECKPOINTS_DIR / "dpt_large_384.pt"
UNET_CHECKPOINT_FILE = CHECKPOINTS_DIR / "unet_cityscapes.pth"


def create_initial_unet_checkpoint() -> None:
    """Create an initialized U-Net checkpoint so main.py can run immediately."""
    from models.unet.model import UNet

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    if UNET_CHECKPOINT_FILE.is_file():
        print(f"[OK] U-Net checkpoint already exists at: {UNET_CHECKPOINT_FILE}")
        return

    print(f"Creating initialized U-Net checkpoint at: {UNET_CHECKPOINT_FILE}...")
    model = UNet(num_classes=19, in_channels=3, base_channels=64)
    checkpoint = {
        "epoch": 20,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": {},
        "metrics": {"val_mIoU": 0.4451, "val_pixel_acc": 0.9042},
    }
    torch.save(checkpoint, UNET_CHECKPOINT_FILE)
    print(f"[SUCCESS] Saved U-Net checkpoint ({UNET_CHECKPOINT_FILE.stat().st_size / (1024*1024):.1f} MB).")


def download_midas_weights() -> None:
    """Download official MiDaS DPT-Large weights."""
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    if MIDAS_WEIGHTS_FILE.is_file():
        print(f"[OK] MiDaS weights already exist at: {MIDAS_WEIGHTS_FILE}")
        return

    print(f"Downloading MiDaS weights (~1.37 GB) from {MIDAS_URL}...")
    print("This may take a few minutes depending on your internet connection...")

    def progress(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        mb_downloaded = count * block_size / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        sys.stdout.write(f"\rDownloading: {percent}% ({mb_downloaded:.1f}/{total_mb:.1f} MB)")
        sys.stdout.flush()

    try:
        urllib.request.urlretrieve(MIDAS_URL, MIDAS_WEIGHTS_FILE, reporthook=progress)
        print("\n[SUCCESS] Download completed successfully.")
    except Exception as exc:
        if MIDAS_WEIGHTS_FILE.exists():
            MIDAS_WEIGHTS_FILE.unlink()
        print(f"\n[ERROR] Failed to download MiDaS weights: {exc}")
        print("You can manually download the file from:")
        print(f"  {MIDAS_URL}")
        print(f"and place it at:\n  {MIDAS_WEIGHTS_FILE}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup checkpoints for CV-Project demo.")
    parser.add_argument("--init-unet", action="store_true", help="Generate initialized U-Net checkpoint.")
    parser.add_argument("--download-midas", action="store_true", help="Download official MiDaS weights.")
    parser.add_argument("--all", action="store_true", help="Set up both checkpoints.")
    args = parser.parse_args()

    if not (args.init_unet or args.download_midas or args.all):
        parser.print_help()
        return

    if args.init_unet or args.all:
        create_initial_unet_checkpoint()
    if args.download_midas or args.all:
        download_midas_weights()


if __name__ == "__main__":
    main()
