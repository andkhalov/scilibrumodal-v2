from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import (
    delete_unpacked_images,
    dataset_info,
    ensure_scilibrumodal_v2_local,
    scilibrumodal_v2_data,
    show_sample,
    unpack_images,
)


def unpack_images_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None, help="Dataset directory (default: env/./data/.../cache)")
    ap.add_argument("--force", action="store_true", help="Delete existing img/ before extraction")
    ap.add_argument("--limit", type=int, default=None, help="Extract only first N images (debug/testing)")
    args = ap.parse_args()

    data_dir = args.data_dir or (Path.cwd() / "data" / "scilibrumodal-v2-data")
    unpack_images(data_dir, force=bool(args.force), limit=args.limit, verbose=True)


def delete_unpacked_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()
    data_dir = args.data_dir or (Path.cwd() / "data" / "scilibrumodal-v2-data")
    delete_unpacked_images(data_dir, verbose=True)


def info_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--full-image-scan", action="store_true")
    args = ap.parse_args()
    data_dir = args.data_dir or (Path.cwd() / "data" / "scilibrumodal-v2-data")
    info = dataset_info(data_dir, full_image_scan=bool(args.full_image_scan))
    print(json.dumps(info, ensure_ascii=False, indent=2))


def show_sample_main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--idx", type=int, default=None)
    args = ap.parse_args()

    data_dir = args.data_dir or (Path.cwd() / "data" / "scilibrumodal-v2-data")
    ensure_scilibrumodal_v2_local(data_dir, verbose=True)
    # Prefer PIL images if already unpacked, else fallback to image_path mode
    if (Path(data_dir) / "img").exists():
        ds = scilibrumodal_v2_data(data_dir=data_dir, with_images=True, images_mode="pil", verbose=True)
    else:
        ds = scilibrumodal_v2_data(data_dir=data_dir, with_images=True, images_mode="path", verbose=True)
    show_sample(ds, idx=args.idx, show_image=True)


