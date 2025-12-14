import argparse

def _imports():
    """
    Allow both:
      - python -m loader.validate_sample ...
      - python loader/validate_sample.py ...
    """
    try:
        from loader.load_scilibrumodal import load_scilibrumodal_v2, ImageLoadingConfig  # type: ignore
        return load_scilibrumodal_v2, ImageLoadingConfig
    except Exception:
        # likely executed as a script; add repo root to sys.path
        import sys
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(repo_root))
        from loader.load_scilibrumodal import load_scilibrumodal_v2, ImageLoadingConfig  # type: ignore
        return load_scilibrumodal_v2, ImageLoadingConfig

def main():
    load_scilibrumodal_v2, ImageLoadingConfig = _imports()

    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument(
        "--image-root",
        default=None,
        help="Optional path to extracted PNG images directory (e.g. ./data/scilibrumodal-v2-data/img).",
    )
    ap.add_argument(
        "--image-mode",
        choices=["pil", "path"],
        default="pil",
        help="How to attach images when --image-root is provided.",
    )
    args = ap.parse_args()

    images = None
    if args.image_root:
        images = ImageLoadingConfig(image_root=args.image_root, mode=args.image_mode)

    ds = load_scilibrumodal_v2(args.path, images=images, normalize=True)
    d = ds["train"]

    print(ds)
    print("num_rows:", d.num_rows)
    print("features:", list(d.features.keys()))
    # NOTE: if images are attached via with_transform, d[0] may include image/image_path
    print("sample[0]:", d[0])

if __name__ == "__main__":
    main()
