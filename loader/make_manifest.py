import json
from pathlib import Path
from datasets import load_from_disk

def main():
    path = Path("data/scilibrumodal-v2-data")
    ds = load_from_disk(str(path))
    if hasattr(ds, "keys") and "train" in ds:
        train = ds["train"]
    else:
        train = ds

    manifest = {
        "name": "scilibrumodal (v2)",
        "version": "1.1.0",
        "rows": int(train.num_rows),
        "features": list(train.features.keys()),
        "storage": {
            "type": "s3_public",
            "endpoint": "https://scilibrumodal-v2.object.pscloud.io/",
            "path": ""
        },
        "notes": [
            "v2 ships formula images as PNG files in img.tar.zst (extract into img/ for training)."
        ]
    }

    Path("manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Wrote manifest.json")

if __name__ == "__main__":
    main()
