from __future__ import annotations

import argparse
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path


def fetch_xml(url: str) -> bytes:
    with urllib.request.urlopen(url) as r:  # noqa: S310
        return r.read()


def parse_s3_listbucket(xml_bytes: bytes) -> dict[str, int]:
    """
    Parse S3 ListBucketResult XML into {key: size}.
    """
    root = ET.fromstring(xml_bytes)
    # Namespace is typically: http://s3.amazonaws.com/doc/2006-03-01/
    ns = ""
    if root.tag.startswith("{") and "}" in root.tag:
        ns = root.tag.split("}")[0].strip("{")

    def q(tag: str) -> str:
        return f"{{{ns}}}{tag}" if ns else tag

    out: dict[str, int] = {}
    for c in root.findall(q("Contents")):
        key_el = c.find(q("Key"))
        size_el = c.find(q("Size"))
        if key_el is None or size_el is None:
            continue
        out[key_el.text or ""] = int(size_el.text or "0")
    return out


def local_sizes(local_dir: Path, rel_paths: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for rp in rel_paths:
        p = local_dir / rp
        out[rp] = p.stat().st_size
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://scilibrumodal-v2.object.pscloud.io/", help="S3 bucket URL")
    ap.add_argument("--local-dir", default="./data/scilibrumodal-v2-data", help="Local dataset directory")
    args = ap.parse_args()

    local_dir = Path(args.local_dir)
    expected = [
        "dataset_dict.json",
        "img.tar.zst",
        "train/data-00000-of-00003.arrow",
        "train/data-00001-of-00003.arrow",
        "train/data-00002-of-00003.arrow",
        "train/dataset_info.json",
        "train/state.json",
    ]

    for rp in expected:
        if not (local_dir / rp).exists():
            print(f"[local missing] {rp}", file=sys.stderr)
            return 2

    remote = parse_s3_listbucket(fetch_xml(args.url))
    local = local_sizes(local_dir, expected)

    ok = True
    for rp in expected:
        remote_size = remote.get(rp)
        if remote_size is None:
            print(f"[remote missing] {rp}")
            ok = False
            continue
        if int(remote_size) != int(local[rp]):
            print(f"[size mismatch] {rp}: remote={remote_size} local={local[rp]}")
            ok = False
        else:
            print(f"[ok] {rp} size={remote_size}")

    extra_remote = sorted(set(remote.keys()) - set(expected))
    if extra_remote:
        # Keep this informational; S3 bucket may contain other files (README.md, etc.)
        print(f"[note] remote has {len(extra_remote)} extra keys (showing first 20):")
        for k in extra_remote[:20]:
            print(f"  - {k}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


