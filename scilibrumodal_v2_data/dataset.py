from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import os
import urllib.request
import xml.etree.ElementTree as ET

from datasets import Dataset, DatasetDict, load_from_disk

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]


def _normalize_keywords(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        return [str(i).strip() for i in x if str(i).strip()]
    s = str(x).strip()
    if not s:
        return []
    for delim in [";", ",", "|"]:
        if delim in s:
            return [p.strip() for p in s.split(delim) if p.strip()]
    return [s]


SRC_ID2TABLE: Dict[int, str] = {
    0: "herald_statements",
    1: "atlas_statements",
}


def get_image_filename(source: int, row_id: int) -> str:
    table = SRC_ID2TABLE.get(int(source))
    if table is None:
        raise ValueError(f"Unknown source id: {source!r}. Expected one of {sorted(SRC_ID2TABLE.keys())}.")
    return f"{table}_row{int(row_id)}.png"


@dataclass(frozen=True)
class ImageLoadingConfig:
    image_root: Path
    mode: Literal["pil", "path"] = "pil"
    convert: Literal["L", "RGB"] = "L"


def load_scilibrumodal_v2(
    path: str,
    *,
    images: Optional[ImageLoadingConfig] = None,
    normalize: bool = True,
) -> DatasetDict:
    """
    Load scilibrumodal (v2) from a local HF `datasets` save_to_disk directory.

    Args:
        path: Local path, e.g. ./data/scilibrumodal-v2-data
        images: Optional image loading configuration. Requires extracted PNGs in `image_root`.
            - mode="pil": adds PIL images as `image` in each batch (via with_transform)
            - mode="path": adds `image_path` strings in each batch (via with_transform)
        normalize: If True, normalizes keywords_* into lists of strings.
    """
    ds = load_from_disk(path)

    # ds may be Dataset or DatasetDict depending on how it was saved
    if hasattr(ds, "keys") and "train" in ds:
        dsd: DatasetDict = ds  # type: ignore[assignment]
    else:
        dsd = DatasetDict({"train": ds})  # type: ignore[arg-type]

    # NOTE: normalization is done lazily via with_transform (no full-dataset .map())
    # to keep the "one-liner load" fast.
    if images is not None:
        root = Path(images.image_root)
        mode = images.mode
        convert = images.convert

        if mode == "pil" and Image is None:
            raise RuntimeError("PIL is not available. Install Pillow or use ImageLoadingConfig(mode='path').")

    def _transform(batch):
        if normalize:
            # keywords may arrive as list[str] already; normalize is idempotent
            if "keywords_en" in batch:
                batch["keywords_en"] = [_normalize_keywords(x) for x in batch["keywords_en"]]
            if "keywords_ru" in batch:
                batch["keywords_ru"] = [_normalize_keywords(x) for x in batch["keywords_ru"]]

        if images is None:
            return batch

        sources = batch["source"]
        row_ids = batch["row_id"]

        if images.mode == "path":
            paths = []
            for s, r in zip(sources, row_ids):
                fname = get_image_filename(int(s), int(r))
                paths.append(str(Path(images.image_root) / fname))
            batch["image_path"] = paths
            return batch

        # images.mode == "pil"
        imgs = []
        for s, r in zip(sources, row_ids):
            fname = get_image_filename(int(s), int(r))
            p = Path(images.image_root) / fname
            img = Image.open(p)  # type: ignore[misc]
            if images.convert:
                img = img.convert(images.convert)
            imgs.append(img)
        batch["image"] = imgs
        return batch

    if normalize or images is not None:
        dsd = dsd.with_transform(_transform)

    return dsd


@dataclass(frozen=True)
class ScilibrumodalV2Data:
    """
    Convenience callable "class" wrapper around scilibrumodal_v2_data().
    """

    data_dir: Optional[str | Path] = None
    download: bool = False
    images_mode: Optional[Literal["pil", "path"]] = None
    images_dir: Optional[str | Path] = None
    normalize: bool = True

    def __call__(self, *, split: Literal["train"] = "train") -> Dataset:
        return scilibrumodal_v2_data(
            data_dir=self.data_dir,
            split=split,
            download=self.download,
            images_mode=self.images_mode,
            images_dir=self.images_dir,
            normalize=self.normalize,
        )


def _fetch_xml(url: str) -> bytes:
    with urllib.request.urlopen(url) as r:  # noqa: S310
        return r.read()


def _parse_s3_listbucket(xml_bytes: bytes) -> dict[str, int]:
    root = ET.fromstring(xml_bytes)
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


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as r:  # noqa: S310
        with open(tmp, "wb") as f:
            while True:
                chunk = r.read(8 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    os.replace(tmp, dst)


def ensure_scilibrumodal_v2_local(
    out_dir: str | Path,
    *,
    endpoint: str = "https://scilibrumodal-v2.object.pscloud.io/",
    expected: Optional[list[str]] = None,
) -> Path:
    """
    Ensure core dataset files exist locally; downloads missing or size-mismatched files.

    Notes:
      - This downloads the HF `save_to_disk` directory (arrows + metadata) and `img.tar.zst`.
      - It does NOT extract images; use `scripts/extract_images.sh` (or your own) to create `img/`.
    """
    out_dir = Path(out_dir)
    expected = expected or [
        "dataset_dict.json",
        "img.tar.zst",
        "train/data-00000-of-00002.arrow",
        "train/data-00001-of-00002.arrow",
        "train/dataset_info.json",
        "train/state.json",
    ]

    remote = _parse_s3_listbucket(_fetch_xml(endpoint))

    for rp in expected:
        dst = out_dir / rp
        want = remote.get(rp)
        have = dst.stat().st_size if dst.exists() else None
        if want is None:
            raise RuntimeError(f"Remote key missing in bucket listing: {rp!r}")
        if have == want:
            continue
        _download_file(endpoint.rstrip("/") + "/" + rp, dst)

    return out_dir


def scilibrumodal_v2_data(
    *,
    data_dir: Optional[str | Path] = None,
    split: Literal["train"] = "train",
    download: bool = False,
    images_mode: Optional[Literal["pil", "path"]] = None,
    images_dir: Optional[str | Path] = None,
    normalize: bool = True,
) -> Dataset:
    """
    One-liner dataset access.

    Examples:
      ds = scilibrumodal_v2_data(download=True)  # downloads into cache if not present
      ds = scilibrumodal_v2_data(data_dir="./data/scilibrumodal-v2-data")
      ds = scilibrumodal_v2_data(images_mode="path", images_dir="./data/scilibrumodal-v2-data/img")
    """
    if data_dir is None:
        env = os.environ.get("SCILIBRUMODAL_V2_DATA_DIR")
        if env:
            data_dir = env
        else:
            # Prefer local repo layout if present; else use cache.
            repo_guess = Path.cwd() / "data" / "scilibrumodal-v2-data"
            if repo_guess.exists():
                data_dir = repo_guess
            else:
                data_dir = Path.home() / ".cache" / "scilibrumodal_v2_data" / "scilibrumodal-v2-data"

    data_dir = Path(data_dir)
    if not data_dir.exists():
        if not download:
            raise FileNotFoundError(
                f"Dataset directory not found: {str(data_dir)!r}. "
                f"Pass data_dir=..., or set download=True, or set SCILIBRUMODAL_V2_DATA_DIR."
            )
        ensure_scilibrumodal_v2_local(data_dir)

    images = None
    if images_mode is not None:
        if images_dir is None:
            images_dir = data_dir / "img"
        images = ImageLoadingConfig(image_root=Path(images_dir), mode=images_mode)

    dsd = load_scilibrumodal_v2(str(data_dir), images=images, normalize=normalize)
    return dsd[split]


