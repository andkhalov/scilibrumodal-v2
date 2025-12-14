from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Any, Literal, Dict

from datasets import load_from_disk, DatasetDict

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None  # type: ignore[assignment]

def _normalize_keywords(x: Any) -> List[str]:
    if x is None:
        return []
    if isinstance(x, list):
        return [str(i).strip() for i in x if str(i).strip()]
    # string case: split on common delimiters
    s = str(x).strip()
    if not s:
        return []
    # heuristic delimiters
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
    Load scilibrumodal (v2) from a local HF datasets save_to_disk directory.

    Args:
        path: Local path, e.g. ./data/scilibrumodal-v2-data
        images: Optional image loading configuration. Requires extracted PNGs in `image_root`.
            - mode="pil": adds PIL images as `image` in each batch (via with_transform)
            - mode="path": adds `image_path` strings in each batch (via with_transform)
        normalize: If True, normalizes keywords_* into lists of strings.

    Returns:
        datasets.DatasetDict
    """
    ds = load_from_disk(path)

    # ds may be Dataset or DatasetDict depending on how it was saved
    if hasattr(ds, "keys") and "train" in ds:
        dsd = ds
    else:
        dsd = DatasetDict({"train": ds})

    if normalize:
        def _map(row):
            row["keywords_en"] = _normalize_keywords(row.get("keywords_en"))
            row["keywords_ru"] = _normalize_keywords(row.get("keywords_ru"))
            return row

        dsd = dsd.map(_map, desc="Normalizing keywords", num_proc=1)

    if images is not None:
        root = Path(images.image_root)
        mode = images.mode
        convert = images.convert

        if mode == "pil" and Image is None:
            raise RuntimeError("PIL is not available. Install Pillow or use ImageLoadingConfig(mode='path').")

        def _transform(batch):
            # batch-wise for performance; keep deterministic order
            sources = batch["source"]
            row_ids = batch["row_id"]

            if mode == "path":
                paths = []
                for s, r in zip(sources, row_ids):
                    fname = get_image_filename(int(s), int(r))
                    paths.append(str(root / fname))
                batch["image_path"] = paths
                return batch

            # mode == "pil"
            imgs = []
            for s, r in zip(sources, row_ids):
                fname = get_image_filename(int(s), int(r))
                p = root / fname
                img = Image.open(p)  # type: ignore[misc]
                if convert:
                    img = img.convert(convert)
                imgs.append(img)
            batch["image"] = imgs
            return batch

        dsd = dsd.with_transform(_transform)

    return dsd
