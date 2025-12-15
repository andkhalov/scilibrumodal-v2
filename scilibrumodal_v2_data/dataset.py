from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import os
import urllib.request
import xml.etree.ElementTree as ET
import random
import shutil
import tarfile
import time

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

def resolve_data_dir(data_dir: Optional[str | Path] = None) -> Path:
    """
    Resolve where dataset lives (or should be downloaded to).

    Priority:
      1) explicit data_dir
      2) SCILIBRUMODAL_V2_DATA_DIR env (non-empty)
      3) ./data/scilibrumodal-v2-data if exists (repo layout)
      4) ~/.cache/scilibrumodal_v2_data/scilibrumodal-v2-data
    """
    if data_dir is not None:
        return Path(data_dir)

    env = os.environ.get("SCILIBRUMODAL_V2_DATA_DIR")
    if env and str(env).strip():
        return Path(env)

    repo_guess = Path.cwd() / "data" / "scilibrumodal-v2-data"
    if repo_guess.exists():
        return repo_guess

    return Path.home() / ".cache" / "scilibrumodal_v2_data" / "scilibrumodal-v2-data"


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
            done = 0
            while True:
                chunk = r.read(8 * 1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
    os.replace(tmp, dst)


def ensure_scilibrumodal_v2_local(
    out_dir: str | Path,
    *,
    endpoint: str = "https://scilibrumodal-v2.object.pscloud.io/",
    expected: Optional[list[str]] = None,
    verbose: bool = True,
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
            if verbose:
                print(f"[ok] {rp} (already) size={have}")
            continue
        if verbose:
            why = "missing" if have is None else f"size_mismatch local={have} remote={want}"
            print(f"[download] {rp} -> {dst} ({why})")
        _download_file(endpoint.rstrip("/") + "/" + rp, dst)
        if verbose:
            print(f"[ok] {rp} (downloaded) size={dst.stat().st_size}")

    return out_dir


def unpack_images(
    data_dir: str | Path,
    *,
    archive_name: str = "img.tar.zst",
    out_subdir: str = "img",
    force: bool = False,
    verify: bool = True,
    only_filenames: Optional[set[str]] = None,
    limit: Optional[int] = None,
    verbose: bool = True,
) -> Path:
    """
    Unpack img.tar.zst into img/ using python (zstandard + tarfile).

    Args:
        data_dir: dataset root dir containing img.tar.zst
        archive_name: archive filename
        out_subdir: output directory name (default 'img')
        force: if True, deletes existing out_dir before extracting
        verify: if True, checks at least one extracted file exists
        limit: if set, extract only first N files (useful for quick HOT_TEST)
        verbose: prints progress
    """
    data_dir = Path(data_dir)
    archive = data_dir / archive_name
    out_dir = data_dir / out_subdir

    if not archive.exists():
        raise FileNotFoundError(f"Archive not found: {str(archive)!r}")

    if out_dir.exists() and force:
        if verbose:
            print(f"[delete] removing existing {out_dir}")
        shutil.rmtree(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import zstandard as zstd  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "zstandard is required to unpack images. Install: pip install zstandard"
        ) from e

    if only_filenames is not None and len(only_filenames) == 0:
        raise ValueError("only_filenames was provided but empty.")

    if verbose:
        print(f"[unpack] {archive} -> {out_dir}")

    t0 = time.time()
    extracted = 0
    skipped_appledouble = 0
    extracted_names: set[str] = set()
    with open(archive, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    # Flatten: always write to out_dir/<basename>. This guarantees loader can find files.
                    basename = Path(member.name).name
                    if not basename:
                        continue
                    # Skip macOS AppleDouble / metadata files that may exist inside tar
                    if basename.startswith("._") or basename == ".DS_Store":
                        skipped_appledouble += 1
                        continue
                    if only_filenames is not None and basename not in only_filenames:
                        continue
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    dst = out_dir / basename
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with open(dst, "wb") as f:
                        shutil.copyfileobj(src, f, length=8 * 1024 * 1024)
                    extracted += 1
                    extracted_names.add(basename)
                    if verbose and (extracted <= 3 or extracted % 50000 == 0):
                        print(f"[unpack] extracted={extracted}")
                    if only_filenames is not None and extracted_names.issuperset(only_filenames):
                        break
                    if limit is not None and extracted >= int(limit):
                        break

    if verbose:
        dt = time.time() - t0
        print(f"[ok] unpack done extracted={extracted} skipped_appledouble={skipped_appledouble} in {dt:.1f}s")

    if verify:
        if only_filenames is not None:
            missing = [n for n in sorted(only_filenames) if not (out_dir / n).exists()]
            if missing:
                raise RuntimeError(f"Unpack verification failed: missing {len(missing)} files, e.g. {missing[:5]}")
        else:
            # verify at least one png exists (flat)
            any_png = any(p.name.lower().endswith(".png") for p in out_dir.iterdir())
            if not any_png:
                raise RuntimeError(f"Unpack verification failed: no .png found in {out_dir}")
        if verbose:
            print(f"[ok] verify: pngs exist in {out_dir}")

    return out_dir


def delete_unpacked_images(
    data_dir: str | Path,
    *,
    out_subdir: str = "img",
    verbose: bool = True,
) -> None:
    data_dir = Path(data_dir)
    out_dir = data_dir / out_subdir
    if not out_dir.exists():
        if verbose:
            print(f"[ok] nothing to delete: {out_dir} not found")
        return
    if verbose:
        print(f"[delete] {out_dir}")
    shutil.rmtree(out_dir)
    if verbose:
        print("[ok] deleted")


def delete_unpacked(data_dir: str | Path, *, verbose: bool = True) -> None:
    """Alias for delete_unpacked_images()."""
    delete_unpacked_images(data_dir, verbose=verbose)


def dataset_info(
    data_dir: str | Path,
    *,
    endpoint: str = "https://scilibrumodal-v2.object.pscloud.io/",
    check_images: bool = True,
    full_image_scan: bool = False,
) -> dict[str, Any]:
    """
    Return quick dataset statistics. By default does NOT scan all images (too slow).
    """
    data_dir = Path(data_dir)
    dsd = load_scilibrumodal_v2(str(data_dir), images=None, normalize=False)
    train = dsd["train"]
    rows = int(train.num_rows)
    cols = list(train.features.keys())

    info: dict[str, Any] = {
        "data_dir": str(data_dir),
        "rows": rows,
        "columns": cols,
        "s3_endpoint": endpoint,
        "has_archive": (data_dir / "img.tar.zst").exists(),
        "images_dir": str(data_dir / "img"),
        "images_unpacked": (data_dir / "img").exists(),
    }

    if check_images:
        img_dir = data_dir / "img"
        if img_dir.exists():
            if full_image_scan:
                n = 0
                for _ in img_dir.iterdir():
                    n += 1
                info["images_count"] = n
            else:
                # cheap verification: check existence for a few samples
                idxs = [0, rows // 2, rows - 1] if rows >= 3 else list(range(rows))
                ok = 0
                miss = 0
                for i in idxs:
                    r = train[int(i)]
                    p = img_dir / get_image_filename(int(r["source"]), int(r["row_id"]))
                    if p.exists():
                        ok += 1
                    else:
                        miss += 1
                info["images_check_samples"] = {"checked": len(idxs), "ok": ok, "missing": miss}

    return info


def info(data_dir: str | Path, *, full_image_scan: bool = False) -> dict[str, Any]:
    """Alias for dataset_info() with sane defaults."""
    d = dataset_info(data_dir, full_image_scan=full_image_scan)
    print(d)
    return d


def show_sample(
    ds: Dataset,
    *,
    idx: Optional[int] = None,
    show_image: bool = True,
    image_key: str = "image",
    retries: int = 5,
) -> dict[str, Any]:
    """
    Print (and optionally display) one sample.
    """
    # If images are only partially unpacked, random sampling may hit a missing image.
    # Make this robust by retrying on FileNotFoundError.
    last_err: Optional[Exception] = None
    for attempt in range(max(1, int(retries))):
        use_idx = idx
        if use_idx is None:
            use_idx = random.randint(0, max(0, len(ds) - 1))
        try:
            item = ds[int(use_idx)]
            idx = int(use_idx)
            break
        except FileNotFoundError as e:
            last_err = e
            if idx is not None:
                # explicit idx requested: don't randomize away
                raise
            continue
    else:
        raise RuntimeError(f"Failed to sample an item after {retries} retries") from last_err

    print(f"[sample] idx={idx}")
    for k in sorted(item.keys()):
        v = item[k]
        if k == image_key and show_image and v is not None:
            print(f"  - {k}: <image> {getattr(v, 'size', None)} {getattr(v, 'mode', None)}")
        else:
            s = str(v)
            if len(s) > 240:
                s = s[:240] + " ..."
            print(f"  - {k}: {s}")

    if show_image and image_key in item and item[image_key] is not None:
        try:
            from IPython.display import display  # type: ignore
            display(item[image_key])
        except Exception:
            # fall back to PIL.Image.show() (may not work in headless)
            try:
                item[image_key].show()
            except Exception:
                pass

    return item


def scilibrumodal_v2_data(
    *,
    data_dir: Optional[str | Path] = None,
    split: Literal["train"] = "train",
    download: bool = False,
    with_images: bool = False,
    images_mode: Literal["pil", "path"] = "pil",
    images_dir: Optional[str | Path] = None,
    normalize: bool = True,
    fields: Optional[list[str]] = None,
    auto_unpack_images: Optional[bool] = None,
    unpack_force: bool = False,
    verify_images: bool = True,
    verify_images_samples: int = 3,
    verify_images_strategy: Literal["head", "spread"] = "head",
    verbose: bool = True,
) -> Dataset:
    """
    One-liner dataset access.

    Examples:
      ds = scilibrumodal_v2_data(download=True)  # downloads into cache if not present
      ds = scilibrumodal_v2_data(data_dir="./data/scilibrumodal-v2-data")
      ds = scilibrumodal_v2_data(images_mode="path", images_dir="./data/scilibrumodal-v2-data/img")
    """
    data_dir = resolve_data_dir(data_dir)
    if not data_dir.exists():
        if not download:
            raise FileNotFoundError(
                f"Dataset directory not found: {str(data_dir)!r}. "
                f"Pass data_dir=..., or set download=True, or set SCILIBRUMODAL_V2_DATA_DIR."
            )
        ensure_scilibrumodal_v2_local(data_dir, verbose=verbose)

    images = None
    if with_images:
        if images_dir is None:
            images_dir = data_dir / "img"
        images = ImageLoadingConfig(image_root=Path(images_dir), mode=images_mode)
        # Ensure unpacked images exist (optionally auto-unpack)
        if not Path(images_dir).exists():
            if auto_unpack_images is None:
                auto_unpack_images = True
            if auto_unpack_images:
                unpack_images(data_dir, force=unpack_force, verbose=verbose)
            else:
                if verbose:
                    print(f"[need unpack] images_dir not found: {images_dir}")
                    print("[hint] call unpack_images(data_dir) first, or pass auto_unpack_images=True")
                raise FileNotFoundError(f"Unpacked images directory not found: {str(images_dir)!r}")
        if auto_unpack_images is None:
            auto_unpack_images = False

    dsd = load_scilibrumodal_v2(str(data_dir), images=images, normalize=normalize)
    ds = dsd[split]

    if with_images and verify_images:
        img_root = Path(images_dir) if images_dir is not None else (data_dir / "img")
        # Verify using raw rows (no image transform) to avoid opening PIL images during checks.
        raw = load_scilibrumodal_v2(str(data_dir), images=None, normalize=False)[split]
        n = max(1, int(verify_images_samples))
        if verify_images_strategy == "spread":
            idxs = [0, len(raw) // 2, max(0, len(raw) - 1)][:n]
        else:
            idxs = list(range(min(n, len(raw))))
        missing = 0
        for i in idxs:
            r = raw[int(i)]
            fname = get_image_filename(int(r["source"]), int(r["row_id"]))
            if not (img_root / fname).exists():
                missing += 1
        if missing:
            raise RuntimeError(
                f"Image verification failed: {missing}/{len(idxs)} sample images are missing under {img_root}. "
                f"Re-run unpack_images(data_dir) or set verify_images=False."
            )

    if fields is not None:
        keep = set(fields)
        # if with_images, keep image/image_path fields too
        if with_images:
            keep.add("image" if images_mode == "pil" else "image_path")
        # silently ignore unknown keys
        drop = [c for c in ds.column_names if c not in keep]
        if drop:
            ds = ds.remove_columns(drop)
    return ds


def prepare_scilibrumodal_v2(
    *,
    data_dir: Optional[str | Path] = None,
    download: bool = True,
    unpack: bool = True,
    show: bool = True,
    show_idx: Optional[int] = None,
    print_info: bool = True,
    with_images: bool = True,
    images_mode: Literal["pil", "path"] = "pil",
    images_dir: Optional[str | Path] = None,
    normalize: bool = True,
    fields: Optional[list[str]] = None,
    verbose: bool = True,
) -> Dataset:
    """
    One-call "battle ready" setup:
      - ensure files are downloaded (S3) if needed
      - unpack images if needed
      - load dataset with/without images, with optional column filtering
      - print info + show one random sample (optional)
    """
    resolved_dir = resolve_data_dir(data_dir)
    ds = scilibrumodal_v2_data(
        data_dir=resolved_dir,
        download=download,
        with_images=with_images,
        images_mode=images_mode,
        images_dir=images_dir,
        normalize=normalize,
        fields=fields,
        auto_unpack_images=unpack if with_images else False,
        verbose=verbose,
    )
    if print_info:
        print(dataset_info(resolved_dir))
    if show:
        show_sample(ds, idx=show_idx, show_image=with_images and images_mode == "pil")
    return ds


