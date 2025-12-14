from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def _require_torch():
    try:
        import torch  # type: ignore
        return torch
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "torch is required for loader.torch_collate. Install torch, or use ImageLoadingConfig(mode='path') "
            "and implement a custom collate."
        ) from e


def pil_to_chw_tensor(img: Any, *, grayscale: bool = True):
    """
    Convert a PIL.Image to torch Tensor:
      - grayscale=True  -> float32 tensor [1, H, W] scaled to [0, 1]
      - grayscale=False -> float32 tensor [3, H, W] scaled to [0, 1]
    """
    torch = _require_torch()
    import numpy as np  # type: ignore

    arr = np.array(img)
    if arr.ndim == 2:
        # H, W
        t = torch.from_numpy(arr)[None, :, :]
    else:
        # H, W, C
        t = torch.from_numpy(arr).permute(2, 0, 1)

    t = t.to(dtype=torch.float32) / 255.0
    if grayscale and t.shape[0] != 1:
        # naive RGB -> grayscale; keep it simple and deterministic
        t = (0.2989 * t[0] + 0.5870 * t[1] + 0.1140 * t[2])[None, :, :]
    return t


def pad_images_to_max_width(
    images_chw: List[Any],
    *,
    pad_value: float = 0.0,
) -> Tuple[Any, Any]:
    """
    Pad a list of image tensors [C,H,W] to [B,C,H,maxW], returning (batch, widths).
    Assumes all images have the same height (scilibrumodal v2 uses H=64).
    """
    torch = _require_torch()
    widths = torch.tensor([int(t.shape[-1]) for t in images_chw], dtype=torch.int64)
    max_w = int(widths.max().item()) if len(images_chw) else 0
    if max_w == 0:
        raise ValueError("No images to pad.")

    c = int(images_chw[0].shape[0])
    h = int(images_chw[0].shape[1])

    out = torch.full((len(images_chw), c, h, max_w), float(pad_value), dtype=images_chw[0].dtype)
    for i, t in enumerate(images_chw):
        w = int(t.shape[-1])
        out[i, :, :, :w] = t
    return out, widths


def collate_scilibrumodal_batch(
    batch: List[Dict[str, Any]],
    *,
    image_key: str = "image",
    pad_value: float = 0.0,
) -> Dict[str, Any]:
    """
    Torch-friendly collate for batches produced by scilibrumodal v2 loader with ImageLoadingConfig(mode='pil').

    Output:
      - images: float32 [B,1,64,maxW]
      - image_widths: int64 [B]
      - plus pass-through lists for all non-image keys
    """
    torch = _require_torch()

    out: Dict[str, Any] = {}
    # gather non-image fields
    keys = set().union(*[b.keys() for b in batch])
    keys.discard(image_key)

    for k in sorted(keys):
        out[k] = [b.get(k) for b in batch]

    imgs = [b[image_key] for b in batch]
    imgs_t = [pil_to_chw_tensor(im, grayscale=True) for im in imgs]
    images, widths = pad_images_to_max_width(imgs_t, pad_value=pad_value)
    out["images"] = images
    out["image_widths"] = widths
    return out


