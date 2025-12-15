from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


def _require_torch():
    try:
        import torch  # type: ignore
        return torch
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "torch is required for scilibrumodal_v2_data collators. Install torch for your platform: "
            "https://pytorch.org/get-started/locally/"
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
        t = torch.from_numpy(arr)[None, :, :]
    else:
        t = torch.from_numpy(arr).permute(2, 0, 1)

    t = t.to(dtype=torch.float32) / 255.0
    if grayscale and t.shape[0] != 1:
        t = (0.2989 * t[0] + 0.5870 * t[1] + 0.1140 * t[2])[None, :, :]
    return t


def pad_images_to_max_width(images_chw: List[Any], *, pad_value: float = 0.0):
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


@dataclass
class FlomCollator:
    """
    Minimal training collator:
      - tokenizes a chosen `text_field`
      - optionally tokenizes a chosen `label_field` into `labels`
      - if `image` field is present (PIL), pads images to max width and outputs:
          - images: float32 [B,1,64,maxW]
          - image_widths: int64 [B]

    This is intentionally flexible so you can map your own fields.
    """

    tokenizer: Any
    max_length: int
    text_field: str = "informal_statement_ru"
    label_field: Optional[str] = "formula_md"
    image_field: str = "image"
    pad_value: float = 0.0

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        torch = _require_torch()

        texts = [str(b.get(self.text_field, "")) for b in batch]
        tok = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=int(self.max_length),
            return_tensors="pt",
        )

        out: Dict[str, Any] = dict(tok)

        if self.label_field is not None:
            labels_text = [str(b.get(self.label_field, "")) for b in batch]
            lab = self.tokenizer(
                labels_text,
                padding=True,
                truncation=True,
                max_length=int(self.max_length),
                return_tensors="pt",
            )
            out["labels"] = lab["input_ids"]

        # Pass-through for commonly useful metadata
        for k in ["source", "row_id", "informal_statement_en", "informal_statement_ru", "formal_statement", "formula_md"]:
            if any(k in b for b in batch):
                out[k] = [b.get(k) for b in batch]

        # Images (only if present as PIL.Image)
        if all(self.image_field in b and b[self.image_field] is not None for b in batch):
            imgs = [b[self.image_field] for b in batch]
            imgs_t = [pil_to_chw_tensor(im, grayscale=True) for im in imgs]
            images, widths = pad_images_to_max_width(imgs_t, pad_value=float(self.pad_value))
            out["images"] = images
            out["image_widths"] = widths
        else:
            # Keep compatibility if user uses mode="path"
            if any("image_path" in b for b in batch):
                out["image_path"] = [b.get("image_path") for b in batch]

        # Ensure tensors are torch.Tensor (some tokenizers may return other tensor types)
        for k, v in list(out.items()):
            if k in {"input_ids", "attention_mask", "token_type_ids", "labels"} and not isinstance(v, torch.Tensor):
                out[k] = torch.as_tensor(v)

        return out


