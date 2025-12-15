"""
Public API for scilibrumodal (v2).

One-liner usage:
  from scilibrumodal_v2_data import scilibrumodal_v2_data, FlomCollator
  ds = scilibrumodal_v2_data(download=True)  # DatasetDict / Dataset
"""

from .dataset import (
    scilibrumodal_v2_data,
    load_scilibrumodal_v2,
    ImageLoadingConfig,
    get_image_filename,
    SRC_ID2TABLE,
    ScilibrumodalV2Data,
)
from .collate import FlomCollator

__all__ = [
    "scilibrumodal_v2_data",
    "load_scilibrumodal_v2",
    "ImageLoadingConfig",
    "get_image_filename",
    "SRC_ID2TABLE",
    "ScilibrumodalV2Data",
    "FlomCollator",
]


