# scilibrumodal (v2)

## One-liner usage (Colab / Docker)

Install:

```bash
pip install -U "git+https://github.com/andkhalov/scilibrumodal-v2.git"
```

Fully battle-ready one-call setup (downloads from S3, unpacks images, verifies, prints info, shows a sample):

```python
from scilibrumodal_v2_data import prepare_scilibrumodal_v2
torch_ds = prepare_scilibrumodal_v2(
    data_dir="./data/scilibrumodal-v2-data",  # default (can override to /data in Docker or Drive in Colab)
    download=True,
    unpack=True,
    with_images=True,
    images_mode="pil",
    fields=["informal_statement_ru", "formula_md", "source", "row_id", "keywords_ru"],
)
```

Training-style collator:

```python
from scilibrumodal_v2_data import FlomCollator
collator = FlomCollator(tokenizer=tokenizer, max_length=MAX_LEN)
```

CLI helpers:

```bash
scilibrumodal-v2-unpack-images --data-dir ./data/scilibrumodal-v2-data
scilibrumodal-v2-info --data-dir ./data/scilibrumodal-v2-data
scilibrumodal-v2-show-sample --data-dir ./data/scilibrumodal-v2-data
scilibrumodal-v2-delete-unpacked --data-dir ./data/scilibrumodal-v2-data
```

## Local repo quick start

```bash
pip install -e ".[train]"
python scripts/smoke_test.py --fast --cleanup
```

The **scilibrumodal (v2)** combines mathematical statements, LaTeX formulas, and their rendered PNG representations from three independent sources:

- `Herald Statements` (`source = 0`)
- `Atlas Statements` (`source = 1`)
- `Mathlib Statements` (`source = 2`)

Each sample contains multilingual natural-language descriptions, a formal statement, LaTeX/Markdown formulas, keyword lists, and a reference to an externally stored formula image.

This dataset is intended for training multimodal models capable of processing both mathematical text and formula images.

---

The **scilibrumodal (v2)** is constructed by merging three independent open mathematical corpora:

- **Herald**
  - GitHub: `https://github.com/torchkge/herald`
  - HuggingFace: `https://huggingface.co/datasets/herald`

- **Atlas**
  - GitHub: `https://github.com/opennetworkinglab/atlas`
  - HuggingFace: `https://huggingface.co/datasets/atlas`

- **Mathlib**
  - GitHub: `https://github.com/leanprover-community/mathlib4`
  - HuggingFace: `https://huggingface.co/datasets/mathlib`

Representative methodological papers:
- *Herald: A Large-Scale Benchmark for Formal and Informal Mathematical Reasoning*
- *Atlas: Multilingual Mathematical Text and Equation Dataset for Symbolic–Neural Learning*
- *Mathlib: A Unified Library of Mathematics Formalized*

---

## Dataset Augmentation

The merged corpus is extensively augmented through a controlled LLM-translation and validation pipeline:

- All English textual fields were translated into Russian using a domain-adapted LLM.
- Each sample contains both `formula_md` and `formula_md_illustration`.
- Formula PNG images were rendered using two different engines:  
  - **LaTeX renderer** → serif fonts  
  - **Markdown mathtext renderer** → sans-serif fonts  
  This dual rendering increases typographical diversity and model robustness.
- Keyword fields (`keywords_en`, `keywords_ru`) were added.
- Semantic validation was performed via **back-translation**, followed by cosine similarity scoring using **Sci-Ru-Tiny-3.1 embeddings**.
- Only samples with similarity score ≥ **0.94** were retained.

---

## Formula Image Properties

- All PNG images have a fixed height of **64 px**.
- Width is variable and depends on formula length (matching realistic usage patterns).
- A single consistent font scale is used to emulate practical mathematical rendering behavior.

This augmentation pipeline preserves semantic equivalence while enriching linguistic, structural, and visual variability of mathematical statements, making the dataset suitable for multimodal mathematical reasoning models.


---

## Data Directory Structure

The GitHub repository contains **metadata + loader** only.

Download the dataset into:

data/  
└── scilibrumodal-v2-data  
    │  
    ├── train/  
    │   ├── data-00000-of-00003.arrow
    │   ├── data-00001-of-00003.arrow
    │   ├── data-00002-of-00003.arrow
    │   ├── dataset_info.json  
    │   └── state.json  
    │  
    ├── img.tar.zst  
    └── img/                       # created after extraction (see below)  
        ├── herald_statements_row303253.png  
        ├── atlas_statements_row12177.png  
        └── ...  

    ---

## PNG images archive

All PNG files are shipped as a single archive:

- `data/scilibrumodal-v2-data/img.tar.zst`

Do not open this dir from Windows of MacOS (to many files to manage)

---

## Image filenames follow the format:

`{table}_row{row_id}.png`

*Example:*
`herald_statements_row303253.png`
`atlas_statements_row12177.png`
`mathlib_statements_row5042.png`


---

## Record Format

Each dataset entry contains:

| Field | Type | Description |
|-------|------|-------------|
| `informal_statement_en` | `string` | Informal English description |
| `formal_statement` | `string` | Formal mathematical statement |
| `informal_statement_ru` | `string` | Informal Russian description |
| `formula_md` | `string` | Primary LaTeX/Markdown formula |
| `formula_md_illustration` | `string` | Alternative formula (fallback/option) |
| `keywords_en` | `list[string]` | English keywords |
| `keywords_ru` | `list[string]` | Russian keywords |
| `source` | `int32` | `0 = Herald`, `1 = Atlas`, `2 = Mathlib` |
| `row_id` | `int64` | Row identifier inside the source table |

The dataset does **not** store `img_path`.  
Image paths are reconstructed using `(source, row_id)`.

---

## Reconstructing Image Paths

```python
SRC_ID2TABLE = {
    0: "herald_statements",
    1: "atlas_statements",
    2: "mathlib_statements",
}

def get_image_path(row):
    table = SRC_ID2TABLE[row["source"]]
    fname = f"{table}_row{row['row_id']}.png"
    return os.path.join("data/scilibrumodal-v2-data", "img", fname)
```
---

## Using with_transform for lazy image loading

```python
from datasets import load_from_disk
from PIL import Image
import os

OUT_DIR = "data/scilibrumodal-v2-data"
SRC_ID2TABLE = {0: "herald_statements", 1: "atlas_statements", 2: "mathlib_statements"}

def load_image(row):
    table = SRC_ID2TABLE[row["source"]]
    fname = f"{table}_row{row['row_id']}.png"
    img_path = os.path.join(OUT_DIR, "img", fname)
    return Image.open(img_path).convert("L")

def transform(batch):
    images = []
    for src, rid in zip(batch["source"], batch["row_id"]):
        images.append(load_image({"source": src, "row_id": rid}))
    batch["image"] = images
    return batch

dataset = load_from_disk(OUT_DIR)["train"]
dataset = dataset.with_transform(transform)
```

This adds an `image` field to each batch containing a list of `PIL.Image` objects.

---

## Training-time batching (PyTorch)

Because images are fixed-height (64px) and variable-width, a common approach is to **pad to max width** inside each batch.

This repository provides an optional collate helper:

- `loader/torch_collate.py` → `collate_scilibrumodal_batch(...)` returning:
  - `images`: float32 tensor `[B, 1, 64, maxW]`
  - `image_widths`: int64 tensor `[B]` (original widths before padding)

Dependencies for this helper:

- `pip install -r loader/requirements.txt -r loader/requirements-train.txt`
- Install PyTorch separately (see `loader/requirements-train.txt`)
