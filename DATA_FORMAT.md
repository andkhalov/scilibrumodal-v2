# Data format and schema

## Storage format

The dataset is exported using Hugging Face `datasets` `save_to_disk()` format.
After download, it can be loaded with `datasets.load_from_disk()`.

## Splits

- `train` split is provided for v2.
(If additional splits are released, they will be described in `CHANGELOG.md`.)

## Schema (features)

The dataset has the following columns:

- `informal_statement_en` (string)
- `formal_statement` (string)
- `informal_statement_ru` (string)
- `formula_md` (string)
- `formula_md_illustration` (string)
- `keywords_en` (string or list of strings; see Notes below)
- `keywords_ru` (string or list of strings; see Notes below)
- `source` (int32; `0 = herald_statements`, `1 = atlas_statements`, `2 = mathlib_statements`)
- `row_id` (int64; used to reconstruct the image filename)

### Notes on keywords

Depending on the preprocessing pipeline version, keywords may be stored either as:
- a single delimited string, or
- a list of strings.

The loader normalizes both variants to Python lists when `normalize=True`.

## Images

Formula images are stored **outside** the HF Arrow tables as a single archive:

- `img.tar.zst` (contains PNG files)

The dataset tables do **not** contain an `image` / `img_path` column. Image filenames are reconstructed from `(source, row_id)`:

- `herald_statements_row{row_id}.png` for `source=0`
- `atlas_statements_row{row_id}.png` for `source=1`
- `mathlib_statements_row{row_id}.png` for `source=2`

After extracting `img.tar.zst` into `img/`, the loader can attach images on-the-fly.

## Known limitations (v2)

- Some rows may contain empty keyword fields depending on source metadata availability.

## Recommended usage

- Semantic search / retrieval (informal ↔ formal)
- Multilingual retrieval (RU/EN)
- Formula-conditioned retrieval (via `formula_md`)