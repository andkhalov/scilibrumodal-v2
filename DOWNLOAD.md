# Download instructions

The dataset is hosted in public S3-compatible object storage:

`https://scilibrumodal-v2.object.pscloud.io/`

The recommended download method is **rclone**.

## Option A — rclone (recommended)

### Install rclone
- macOS (Homebrew): `brew install rclone`
- Linux: follow `rclone.org/install`

### Download (sync) the dataset folder

```bash
mkdir -p data

rclone sync \
  --http-url https://scilibrumodal-v2.object.pscloud.io \
  :http: \
  ./data/scilibrumodal-v2-data \
  --progress
```

This mirrors the remote dataset directory locally.

### Expected files after download

```
dataset_dict.json
img.tar.zst
train/data-00000-of-00003.arrow
train/data-00001-of-00003.arrow
train/data-00002-of-00003.arrow
train/dataset_info.json
train/state.json
```

## Option B — direct HTTP download (advanced)

If you need a single file download workflow, you can fetch individual files via `curl/wget`.
However, because the dataset is a directory export (multiple files), rclone is strongly preferred.

### Verify the download (optional but recommended)

Verify with the checksums shipped in this repository:

```bash
# Linux (coreutils):
(cd ./data/scilibrumodal-v2-data && sha256sum -c ../../checksums.sha256)

# macOS:
(cd ./data/scilibrumodal-v2-data && shasum -a 256 -c ../../checksums.sha256)
```

Alternatively, use the validation script:

```bash
python loader/validate_sample.py --path ./data/scilibrumodal-v2-data

# With extracted images (optional):
python loader/validate_sample.py \
  --path ./data/scilibrumodal-v2-data \
  --image-root ./data/scilibrumodal-v2-data/img \
  --image-mode pil
```

## Extract formula images (PNG)

Images are stored as a single archive `img.tar.zst`. After download, extract it once:

```bash
mkdir -p ./data/scilibrumodal-v2-data/img

# Requires: zstd, tar
zstd -dc ./data/scilibrumodal-v2-data/img.tar.zst | tar -xf - -C ./data/scilibrumodal-v2-data/img
```

After extraction, you can enable image loading in the Python loader (see `loader/load_scilibrumodal.py`).