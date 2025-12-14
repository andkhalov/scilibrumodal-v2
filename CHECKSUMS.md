# Checksums

This repository includes `checksums.sha256` for verifying the dataset files downloaded into `data/scilibrumodal-v2-data/`.

The dataset is hosted at:
`https://scilibrumodal-v2.object.pscloud.io/`

## Verify

Linux:

```bash
(cd ./data/scilibrumodal-v2-data && sha256sum -c ../../checksums.sha256)
```

macOS:

```bash
(cd ./data/scilibrumodal-v2-data && shasum -a 256 -c ../../checksums.sha256)
```

## What is covered

The checksum file covers:

- HF `datasets` tables and metadata (`dataset_dict.json`, `train/*.arrow`, `train/*.json`)
- Image archive (`img.tar.zst`)


