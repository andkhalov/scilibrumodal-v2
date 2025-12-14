#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${1:-./data/scilibrumodal-v2-data}"
ARCHIVE="${DATA_DIR}/img.tar.zst"
OUT_DIR="${DATA_DIR}/img"

if [[ ! -f "${ARCHIVE}" ]]; then
  echo "Archive not found: ${ARCHIVE}" >&2
  echo "Download the dataset first (see DOWNLOAD.md)." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

if ! command -v zstd >/dev/null 2>&1; then
  echo "zstd not found. Please install zstd (macOS: brew install zstd; Debian/Ubuntu: sudo apt-get install -y zstd)" >&2
  exit 1
fi

echo "Extracting ${ARCHIVE} -> ${OUT_DIR}"
zstd -dc "${ARCHIVE}" | tar -xf - -C "${OUT_DIR}"
echo "Done."


