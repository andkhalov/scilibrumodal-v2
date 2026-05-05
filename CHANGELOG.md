# Changelog

## v2.0.0 — 2026-05-05

First fully co-authored public release with complete metadata for archival deposit.

- Added `CITATION.cff` with full author list (Khalov, Ataeva, Tuchkova) and ORCIDs.
- Added `.zenodo.json` for automated Zenodo metadata on release.
- License clarified as CC BY 4.0.
- Versioned schema: dataset locked to the five-modality structure (English text, Russian text, Lean 4 code, LaTeX notation, formula images), ~972K objects.
- No data-content changes vs the v1.1.0 corpus snapshot.

## v1.1.0 — 2026-02-26
- Added Mathlib source (`source = 2`, mathlib_statements).
- Dataset extended to 972,711 rows (3 sources, 3 shards).
- Re-rendered formula images for all sources.
- Updated S3 storage to 3-shard Arrow layout.

## v1.0.0 — 2025-12-14
- Initial release.
- Text and PNG formula images export.
- Train split.
- 789,863 rows.
