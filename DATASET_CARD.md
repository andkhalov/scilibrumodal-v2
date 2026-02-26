# scilibrumodal (v2) — Dataset Card

## Motivation

The scilibrumodal (v2) is designed for research on multilingual, multimodal and formal/informal alignment in mathematical knowledge representation. It supports tasks such as cross-lingual retrieval (RU/EN), cross-modal retrieval (image-text), informal-to-formal mapping, and formula-conditioned retrieval.

## Composition

- **Size:** 972,711 rows
- **Unit of data:** a statement-level sample containing informal (RU/EN), formal representation, formula markup, source, ID, and keywords.
- **Splits:** train (v2)

## Columns

- `informal_statement_en`: Natural language statement in English.
- `informal_statement_ru`: Natural language statement in Russian.
- `formal_statement`: Formal statement text (formal language / proof assistant representation).
- `formula_md`: Formula markup (Markdown/LaTeX text).
- `formula_md_illustration`: Optional formula markup (fallback option).
- `keywords_en`, `keywords_ru`: Keywords aligned with the statements.
- `source` (integer; `0 = herald_statements`, `1 = atlas_statements`, `2 = mathlib_statements`)
- `row_id` (integer; used to reconstruct image filename)

## Collection process

The dataset was constructed from structured metadata and statement-level sources. Formula images were rendered offline and shipped as a separate archive (`img.tar.zst`) next to the HF tables.

Upstream research/codebase used during preparation:
`https://github.com/frenzymath/herald_translator`
`https://github.com/opennetworkinglab/atlas`
`https://github.com/leanprover-community/mathlib4`

## Intended use

- Multimodal / multilingual retrieval baselines
- Formalization assistance (informal → formal)
- Keyword and formula-conditioned indexing

## Limitations

- Some fields may be missing/empty depending on upstream metadata coverage.

## Hosting

The dataset files are hosted in S3-compatible object storage:
`https://scilibrumodal-v2.object.pscloud.io/`
