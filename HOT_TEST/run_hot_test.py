from __future__ import annotations

import os
from pathlib import Path


class DummyTokenizer:
    """
    Tiny offline tokenizer for HOT_TEST (no transformers / no network).
    Implements HF-like call interface.
    """

    def __init__(self):
        self.vocab = {"[PAD]": 0, "[UNK]": 1}

    def _encode(self, text: str):
        ids = []
        for w in text.strip().split():
            if w not in self.vocab:
                self.vocab[w] = len(self.vocab)
            ids.append(self.vocab[w])
        return ids

    def __call__(self, texts, *, padding, truncation, max_length, return_tensors):
        import torch

        enc = []
        for t in texts:
            ids = self._encode(str(t))
            if truncation:
                ids = ids[: int(max_length)]
            enc.append(ids)

        max_len = max((len(x) for x in enc), default=0)
        if padding:
            max_len = max_len if max_len > 0 else 1
        input_ids = []
        attention_mask = []
        for ids in enc:
            pad = max_len - len(ids)
            input_ids.append(ids + [0] * pad)
            attention_mask.append([1] * len(ids) + [0] * pad)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def main():
    repo_root = Path(__file__).resolve().parents[1]
    data_dir = repo_root / "data" / "scilibrumodal-v2-data"
    os.environ.setdefault("SCILIBRUMODAL_V2_DATA_DIR", str(data_dir))

    from scilibrumodal_v2_data import (
        scilibrumodal_v2_data,
        FlomCollator,
        unpack_images,
        delete_unpacked_images,
        dataset_info,
        show_sample,
        load_scilibrumodal_v2,
        get_image_filename,
        prepare_scilibrumodal_v2,
    )

    print("[stage] info (before unpack)")
    info0 = dataset_info(data_dir, check_images=True)
    print("rows =", info0["rows"], "images_unpacked =", info0["images_unpacked"])

    # For HOT_TEST we extract only images needed for the first few samples
    # so the test is fast and deterministic.
    base = load_scilibrumodal_v2(str(data_dir), images=None, normalize=False)["train"]
    need_idxs = list(range(4))
    need_files = set()
    for i in need_idxs:
        r = base[int(i)]
        need_files.add(get_image_filename(int(r["source"]), int(r["row_id"])))

    unpack_images(data_dir, only_filenames=need_files, force=False, verify=True, verbose=True)

    ds = prepare_scilibrumodal_v2(
        data_dir=data_dir,
        download=False,
        unpack=False,  # we already extracted needed files above
        show=False,
        print_info=False,
        with_images=True,
        images_mode="pil",
        fields=["informal_statement_ru", "formula_md", "source", "row_id", "keywords_ru"],
        verbose=True,
    )
    print("[ok] import + dataset load (with images)")
    print("len(train) =", len(ds))
    sample = ds[0]
    print("sample keys =", sorted(sample.keys())[:12], "...")
    show_sample(ds, idx=0, show_image=False)

    tok = DummyTokenizer()
    collator = FlomCollator(tokenizer=tok, max_length=32)

    from torch.utils.data import DataLoader

    dl = DataLoader(ds.select(range(4)), batch_size=4, shuffle=False, collate_fn=collator)
    batch = next(iter(dl))

    print("[ok] torch DataLoader + FlomCollator")
    print("batch keys =", sorted(batch.keys()))
    print("input_ids.shape =", tuple(batch["input_ids"].shape))
    print("labels.shape =", tuple(batch["labels"].shape))
    if "images" in batch:
        print("images.shape =", tuple(batch["images"].shape))
        print("image_widths[:4] =", batch["image_widths"][:4].tolist())

    # Cleanup to keep workspace small (optional)
    delete_unpacked_images(data_dir, verbose=True)


if __name__ == "__main__":
    main()


