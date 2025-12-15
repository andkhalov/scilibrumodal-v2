from __future__ import annotations

import argparse
import os
from pathlib import Path


class DummyTokenizer:
    """
    Tiny offline tokenizer for smoke tests (no transformers / no network).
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None, help="Dataset dir (default: env/./data/.../cache)")
    ap.add_argument("--fast", action="store_true", help="Extract only the images needed for first 4 samples")
    ap.add_argument("--cleanup", action="store_true", help="Delete img/ after the run")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    data_dir = (
        Path(args.data_dir)
        if args.data_dir is not None
        else Path(os.environ.get("SCILIBRUMODAL_V2_DATA_DIR", repo_root / "data" / "scilibrumodal-v2-data"))
    )
    os.environ.setdefault("SCILIBRUMODAL_V2_DATA_DIR", str(data_dir))

    from scilibrumodal_v2_data import (
        FlomCollator,
        dataset_info,
        delete_unpacked_images,
        get_image_filename,
        load_scilibrumodal_v2,
        prepare_scilibrumodal_v2,
        unpack_images,
    )

    print("[stage] dataset_info")
    print(dataset_info(data_dir))

    if args.fast:
        base = load_scilibrumodal_v2(str(data_dir), images=None, normalize=False)["train"]
        need = set()
        for i in range(4):
            r = base[int(i)]
            need.add(get_image_filename(int(r["source"]), int(r["row_id"])))
        unpack_images(data_dir, only_filenames=need, verify=True, verbose=True)

        ds = prepare_scilibrumodal_v2(
            data_dir=data_dir,
            download=False,
            unpack=False,
            show=True,
            show_idx=0,
            print_info=False,
            with_images=True,
            images_mode="pil",
            fields=["informal_statement_ru", "formula_md", "source", "row_id", "keywords_ru"],
            verbose=True,
        )
    else:
        ds = prepare_scilibrumodal_v2(
            data_dir=data_dir,
            download=True,
            unpack=True,
            show=True,
            print_info=True,
            with_images=True,
            images_mode="pil",
            fields=["informal_statement_ru", "formula_md", "source", "row_id", "keywords_ru"],
            verbose=True,
        )

    tok = DummyTokenizer()
    collator = FlomCollator(tokenizer=tok, max_length=32)

    from torch.utils.data import DataLoader

    dl = DataLoader(ds.select(range(4)), batch_size=4, shuffle=False, collate_fn=collator)
    batch = next(iter(dl))

    print("[ok] DataLoader + FlomCollator")
    print("batch keys =", sorted(batch.keys()))
    print("input_ids.shape =", tuple(batch["input_ids"].shape))
    print("labels.shape =", tuple(batch["labels"].shape))
    print("images.shape =", tuple(batch["images"].shape))
    print("image_widths[:4] =", batch["image_widths"][:4].tolist())

    if args.cleanup:
        delete_unpacked_images(data_dir, verbose=True)


if __name__ == "__main__":
    main()


