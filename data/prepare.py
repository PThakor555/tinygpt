"""
Step 1: get a text corpus and turn it into integers.

We use a *character-level* tokenizer: every unique character in the text
gets its own integer id. It's the simplest possible tokenizer, which keeps
the focus on the transformer itself. (Swapping to BPE later is one of the
exercises in the README.)

Run:
    python data/prepare.py                      # downloads Tiny Shakespeare
    python data/prepare.py --input my_text.txt  # or use any .txt you like

Writes into data/:
    train.bin, val.bin   uint16 token ids (90% / 10% split)
    meta.json            the vocabulary, needed to encode/decode later
"""

import argparse
import json
import os
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=None,
                        help="path to your own .txt file (default: Tiny Shakespeare)")
    parser.add_argument("--val_frac", type=float, default=0.1)
    args = parser.parse_args()

    # ---- 1. load raw text -------------------------------------------------
    if args.input:
        path = args.input
    else:
        path = os.path.join(HERE, "input.txt")
        if not os.path.exists(path):
            print(f"Downloading Tiny Shakespeare -> {path}")
            urllib.request.urlretrieve(SHAKESPEARE_URL, path)

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"corpus length: {len(text):,} characters")

    # ---- 2. build the vocabulary ------------------------------------------
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}   # string -> int
    print(f"vocab size: {vocab_size}")
    print("vocab:", "".join(chars).replace("\n", "\\n"))

    # ---- 3. encode and split ----------------------------------------------
    ids = np.array([stoi[c] for c in text], dtype=np.uint16)
    n_val = int(len(ids) * args.val_frac)
    train_ids, val_ids = ids[:-n_val], ids[-n_val:]
    print(f"train: {len(train_ids):,} tokens | val: {len(val_ids):,} tokens")

    train_ids.tofile(os.path.join(HERE, "train.bin"))
    val_ids.tofile(os.path.join(HERE, "val.bin"))
    with open(os.path.join(HERE, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"vocab_size": vocab_size, "chars": chars}, f)
    print("wrote train.bin, val.bin, meta.json")


if __name__ == "__main__":
    main()
