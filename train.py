"""
Step 3: the training loop.

Run:
    python train.py                       # full config, best on a GPU
    python train.py --preset laptop       # small config, fine on CPU / Apple Silicon
    python train.py --max_iters 3000 --lr 6e-4   # override anything

Every --flag below can be set from the command line.
Checkpoints are saved to out/ckpt.pt whenever validation loss improves.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))

PRESETS = {
    # ~10.7M params. A few minutes per 1k steps on a decent GPU.
    "gpu": dict(batch_size=64, block_size=256, n_layer=6, n_head=6, n_embd=384,
                dropout=0.2, lr=1e-3, max_iters=5000, eval_interval=250),
    # ~0.8M params. Trains on a laptop CPU in roughly 10-20 minutes.
    "laptop": dict(batch_size=32, block_size=128, n_layer=4, n_head=4, n_embd=128,
                   dropout=0.1, lr=1e-3, max_iters=3000, eval_interval=250),
}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=PRESETS.keys(), default="gpu")
    # model
    p.add_argument("--n_layer", type=int)
    p.add_argument("--n_head", type=int)
    p.add_argument("--n_embd", type=int)
    p.add_argument("--block_size", type=int)
    p.add_argument("--dropout", type=float)
    # optimisation
    p.add_argument("--batch_size", type=int)
    p.add_argument("--lr", type=float, help="peak learning rate")
    p.add_argument("--max_iters", type=int)
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    # bookkeeping
    p.add_argument("--eval_interval", type=int)
    p.add_argument("--eval_iters", type=int, default=100)
    p.add_argument("--out_dir", type=str, default=os.path.join(HERE, "out"))
    p.add_argument("--device", type=str, default=None, help="cuda | mps | cpu (auto if unset)")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    # fill anything not given on the command line from the preset
    for k, v in PRESETS[args.preset].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    return args


def pick_device(requested):
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"device: {device} | preset: {args.preset}")

    # ---- data -----------------------------------------------------------------
    data_dir = os.path.join(HERE, "data")
    with open(os.path.join(data_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    # memmap = read straight from disk, so even large corpora don't need to fit in RAM
    train_data = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")

    def get_batch(split):
        """
        Sample batch_size random windows of block_size+1 tokens.
        x is the window, y is the same window shifted by one: at every
        position the model's job is to predict y from x[:position+1].
        """
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + args.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + args.block_size].astype(np.int64)) for i in ix])
        return x.to(device), y.to(device)

    # ---- model + optimiser ------------------------------------------------------
    cfg = GPTConfig(vocab_size=meta["vocab_size"], block_size=args.block_size,
                    n_layer=args.n_layer, n_head=args.n_head,
                    n_embd=args.n_embd, dropout=args.dropout)
    model = GPT(cfg).to(device)

    # AdamW with weight decay only on 2D weight matrices; biases and
    # LayerNorm parameters are left alone (standard GPT practice).
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )

    def lr_at(it):
        """Linear warmup, then cosine decay down to 10% of the peak."""
        if it < args.warmup_iters:
            return args.lr * (it + 1) / args.warmup_iters
        progress = (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
        min_lr = args.lr * 0.1
        return min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * progress))

    @torch.no_grad()
    def estimate_loss():
        """Average loss over several batches; a single batch is too noisy."""
        model.eval()   # turns dropout off
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(args.eval_iters)
            for k in range(args.eval_iters):
                x, y = get_batch(split)
                _, loss = model(x, y)
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # Sanity check: an untrained model should be ~uniformly unsure,
    # so its loss should be close to ln(vocab_size).
    print(f"expected initial loss ~ ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.3f}")

    # ---- training loop ------------------------------------------------------------
    best_val = float("inf")
    t0 = time.time()
    for it in range(args.max_iters + 1):
        for g in optimizer.param_groups:
            g["lr"] = lr_at(it)

        if it % args.eval_interval == 0:
            losses = estimate_loss()
            dt = time.time() - t0
            print(f"step {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| lr {lr_at(it):.2e} | {dt:.0f}s")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "config": cfg.__dict__,
                            "meta": meta, "iter": it, "val_loss": best_val},
                           os.path.join(args.out_dir, "ckpt.pt"))
        if it == args.max_iters:
            break

        x, y = get_batch("train")
        _, loss = model(x, y)                 # forward
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                       # backward
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()                      # update

    print(f"done. best val loss {best_val:.4f} -> {os.path.join(args.out_dir, 'ckpt.pt')}")


if __name__ == "__main__":
    main()
