"""
Step 4: generate text from a trained checkpoint.

Run:
    python sample.py
    python sample.py --prompt "ROMEO:" --tokens 800 --temperature 0.8 --top_k 40
"""

import argparse
import os

import torch

from model import GPT, GPTConfig

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default=os.path.join(HERE, "out", "ckpt.pt"))
    p.add_argument("--prompt", type=str, default="\n")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    ckpt = torch.load(args.ckpt, map_location=args.device)
    model = GPT(GPTConfig(**ckpt["config"])).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded checkpoint from step {ckpt['iter']} (val loss {ckpt['val_loss']:.4f})\n")

    chars = ckpt["meta"]["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda ids: "".join(chars[i] for i in ids)

    ids = encode(args.prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=args.device)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(decode(out[0].tolist()))


if __name__ == "__main__":
    main()
