# tinygpt

A small GPT language model built from scratch in PyTorch. It's character-level, decoder-only, and has about 300 lines of commented code.
It trains on Tiny Shakespeare by default, or on any `.txt` file you give it.

```
tinygpt/
├── data/prepare.py   # download corpus, build char vocab, write train/val .bin
├── model.py          # attention, MLP, transformer block, GPT, generate()
├── train.py          # training loop: batching, AdamW, warmup+cosine LR, eval, checkpoints
├── sample.py         # load a checkpoint and generate text
└── requirements.txt
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python data/prepare.py                 # or: python data/prepare.py --input my_corpus.txt
python train.py --preset laptop        # CPU / Apple Silicon, ~0.8M params
python train.py                        # GPU preset, ~10.7M params
python sample.py --prompt "ROMEO:" --tokens 500 --temperature 0.8 --top_k 40
```

`train.py` picks `cuda`, then `mps` (Apple Silicon), then `cpu` automatically. Any setting can be overridden on the command line,
e.g. `python train.py --preset laptop --n_layer 6 --max_iters 5000`.

## What to expect

| Run | Hardware | Val loss | Output looks like |
|---|---|---|---|
| step 0 | any | ~4.17 (= ln 65) | random characters |
| laptop preset, 1,500 steps | 2-core CPU, ~8 min | ~1.89 | play-shaped text, speaker names, mostly invented words |
| laptop preset, 3,000 steps | laptop CPU / M-series | ~1.7 | more real words, some grammar |
| gpu preset, 5,000 steps | single GPU | ~1.45–1.5 | convincing fake Shakespeare |

If your starting loss isn't close to `ln(vocab_size)`, something is wrong with initialization or the loss.
If train loss keeps falling while val loss rises, you're overfitting, so add dropout or use a smaller model.

## Suggested reading order

1. **`data/prepare.py`**: how text becomes integers.
2. **`model.py` → `CausalSelfAttention`**: the core. Trace the tensor shapes in the comments with a pen.
3. **`model.py` → `Block` and `GPT.forward`**: residual stream, pre-norm, embeddings, weight tying.
4. **`train.py` → `get_batch`**: why `y` is just `x` shifted by one, and how one sequence gives you T training examples.
5. **`train.py` main loop**: forward → loss → backward → clip → step, with the LR schedule.
6. **`GPT.generate`**: autoregressive sampling, temperature and top-k.

## Exercises (roughly easiest → hardest)

1. **Bigram baseline.** Write a model that's just `nn.Embedding(V, V)`. What loss does it reach? That's how much the transformer is really adding.
2. **Ablations.** Remove the positional embedding. Remove the residual connections. Remove the causal mask. Predict what happens before you run each one, then check.
3. **Fused attention.** Replace the hand-written attention with `F.scaled_dot_product_attention` (the code is in the comment). Check that the loss matches and measure the speedup.
4. **Sinusoidal positions.** Replace the learned `pos_emb` with the fixed sin/cos encodings from *Attention Is All You Need*. Compare val loss.
5. **Visualize attention.** Return the attention weights from one head and plot them as a heatmap for a sample sentence. Some heads learn surprisingly clean patterns.
6. **Your own corpus.** Train on something you care about: song lyrics you own, your notes, code, a public-domain book from Project Gutenberg.
7. **BPE tokens.** Swap the char tokenizer for `tiktoken` (GPT-2 encoding) in `prepare.py`/`sample.py`. Note the vocab size jump and what that does to the embedding table.
8. **KV cache.** `generate()` currently recomputes attention over the whole context every step. Cache keys/values so each new token costs O(T) instead of O(T²).
9. **Modern upgrades.** RoPE instead of learned positions, RMSNorm instead of LayerNorm, SwiGLU instead of GELU MLP. These are the main changes between GPT-2 and LLaMA.
10. **Mixed precision + `torch.compile`.** Add `torch.autocast` (bf16) and `model = torch.compile(model)` on GPU and measure throughput.

## Credits

The structure follows the approach Andrej Karpathy popularized in *nanoGPT* and *"Let's build GPT"*. Watching that video alongside this code is a good way to go deeper.
