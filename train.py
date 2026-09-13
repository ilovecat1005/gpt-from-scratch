# train.py — 在唐詩語料上從零訓練 GPT。純 numpy，CPU 就跑得動。
# 用法：python3 train.py [--steps 3000] [--n-embd 128] [--n-layer 3] [--batch 32]

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from model import GPT, AdamW

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--block", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--n-layer", type=int, default=3)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    text = (ROOT / "data" / "poems.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = chars
    ids = np.array([stoi[c] for c in text], dtype=np.int32)
    print(f"語料 {len(ids):,} tokens，字彙 {len(chars)}")

    rng = np.random.default_rng(args.seed)
    model = GPT(len(chars), block_size=args.block, n_layer=args.n_layer,
                n_head=args.n_head, n_embd=args.n_embd, seed=args.seed)
    print(f"參數量 {model.num_params():,}")

    opt = AdamW(model.parameters(), lr=args.lr)

    def get_batch():
        ix = rng.integers(0, len(ids) - args.block - 1, size=args.batch)
        x = np.stack([ids[i:i + args.block] for i in ix])
        y = np.stack([ids[i + 1:i + args.block + 1] for i in ix])
        return x, y

    losses = []
    t0 = time.time()
    for step in range(args.steps):
        opt.cosine_lr(args.lr, warmup=100, total=args.steps, step=step)
        x, y = get_batch()
        _, loss = model(x, y)
        model.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.data.item())
        if step % 100 == 0 or step == args.steps - 1:
            speed = (time.time() - t0) / (step + 1)
            eta = speed * (args.steps - step - 1)
            recent = np.mean(losses[-100:])
            print(f"step {step:5d}  loss {loss.data.item():.4f}  avg100 {recent:.4f}  lr {opt.lr:.2e}  {speed:.2f}s/step  ETA {eta/60:.1f}min", flush=True)

    print(f"訓練完成，共 {(time.time() - t0)/60:.1f} 分鐘，最終 avg100 loss {np.mean(losses[-100:]):.4f}")

    ckpt = {
        "config": model.config,
        "vocab": itos,
        "params": [p.data for p in model.parameters()],
    }
    out = ROOT / "ckpt"
    out.mkdir(exist_ok=True)
    with open(out / "checkpoint.pkl", "wb") as f:
        pickle.dump(ckpt, f)
    print(f"已存 {out / 'checkpoint.pkl'}")


if __name__ == "__main__":
    main()
