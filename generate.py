# generate.py — 載入 checkpoint，讓模型寫詩。
# 用法：python3 generate.py [--prompt 《靜夜思》] [--chars 220] [--temperature 0.8] [--top-k 40]

import argparse
import pickle
from pathlib import Path

import numpy as np

from model import GPT

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="，", help="開頭文字（預設以逗號起頭，貼近詩句節奏）")
    parser.add_argument("--chars", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--ckpt", default=str(ROOT / "ckpt" / "checkpoint.pkl"))
    args = parser.parse_args()

    with open(args.ckpt, "rb") as f:
        ckpt = pickle.load(f)
    model = GPT(**ckpt["config"])
    itos = ckpt["vocab"]
    stoi = {c: i for i, c in enumerate(itos)}
    for p, data in zip(model.parameters(), ckpt["params"]):
        p.data = data

    rng = np.random.default_rng(args.seed)
    idx = np.array([[stoi.get(c, 0) for c in args.prompt]], dtype=np.int64)

    out = []
    model_input = idx
    for _ in range(args.chars):
        logits = model(model_input[:, -model.block_size:])
        logits = (logits[0, -1] / args.temperature).data
        if args.top_k:
            kth = np.sort(logits)[-args.top_k]
            logits[logits < kth] = -np.inf
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        nxt = int(rng.choice(len(probs), p=probs))
        out.append(itos[nxt])
        model_input = np.concatenate([model_input, [[nxt]]], axis=1)

    print(args.prompt + "".join(out))


if __name__ == "__main__":
    main()
