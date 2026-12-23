# baseline.py — 用同一個訓練／驗證切分，算 unigram 與 bigram 的驗證 loss。
# 這是模型要打敗的對照組：驗證 loss 低於 bigram，才算學到比「前一個字」更多的東西。
# 用法：python3 baseline.py [--alpha 0.1]

import argparse
import math
from collections import Counter

from corpus import build_vocab, encode, load_poems, split_poems


def ngram_val_loss(train_ids, val_ids, vocab_size, order, alpha):
    """order=1 是 unigram，order=2 是 bigram。add-alpha 平滑。"""
    if order == 1:
        counts = Counter(train_ids.tolist())
        total = len(train_ids)
        denom = total + alpha * vocab_size
        return -sum(math.log((counts.get(i, 0) + alpha) / denom) for i in val_ids.tolist()) / len(val_ids)
    counts = Counter(zip(train_ids[:-1].tolist(), train_ids[1:].tolist()))
    context = Counter(train_ids[:-1].tolist())
    pairs = list(zip(val_ids[:-1].tolist(), val_ids[1:].tolist()))
    return -sum(
        math.log((counts.get(pair, 0) + alpha) / (context.get(pair[0], 0) + alpha * vocab_size))
        for pair in pairs
    ) / len(pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()

    poems = load_poems()
    train_poems, val_poems = split_poems(poems)
    vocab = build_vocab(poems)
    stoi = {c: i for i, c in enumerate(vocab)}
    train_ids = encode(train_poems, stoi)
    val_ids = encode(val_poems, stoi)
    print(f"詩 {len(poems)} 首：訓練 {len(train_poems)} 首（{len(train_ids):,} 字）、"
          f"驗證 {len(val_poems)} 首（{len(val_ids):,} 字），字彙 {len(vocab)}")
    for order, name in ((1, "unigram"), (2, "bigram")):
        loss = ngram_val_loss(train_ids, val_ids, len(vocab), order, args.alpha)
        print(f"{name} 驗證 loss {loss:.4f}（add-{args.alpha} 平滑）")


if __name__ == "__main__":
    main()
