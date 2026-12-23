# train.py — 在唐詩語料上從零訓練 GPT。純 numpy，CPU 就跑得動。
# 以整首詩切 90% 訓練／10% 驗證（固定種子，見 corpus.py），每 200 步記錄
# 訓練與驗證 loss 到 runs/<名稱>.csv，最後存驗證 loss 最低的權重。
# 用法：python3 train.py [--steps 3000] [--n-embd 128] [--n-layer 3] [--batch 32]
#       [--run-name display] [--optimizer adamw|adam-l2] [--save-snapshots]

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from checkpoint import save_checkpoint, save_weights
from corpus import build_vocab, encode, load_poems, split_poems
from model import GPT, AdamW

ROOT = Path(__file__).resolve().parent


class AdamL2(AdamW):
    """舊寫法對照組：weight decay 加進梯度（Adam + L2），只供對照實驗。"""

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay and p.data.ndim >= 2:
                g = g + self.weight_decay * p.data
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            m_hat = self.m[i] / (1 - b1 ** self.t)
            v_hat = self.v[i] / (1 - b2 ** self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def eval_loss(model, ids, block, batch, batches, seed=999):
    """固定種子抽固定批次，評估數字可重現。"""
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(batches):
        ix = rng.integers(0, len(ids) - block - 1, size=batch)
        x = np.stack([ids[i:i + block] for i in ix])
        y = np.stack([ids[i + 1:i + block + 1] for i in ix])
        _, loss = model(x, y)
        losses.append(loss.data.item())
    return float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--block", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--n-layer", type=int, default=3)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--run-name", default="train")
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--optimizer", choices=("adamw", "adam-l2"), default="adamw")
    parser.add_argument("--out", default=str(ROOT / "ckpt"))
    parser.add_argument("--save-snapshots", action="store_true",
                        help="另外存第 0 步與中段權重，供網頁訓練前後對照")
    args = parser.parse_args()

    poems = load_poems()
    train_poems, val_poems = split_poems(poems)
    vocab = build_vocab(poems)
    stoi = {c: i for i, c in enumerate(vocab)}
    train_ids = encode(train_poems, stoi)
    val_ids = encode(val_poems, stoi)
    print(f"語料 {len(poems)} 首：訓練 {len(train_poems)} 首（{len(train_ids):,} 字）、"
          f"驗證 {len(val_poems)} 首（{len(val_ids):,} 字），字彙 {len(vocab)}", flush=True)

    rng = np.random.default_rng(args.seed)
    model = GPT(len(vocab), block_size=args.block, n_layer=args.n_layer,
                n_head=args.n_head, n_embd=args.n_embd, seed=args.seed)
    print(f"參數量 {model.num_params():,}，優化器 {args.optimizer}", flush=True)

    out = Path(args.out)
    if args.save_snapshots:
        save_weights(out / "snapshots" / "step0.npz", model)

    opt_cls = AdamW if args.optimizer == "adamw" else AdamL2
    opt = opt_cls(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def get_batch():
        ix = rng.integers(0, len(train_ids) - args.block - 1, size=args.batch)
        x = np.stack([train_ids[i:i + args.block] for i in ix])
        y = np.stack([train_ids[i + 1:i + args.block + 1] for i in ix])
        return x, y

    runs_dir = ROOT / "runs"
    runs_dir.mkdir(exist_ok=True)
    csv_path = runs_dir / f"{args.run_name}.csv"
    rows = []
    best_val = float("inf")
    best_step = -1
    best_params = None
    mid_step = args.steps // 2
    t0 = time.time()

    def record(step):
        nonlocal best_val, best_step, best_params
        train_loss = eval_loss(model, train_ids, args.block, args.batch, args.eval_batches)
        val_loss = eval_loss(model, val_ids, args.block, args.batch, args.eval_batches)
        rows.append({"step": step, "train_loss": round(train_loss, 4),
                     "val_loss": round(val_loss, 4), "lr": opt.lr,
                     "elapsed_s": round(time.time() - t0, 1)})
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if val_loss < best_val:
            best_val, best_step = val_loss, step
            best_params = [p.data.copy() for p in model.parameters()]
        print(f"step {step:5d}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"best val {best_val:.4f}@{best_step}  {time.time() - t0:.0f}s", flush=True)

    record(0)
    for step in range(1, args.steps + 1):
        opt.cosine_lr(args.lr, warmup=args.warmup, total=args.steps, step=step - 1)
        x, y = get_batch()
        _, loss = model(x, y)
        model.zero_grad()
        loss.backward()
        opt.step()
        if args.save_snapshots and step == mid_step:
            save_weights(out / "snapshots" / f"step{mid_step}.npz", model)
        if step % args.eval_every == 0 or step == args.steps:
            record(step)

    # 存驗證 loss 最低的權重，不是最後一步
    for p, data in zip(model.parameters(), best_params):
        p.data = data
    meta = {"best_step": best_step, "best_val_loss": round(best_val, 4),
            "steps": args.steps, "seed": args.seed, "optimizer": args.optimizer,
            "run_name": args.run_name}
    save_checkpoint(out, model, vocab, meta)
    print(f"訓練完成，共 {(time.time() - t0) / 60:.1f} 分鐘；"
          f"最佳驗證 loss {best_val:.4f}（第 {best_step} 步）")
    print(f"記錄 {csv_path}，checkpoint {out / 'checkpoint.npz'} + config.json")


if __name__ == "__main__":
    main()
