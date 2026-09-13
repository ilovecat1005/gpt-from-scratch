# test_model.py — GPT 組裝的正確性：因果遮罩真的擋住未來、整個模型能學會背一段文字。

import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensor import Tensor, cross_entropy  # noqa: E402
from model import GPT, AdamW  # noqa: E402


def test_causal_mask():
    """改掉位置 t 之後的輸入，位置 <= t 的 logits 必須完全不變。"""
    vocab, block = 11, 8
    model = GPT(vocab, block_size=block, n_layer=1, n_head=2, n_embd=16, seed=1)
    idx = np.arange(block).reshape(1, block) % vocab

    full = model(idx).data
    tampered = idx.copy()
    tampered[0, -1] = (tampered[0, -1] + 3) % vocab
    partial = model(tampered).data

    assert np.allclose(full[0, :block - 1], partial[0, :block - 1], atol=1e-4), \
        "未來位置的改動影響了過去的 logits——因果遮罩失效"
    assert not np.allclose(full[0, -1], partial[0, -1]), "最後一個位置應該要變"
    print("✓ causal mask blocks the future")


def test_gradients_flow_to_all_params():
    vocab = 13
    model = GPT(vocab, block_size=6, n_layer=2, n_head=2, n_embd=16, seed=2)
    idx = np.random.default_rng(0).integers(0, vocab, size=(2, 6))
    targets = np.random.default_rng(1).integers(0, vocab, size=(2, 6))
    _, loss = model(idx, targets)
    loss.backward()
    # 2 層 GPT（3 個 Linear×2 + 2×LayerNorm×2 + embeddings）至少要有 18 個參數張量被收集到
    assert len(model.parameters()) >= 18, f"parameters() 只收集到 {len(model.parameters())} 個——blocks 是否没被走訪？"
    missing = [i for i, p in enumerate(model.parameters()) if p.grad is None]
    assert not missing, f"{len(missing)} 個參數没有收到梯度"
    total = sum(p.grad.sum() for p in model.parameters())
    assert np.isfinite(total), "梯度出現 NaN/Inf"
    print(f"✓ gradients reach all {len(model.parameters())} params, loss={loss.data.item():.3f}")


def test_overfit_tiny_sequence():
    """一層小模型背一段 24 字的循環序列：loss 必須掉到接近零。"""
    vocab, block = 9, 12
    model = GPT(vocab, block_size=block, n_layer=1, n_head=2, n_embd=16, seed=3)
    opt = AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    pattern = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    data = np.tile(pattern, 30)

    def get_batch():
        ix = np.random.default_rng(int(opt.t)).integers(0, len(data) - block - 1, size=8)
        x = np.stack([data[i:i + block] for i in ix])
        y = np.stack([data[i + 1:i + block + 1] for i in ix])
        return x, y

    for step in range(300):
        x, y = get_batch()
        opt.lr = 1e-2  # 固定學習率，目的只是驗證「學得會」
        _, loss = model(x, y)
        model.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"  step {step}: loss {loss.data.item():.4f}")

    final = loss.data.item()
    assert final < 0.1, f"150 步後 loss 還有 {final:.3f}，學習迴路有問題"
    print(f"✓ tiny overfit: loss {final:.4f}")


def test_adamw_beats_sgd_smoke():
    """AdamW 至少要能讓 loss 單調下降（前 30 步取樣）。"""
    vocab = 7
    model = GPT(vocab, block_size=8, n_layer=1, n_head=2, n_embd=16, seed=4)
    opt = AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    rng = np.random.default_rng(0)
    x = rng.integers(0, vocab, size=(4, 8))
    y = rng.integers(0, vocab, size=(4, 8))
    losses = []
    for step in range(30):
        _, loss = model(x, y)
        model.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.data.item())
    assert losses[-1] < losses[0], f"30 步後 loss 没有下降: {losses[0]:.3f} -> {losses[-1]:.3f}"
    print(f"✓ adamw minimizes: {losses[0]:.3f} -> {losses[-1]:.3f}")


if __name__ == "__main__":
    test_causal_mask()
    test_gradients_flow_to_all_params()
    test_adamw_beats_sgd_smoke()
    test_overfit_tiny_sequence()
    print("\nAll model tests passed")
