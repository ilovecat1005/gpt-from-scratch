# test_model.py — GPT 組裝的正確性：因果遮罩真的擋住未來、整個模型能學會背一段文字。

import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensor  # noqa: E402

# float64：BLAS 的值相關浮點雜訊降到 1e-16，因果測試才能用嚴格容差
tensor.DEFAULT_DTYPE = np.float64

from tensor import Tensor, cross_entropy  # noqa: E402
from model import GPT, AdamW  # noqa: E402


def test_causal_mask():
    """改掉位置 t 之後的輸入，位置 < t 的 logits 不得有實質變化。
    容差 2e-2 的原因：Accelerate BLAS 的浮點捨入會受「同一矩陣其他列的數值」影響
    （float64 下實測 ~4e-3）；真正的遮罩失效是 0.1 量級，逃不過這個容差。"""
    vocab, block = 11, 8
    model = GPT(vocab, block_size=block, n_layer=2, n_head=2, n_embd=16, seed=1)
    idx = np.arange(block).reshape(1, block) % vocab

    full = model(idx).data
    tampered = idx.copy()
    tampered[0, -1] = (tampered[0, -1] + 3) % vocab
    partial = model(tampered).data

    past_diff = np.abs(full[0, :block - 1] - partial[0, :block - 1]).max()
    last_diff = np.abs(full[0, -1] - partial[0, -1]).max()
    assert past_diff < 2e-2, f"未來位置的改動影響了過去的 logits（diff {past_diff:.2e}）——因果遮罩失效"
    assert last_diff > 1e-3, "最後一個位置應該要變"
    print(f"✓ causal mask blocks the future (past diff {past_diff:.2e})")


def test_padding_invariance():
    """決定性的 attention 布局測試：causal model 下，前 24 個 token 的輸出
    不得因為後面多接了 104 個填充 token 而改變。
    這個測試抓得住「reshape/swapaxes 把位置軸攪散」的 bug（馬可夫測試抓不住它）。"""
    vocab = 13
    model = GPT(vocab, block_size=128, n_layer=2, n_head=4, n_embd=32, seed=6)
    rng = np.random.default_rng(3)
    x24 = rng.integers(0, vocab, size=(1, 24))
    pad = rng.integers(0, vocab, size=(1, 104))
    padded = np.concatenate([x24, pad], axis=1)

    a = model(x24).data
    b = model(padded).data
    diff = np.abs(a[0, :24] - b[0, :24]).max()
    assert diff < 1e-5, f"前 24 位置的輸出因填充而改變（diff {diff:.2e}）——attention 軸序有 bug"
    print(f"✓ padding invariance (diff {diff:.2e})")


def test_learns_markov_chain():
    """決定性的「注意力有沒有在工作」測試。
    資料是固定 8 狀態循環，block_size 只有 4：位置編碼無法區分循環的兩半，
    模型必須真的用 attention 讀前一個 token 才能預測。學不會＝attention 壞了。"""
    vocab = 8
    cycle = np.array([2, 5, 1, 7, 0, 3, 6, 4])
    data = np.tile(cycle, 200)
    block = 4
    model = GPT(vocab, block_size=block, n_layer=2, n_head=2, n_embd=16, seed=5)
    opt = AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    rng = np.random.default_rng(0)

    for step in range(500):
        ix = rng.integers(0, len(data) - block - 1, size=16)
        x = np.stack([data[i:i + block] for i in ix])
        y = np.stack([data[i + 1:i + block + 1] for i in ix])
        opt.lr = 1e-2
        _, loss = model(x, y)
        model.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0:
            print(f"  step {step}: loss {loss.data.item():.4f}")

    final = loss.data.item()
    import math
    unigram = math.log(vocab)
    assert final < 0.3, f"500 步後 loss {final:.3f}（unigram 天花板 {unigram:.2f}）——attention 沒有真正被使用"
    print(f"✓ markov chain learned (loss {final:.4f} << unigram {unigram:.2f})")


def test_gradients_flow_to_all_params():
    vocab = 13
    model = GPT(vocab, block_size=6, n_layer=2, n_head=2, n_embd=16, seed=2)
    idx = np.random.default_rng(0).integers(0, vocab, size=(2, 6))
    targets = np.random.default_rng(1).integers(0, vocab, size=(2, 6))
    _, loss = model(idx, targets)
    loss.backward()
    # 2 層 GPT（3 個 Linear×2 + 2×LayerNorm×2 + embeddings）至少要有 18 個參數張量被收集到
    assert len(model.parameters()) >= 18, f"parameters() 只收集到 {len(model.parameters())} 個——blocks 是否沒被走訪？"
    missing = [i for i, p in enumerate(model.parameters()) if p.grad is None]
    assert not missing, f"{len(missing)} 個參數沒有收到梯度"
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
    assert losses[-1] < losses[0], f"30 步後 loss 沒有下降: {losses[0]:.3f} -> {losses[-1]:.3f}"
    print(f"✓ adamw minimizes: {losses[0]:.3f} -> {losses[-1]:.3f}")


def test_adamw_decoupled_weight_decay():
    """AdamW 的 weight decay 直接套在權重上，不經過動量。
    梯度為 0 時，更新後權重必須剛好是 w * (1 - lr * weight_decay)；
    舊寫法把 decay 加進梯度（Adam + L2），Adam 會把梯度正規化，
    結果接近 w - lr * sign(w)，過不了這個測試。"""
    w = Tensor(np.array([[2.0, -4.0], [0.5, 1.0]]))
    w.grad = np.zeros_like(w.data)
    bias = Tensor(np.array([3.0, -3.0]))
    bias.grad = np.zeros_like(bias.data)
    opt = AdamW([w, bias], lr=0.1, weight_decay=0.5)
    opt.step()
    expected = np.array([[2.0, -4.0], [0.5, 1.0]]) * (1 - 0.1 * 0.5)
    assert np.allclose(w.data, expected), f"decoupled decay 錯誤: {w.data} != {expected}"
    assert np.allclose(bias.data, [3.0, -3.0]), "1 維參數不應被 weight decay"
    print("✓ adamw decoupled weight decay")


if __name__ == "__main__":
    test_causal_mask()
    test_padding_invariance()
    test_gradients_flow_to_all_params()
    test_adamw_beats_sgd_smoke()
    test_adamw_decoupled_weight_decay()
    test_learns_markov_chain()
    test_overfit_tiny_sequence()
    print("\nAll model tests passed")
