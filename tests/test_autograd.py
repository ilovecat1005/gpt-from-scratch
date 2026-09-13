# test_autograd.py — 數值梯度檢查：每個運算的解析梯度 vs 有限差分。
# 這組測試是整個專案的地基：通過了，反向傳播的數學才算被證明。

import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensor import Tensor, cross_entropy  # noqa: E402

rng = np.random.default_rng(0)


def numerical_grad(f, x, h=1e-3):
    """中心差分。x 是 ndarray，f 接收 Tensor 回傳純量 Tensor。"""
    x = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x)
    flat = x.reshape(-1)
    gflat = grad.reshape(-1)
    for i in range(flat.size):
        old = flat[i]
        flat[i] = old + h
        fp = f(Tensor(x, dtype=np.float64)).data.item()
        flat[i] = old - h
        fm = f(Tensor(x, dtype=np.float64)).data.item()
        flat[i] = old
        gflat[i] = (fp - fm) / (2 * h)
    return grad


def check_op(name, build, x_data, tol=2e-2):
    x64 = np.asarray(x_data, dtype=np.float64)
    probe = build(Tensor(x64.copy(), dtype=np.float64))
    w = rng.normal(size=probe.data.shape)  # 固定權重把輸出壓成純量，檢查的方向也更豐富

    def scalar(t):
        return (build(t) * Tensor(w)).sum()

    x = Tensor(x64.copy(), dtype=np.float64)
    scalar(x).backward()
    num = numerical_grad(scalar, x64)
    analytic = x.grad
    if analytic is None:
        analytic = np.zeros_like(x64)
    denom = max(1e-8, np.abs(num).max())
    rel = np.abs(analytic - num).max() / denom
    assert rel < tol, f"{name}: max rel err {rel:.4f}\n analytic={analytic.ravel()[:6]}\n numeric={num.ravel()[:6]}"
    print(f"✓ {name} (rel err {rel:.2e})")


def test_arithmetic():
    a = rng.normal(size=(4, 3))
    b = rng.normal(size=(4, 3))
    check_op("add", lambda x: (x + Tensor(b.astype(np.float64))) * 3.0, a)
    check_op("mul", lambda x: x * Tensor(np.abs(b.astype(np.float64)) + 0.5), a)
    check_op("sub", lambda x: (x - Tensor(b.astype(np.float64))) * 2.0, a)
    check_op("div", lambda x: x / Tensor(np.abs(b.astype(np.float64)) + 1.0), a)
    # 廣播：列向量加矩陣
    c = rng.normal(size=(1, 3))
    check_op("broadcast add", lambda x: (x + Tensor(c.astype(np.float64))) * 1.5, a)


def test_matmul():
    a = rng.normal(size=(3, 4))
    b = rng.normal(size=(4, 2))
    check_op("matmul 2D", lambda x: (x.matmul(Tensor(b.astype(np.float64)))) * 0.7, a)


def test_shape_ops():
    a = rng.normal(size=(2, 3, 4))
    check_op("reshape+sum", lambda x: (x.reshape(6, 4) * 1.3).sum() * 0.1, a)
    check_op("swapaxes+sum", lambda x: (x.swapaxes(1, 2) ** 2).sum(), a)
    check_op("sum axis keepdims", lambda x: ((x - x.sum(axis=0, keepdims=True)) ** 2).sum(), a)


def test_elementwise():
    a = rng.normal(size=(5, 4)) + 0.1
    check_op("log", lambda x: x.log().sum(), np.abs(a) + 0.5)
    check_op("exp", lambda x: x.exp().sum() * 0.01, a * 0.1)
    check_op("sqrt", lambda x: (x * x).sqrt().sum(), np.abs(a))
    check_op("tanh", lambda x: x.tanh().sum(), a)
    check_op("gelu", lambda x: x.gelu().sum(), a)


def test_softmax():
    a = rng.normal(size=(3, 5)) * 2
    w = rng.normal(size=(3, 5)).astype(np.float64)
    check_op("softmax", lambda x: (x.softmax(axis=-1) * Tensor(w)).sum(), a)


def test_masked_fill():
    a = rng.normal(size=(2, 3))
    mask = np.array([[True, False, False], [False, True, False]])
    check_op("masked_fill", lambda x: (x.masked_fill(mask, -1e9) * 2.0).sum(), a)


def test_gather():
    table = rng.normal(size=(6, 3))
    idx = np.array([[0, 2], [5, 1]])

    def build(t):
        return (t.gather(idx) * Tensor(rng_w)).sum()

    global rng_w
    rng_w = rng.normal(size=(2, 2, 3)).astype(np.float64)
    check_op("gather (embedding)", build, table)


def test_cross_entropy():
    logits = rng.normal(size=(2, 4, 7)) * 1.5
    targets = rng.integers(0, 7, size=(2, 4))

    def build(t):
        return cross_entropy(t, targets)

    x = Tensor(logits.astype(np.float64))
    out = build(x)
    out.backward()
    num = numerical_grad(build, logits, h=1e-4)
    rel = np.abs(x.grad - num).max() / max(1e-8, np.abs(num).max())
    assert rel < 2e-2, f"cross_entropy: rel err {rel:.4f}"
    print(f"✓ cross_entropy (rel err {rel:.2e})")


def test_layernorm_end_to_end():
    # LayerNorm 是組合運算，整條鏈的梯度也要對
    a = rng.normal(size=(2, 5, 8))

    def build(t):
        mean = t.sum(axis=-1, keepdims=True) * (1.0 / t.shape[-1])
        u = t - mean
        var = (u * u).sum(axis=-1, keepdims=True) * (1.0 / t.shape[-1])
        return (u * (var + 1e-5).sqrt()) * 0.31 + 0.07

    check_op("layernorm composite", build, a, tol=3e-2)


if __name__ == "__main__":
    test_arithmetic()
    test_matmul()
    test_shape_ops()
    test_elementwise()
    test_softmax()
    test_masked_fill()
    test_gather()
    test_cross_entropy()
    test_layernorm_end_to_end()
    print("\nAll gradient checks passed")
