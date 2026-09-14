# tensor.py — 從 numpy 開始的自動微分引擎。
# 每個運算紀錄「怎麼把輸出的梯度送回輸入」，backward() 沿拓撲序倒著跑。
# 只實作 GPT 需要的運算；不做的（廣播魔術、稀疏、GPU）就不做。

import numpy as np

# 全域預設 dtype。測試可設成 float64：BLAS 的浮點雜訊會降到 1e-16 量級，
# 讓「因果遮罩」這類需要嚴格數值比較的測試變得可行。
DEFAULT_DTYPE = np.float32


class Tensor:
    def __init__(self, data, dtype=None, _children=(), _op=""):
        self.data = np.asarray(data, dtype=dtype if dtype is not None else DEFAULT_DTYPE)
        self.grad = None
        self._backward = lambda: None
        self._prev = tuple(_children)
        self.dtype = self.data.dtype

    # ---- 工具 ----

    @staticmethod
    def _wrap(other, dtype=None):
        return other if isinstance(other, Tensor) else Tensor(other, dtype=dtype)

    @property
    def shape(self):
        return self.data.shape

    def _accumulate(self, grad):
        if self.grad is None:
            self.grad = grad
        else:
            self.grad = self.grad + grad

    @staticmethod
    def _unbroadcast(grad, shape):
        """把梯度沿廣播的方向加總回原形狀。"""
        if grad.shape == shape:
            return grad
        while grad.ndim > len(shape):
            grad = grad.sum(axis=0)
        for i, s in enumerate(shape):
            if s == 1 and grad.shape[i] != 1:
                grad = grad.sum(axis=i, keepdims=True)
        return grad

    # ---- 算術 ----

    def __add__(self, other):
        other = Tensor._wrap(other, self.dtype)
        out = Tensor(self.data + other.data, dtype=self.dtype, _children=(self, other), _op="+")

        def _backward():
            self._accumulate(Tensor._unbroadcast(out.grad, self.data.shape))
            other._accumulate(Tensor._unbroadcast(out.grad, other.data.shape))
        out._backward = _backward
        return out

    __radd__ = __add__

    def __mul__(self, other):
        other = Tensor._wrap(other, self.dtype)
        out = Tensor(self.data * other.data, dtype=self.dtype, _children=(self, other), _op="*")

        def _backward():
            self._accumulate(Tensor._unbroadcast(out.grad * other.data, self.data.shape))
            other._accumulate(Tensor._unbroadcast(out.grad * self.data, other.data.shape))
        out._backward = _backward
        return out

    __rmul__ = __mul__

    def __neg__(self):
        out = Tensor(-self.data, dtype=self.dtype, _children=(self,), _op="neg")

        def _backward():
            self._accumulate(-out.grad)
        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + (-Tensor._wrap(other, self.dtype))

    def __rsub__(self, other):
        return Tensor._wrap(other, self.dtype) + (-self)

    def __truediv__(self, other):
        other = Tensor._wrap(other, self.dtype)
        out = Tensor(self.data / other.data, dtype=self.dtype, _children=(self, other), _op="/")

        def _backward():
            self._accumulate(Tensor._unbroadcast(out.grad / other.data, self.data.shape))
            other._accumulate(Tensor._unbroadcast(-out.grad * self.data / (other.data ** 2), other.data.shape))
        out._backward = _backward
        return out

    def __pow__(self, power):
        assert isinstance(power, (int, float)), "只支援常數次方"
        out = Tensor(self.data ** power, dtype=self.dtype, _children=(self,), _op=f"**{power}")

        def _backward():
            self._accumulate(out.grad * power * self.data ** (power - 1))
        out._backward = _backward
        return out

    # ---- 形狀 ----

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), dtype=self.dtype, _children=(self,), _op="reshape")

        def _backward():
            self._accumulate(out.grad.reshape(self.data.shape))
        out._backward = _backward
        return out

    def swapaxes(self, a, b):
        out = Tensor(self.data.swapaxes(a, b), dtype=self.dtype, _children=(self,), _op="swapaxes")

        def _backward():
            self._accumulate(out.grad.swapaxes(a, b))
        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), dtype=self.dtype, _children=(self,), _op="sum")

        def _backward():
            grad = out.grad
            if axis is not None and not keepdims:
                axes = axis if isinstance(axis, tuple) else (axis,)
                for a in sorted(a % self.data.ndim for a in axes):
                    grad = np.expand_dims(grad, a)
            elif axis is None and not keepdims:
                grad = np.ones_like(self.data) * out.grad
            self._accumulate(np.broadcast_to(grad, self.data.shape).copy())
        out._backward = _backward
        return out

    # ---- 逐元素函式 ----

    def log(self):
        out = Tensor(np.log(self.data), dtype=self.dtype, _children=(self,), _op="log")

        def _backward():
            self._accumulate(out.grad / self.data)
        out._backward = _backward
        return out

    def exp(self):
        out = Tensor(np.exp(self.data), dtype=self.dtype, _children=(self,), _op="exp")

        def _backward():
            self._accumulate(out.grad * out.data)
        out._backward = _backward
        return out

    def sqrt(self):
        out = Tensor(np.sqrt(self.data), dtype=self.dtype, _children=(self,), _op="sqrt")

        def _backward():
            self._accumulate(out.grad * 0.5 / np.sqrt(self.data))
        out._backward = _backward
        return out

    def tanh(self):
        out = Tensor(np.tanh(self.data), dtype=self.dtype, _children=(self,), _op="tanh")

        def _backward():
            self._accumulate(out.grad * (1.0 - out.data ** 2))
        out._backward = _backward
        return out

    def gelu(self):
        """GELU（tanh 近似版）。"""
        c = np.sqrt(2 / np.pi)
        u = c * (self.data + 0.044715 * self.data ** 3)
        t = np.tanh(u)
        out = Tensor(0.5 * self.data * (1 + t), dtype=self.dtype, _children=(self,), _op="gelu")

        def _backward():
            dt = 1 - t ** 2
            du = c * (1 + 3 * 0.044715 * self.data ** 2)
            self._accumulate(out.grad * 0.5 * (1 + t) + out.grad * 0.5 * self.data * dt * du)
        out._backward = _backward
        return out

    # ---- 神經網路用的複合運算 ----

    def matmul(self, other):
        other = Tensor._wrap(other, self.dtype)
        out = Tensor(self.data @ other.data, dtype=self.dtype, _children=(self, other), _op="@")

        def _backward():
            a, b, g = self.data, other.data, out.grad
            # dA = g @ Bᵀ；當 A 是 2D 而 G 帶批次維，先對批次維加總
            d_a = g @ b.swapaxes(-1, -2)
            while d_a.ndim > a.ndim:
                d_a = d_a.sum(axis=0)
            # dB = Aᵀ @ G；當 B 是 2D 而 A 帶批次維，先對批次維加總
            d_b = a.swapaxes(-1, -2) @ g
            while d_b.ndim > b.ndim:
                d_b = d_b.sum(axis=0)
            self._accumulate(Tensor._unbroadcast(d_a.reshape(a.shape), a.shape))
            other._accumulate(Tensor._unbroadcast(d_b.reshape(b.shape), b.shape))
        out._backward = _backward
        return out

    def softmax(self, axis=-1):
        shifted = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(shifted)
        y = e / e.sum(axis=axis, keepdims=True)
        out = Tensor(y, dtype=self.dtype, _children=(self,), _op="softmax")

        def _backward():
            g = out.grad
            inner = (g * y).sum(axis=axis, keepdims=True)
            self._accumulate(y * (g - inner))
        out._backward = _backward
        return out

    def masked_fill(self, mask, value):
        """mask 為 True 的位置填 value（梯度為零）。"""
        out = Tensor(np.where(mask, value, self.data), dtype=self.dtype, _children=(self,), _op="mask")

        def _backward():
            self._accumulate(np.where(mask, 0.0, out.grad).astype(self.dtype))
        out._backward = _backward
        return out

    def gather(self, indices):
        """embedding 查表：self 形狀 (V, D)，indices 形狀 (…) 整數 → (…, D)。"""
        out = Tensor(self.data[indices], dtype=self.dtype, _children=(self,), _op="gather")

        def _backward():
            grad = np.zeros_like(self.data)
            np.add.at(grad, indices, out.grad)
            self._accumulate(grad)
        out._backward = _backward
        return out

    def __getitem__(self, index):
        out = Tensor(self.data[index], dtype=self.dtype, _children=(self,), _op="getitem")

        def _backward():
            grad = np.zeros_like(self.data)
            np.add.at(grad, index, out.grad)
            self._accumulate(grad)
        out._backward = _backward
        return out

    # ---- 反向傳播 ----

    def backward(self):
        topo, visited = [], set()

        def build(v):
            if id(v) not in visited:
                visited.add(id(v))
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)

        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()

    def zero_grad(self):
        self.grad = None

    def __repr__(self):
        return f"Tensor({self.data.shape}, op={self._op})"


def cross_entropy(logits, targets):
    """logits: (B, T, V) Tensor；targets: 同形狀去掉最後一維的整數陣列。
    回傳純量 Tensor（已除以 B*T），融合 log-softmax 讓數值穩定。"""
    data = logits.data
    B, T, V = data.shape
    flat = data.reshape(B * T, V)
    tgt = targets.reshape(B * T)

    shifted = flat - flat.max(axis=1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    logprobs = shifted - logsumexp
    picked = logprobs[np.arange(B * T), tgt]
    loss_value = -picked.mean()

    out = Tensor(loss_value, dtype=logits.dtype, _children=(logits,), _op="cross_entropy")

    def _backward():
        probs = np.exp(logprobs)
        d = probs
        d[np.arange(B * T), tgt] -= 1.0
        d /= B * T
        logits._accumulate(d.reshape(data.shape).astype(logits.dtype))
    out._backward = _backward
    return out
