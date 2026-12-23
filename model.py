# model.py — 用 tensor.py 組出 GPT：Linear、Embedding、LayerNorm、因果注意力、Block、AdamW。
# 所有參數都是 Tensor；forward 是把運算圖建起來，loss.backward() 之後每個參數的 grad 就填好了。

import numpy as np

from tensor import Tensor, cross_entropy


class Module:
    def parameters(self):
        out = []
        for v in vars(self).values():
            if isinstance(v, Tensor):
                out.append(v)
            elif isinstance(v, Module):
                out.extend(v.parameters())
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Tensor):
                        out.append(item)
                    elif isinstance(item, Module):
                        out.extend(item.parameters())
        return out

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()


class Linear(Module):
    def __init__(self, fan_in, fan_out, rng, scale=0.02, bias=True):
        self.W = Tensor(rng.normal(0, scale, size=(fan_in, fan_out)))
        self.b = Tensor(np.zeros(fan_out)) if bias else None

    def __call__(self, x):
        out = x.matmul(self.W)
        if self.b is not None:
            out = out + self.b
        return out


class Embedding(Module):
    def __init__(self, vocab, dim, rng):
        self.W = Tensor(rng.normal(0, 0.02, size=(vocab, dim)))

    def __call__(self, indices):
        return self.W.gather(indices)


class LayerNorm(Module):
    def __init__(self, dim, eps=1e-5):
        self.g = Tensor(np.ones(dim))
        self.b = Tensor(np.zeros(dim))
        self.eps = eps

    def __call__(self, x):
        # 標準化到最後一軸：均值 0、變異數 1，再套可學習的縮放平移
        mean = x.sum(axis=-1, keepdims=True) * (1.0 / x.shape[-1])
        u = x - mean
        var = (u * u).sum(axis=-1, keepdims=True) * (1.0 / x.shape[-1])
        xhat = u / (var + self.eps).sqrt()
        return xhat * self.g + self.b


class CausalSelfAttention(Module):
    def __init__(self, n_embd, n_head, block_size, rng):
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.dh = n_embd // n_head
        self.qkv = Linear(n_embd, 3 * n_embd, rng, scale=0.02)
        self.proj = Linear(n_embd, n_embd, rng, scale=0.02 / np.sqrt(2 * 12))
        # 因果遮罩：位置 i 看不到 j > i
        self.mask = np.triu(np.ones((block_size, block_size), dtype=bool), k=1)

    def __call__(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_head, self.dh)
        # axis 2 是 q/k/v 選擇軸：[:, :, i] → (B, T, H, Dh)
        # swapaxes(1, 2) → (B, H, T, Dh)，reshape 成 (B*H, T, Dh) 才是正確布局
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = q.swapaxes(1, 2).reshape(B * self.n_head, T, self.dh)  # (B*H, T, Dh)
        k = k.swapaxes(1, 2).reshape(B * self.n_head, T, self.dh)
        v = v.swapaxes(1, 2).reshape(B * self.n_head, T, self.dh)

        scores = q.matmul(k.swapaxes(-1, -2)) * (1.0 / np.sqrt(self.dh))  # (B*H, T, T)
        scores = scores.masked_fill(self.mask[:T, :T], -1e9)
        attn = scores.softmax(axis=-1).matmul(v)  # (B*H, T, Dh)

        attn = attn.reshape(B, self.n_head, T, self.dh).swapaxes(1, 2).reshape(B, T, C)
        return self.proj(attn)


class MLP(Module):
    def __init__(self, n_embd, rng):
        self.fc = Linear(n_embd, 4 * n_embd, rng)
        self.proj = Linear(4 * n_embd, n_embd, rng, scale=0.02 / np.sqrt(2 * 12))

    def __call__(self, x):
        return self.proj(self.fc(x).gelu())


class Block(Module):
    def __init__(self, n_embd, n_head, block_size, rng):
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, rng)
        self.mlp = MLP(n_embd, rng)
        self.ln1 = LayerNorm(n_embd)
        self.ln2 = LayerNorm(n_embd)

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(Module):
    def __init__(self, vocab_size, block_size=128, n_layer=3, n_head=4, n_embd=128, seed=0):
        rng = np.random.default_rng(seed)
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.tok_emb = Embedding(vocab_size, n_embd, rng)
        self.pos_emb = Embedding(block_size, n_embd, rng)
        self.blocks = [Block(n_embd, n_head, block_size, rng) for _ in range(n_layer)]
        self.ln_f = LayerNorm(n_embd)
        self.head = Linear(n_embd, vocab_size, rng, scale=0.02)
        self.config = dict(vocab_size=vocab_size, block_size=block_size,
                           n_layer=n_layer, n_head=n_head, n_embd=n_embd)

    def __call__(self, idx, targets=None):
        """idx: (B, T) 整數。targets: (B, T) 整數（可省略，生成時用不到）。"""
        B, T = idx.shape
        assert T <= self.block_size
        pos = np.arange(T)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        if targets is None:
            return logits
        return logits, cross_entropy(logits, targets)

    # 生成時只需要最新的 T 個 token
    def crop_idx(self, idx):
        return idx[:, -self.block_size:]

    def num_params(self):
        return sum(p.data.size for p in self.parameters())

    def named_parameters(self):
        # 穩定的參數命名，checkpoint 與網頁匯出都靠它對齊權重。
        named = [("tok_emb.weight", self.tok_emb.W), ("pos_emb.weight", self.pos_emb.W)]
        for i, block in enumerate(self.blocks):
            prefix = f"blocks.{i}"
            named += [
                (f"{prefix}.ln1.g", block.ln1.g), (f"{prefix}.ln1.b", block.ln1.b),
                (f"{prefix}.attn.qkv.W", block.attn.qkv.W), (f"{prefix}.attn.qkv.b", block.attn.qkv.b),
                (f"{prefix}.attn.proj.W", block.attn.proj.W), (f"{prefix}.attn.proj.b", block.attn.proj.b),
                (f"{prefix}.ln2.g", block.ln2.g), (f"{prefix}.ln2.b", block.ln2.b),
                (f"{prefix}.mlp.fc.W", block.mlp.fc.W), (f"{prefix}.mlp.fc.b", block.mlp.fc.b),
                (f"{prefix}.mlp.proj.W", block.mlp.proj.W), (f"{prefix}.mlp.proj.b", block.mlp.proj.b),
            ]
        named += [("ln_f.g", self.ln_f.g), ("ln_f.b", self.ln_f.b),
                  ("head.W", self.head.W), ("head.b", self.head.b)]
        return named


class AdamW:
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        self.params = params
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]

    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            # AdamW：weight decay 直接套在權重上，不經過動量（decoupled）。
            # 只壓在權重矩陣上（1 維的 bias / layernorm 不壓）。
            if self.weight_decay and p.data.ndim >= 2:
                p.data -= self.lr * self.weight_decay * p.data
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            m_hat = self.m[i] / (1 - b1 ** self.t)
            v_hat = self.v[i] / (1 - b2 ** self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def cosine_lr(self, base_lr, warmup, total, step):
        if step < warmup:
            self.lr = base_lr * (step + 1) / warmup
        else:
            progress = (step - warmup) / max(1, total - warmup)
            self.lr = base_lr * (0.5 * (1 + np.cos(np.pi * progress)))
