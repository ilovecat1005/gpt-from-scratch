import numpy as np, pickle
from model import GPT
from tensor import Tensor

with open("ckpt/checkpoint.pkl", "rb") as f:
    ckpt = pickle.load(f)
model = GPT(**ckpt["config"])
itos = ckpt["vocab"]; stoi = {c: i for i, c in enumerate(itos)}
for p, d in zip(model.parameters(), ckpt["params"]):
    p.data = d
text = open("data/poems.txt", encoding="utf-8").read()
ids = np.array([stoi[c] for c in text[:500]], dtype=np.int64)
pad = np.full(104, stoi["\n"], dtype=np.int64)
padded = np.concatenate([ids[:24], pad])

records = []
orig = Tensor.matmul
def spy(self, other):
    out = orig(self, other)
    records.append((self.data.copy(), out.data.copy()))
    return out
Tensor.matmul = spy

model(ids[:24].reshape(1, -1))
rec_s = records
records = []
model(padded.reshape(1, -1))
rec_p = records
Tensor.matmul = orig

def first_rows_diff(a, b, rows=23):
    if a.ndim == 3 and a.shape[0] <= 32:
        rows = min(a.shape[1], b.shape[1], rows)
        cols = min(a.shape[2], b.shape[2])
        return np.abs(a[:, :rows, :cols] - b[:, :rows, :cols]).max()
    rows = min(a.shape[1], b.shape[1], rows)
    return np.abs(a[0, :rows] - b[0, :rows]).max()

names = ["ln1→qkv", "scores", "ctx=w@v", "proj"] * 4 + ["ln_f→head"]
first_bad = None
for i, ((ia, oa), (ib, ob)) in enumerate(zip(rec_s, rec_p)):
    label = names[i] if i < len(names) else f"#{i}"
    d_in = first_rows_diff(ia, ib)
    d_out = first_rows_diff(oa, ob)
    mark = ""
    if d_out > 1e-5 and first_bad is None:
        first_bad = i
        mark = " ←←← 第一個洩漏點"
    print(f"matmul {i:2d} ({label:8s}) 輸入差 {d_in:.2e} 輸出差 {d_out:.3e}{mark}")
