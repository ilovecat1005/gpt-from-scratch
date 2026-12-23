# checkpoint.py — checkpoint 存成 .npz（權重）+ JSON（設定與字彙），不用 pickle。
# pickle 載入等於執行任意程式碼，公開下載的 checkpoint 不該用它。

import json
from pathlib import Path

import numpy as np

from model import GPT


def save_checkpoint(directory, model, vocab, meta=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    weights = {name: p.data for name, p in model.named_parameters()}
    np.savez(directory / "checkpoint.npz", **weights)
    config = {"config": model.config, "vocab": vocab, "meta": meta or {}}
    (directory / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return directory


def save_weights(path, model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{name: p.data for name, p in model.named_parameters()})


def load_weights(path, model):
    with np.load(path) as data:
        for name, p in model.named_parameters():
            p.data = data[name].copy()
    return model


def load_checkpoint(directory):
    directory = Path(directory)
    saved = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    model = GPT(**saved["config"])
    load_weights(directory / "checkpoint.npz", model)
    return model, saved["vocab"], saved.get("meta", {})
