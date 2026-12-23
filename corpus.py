# corpus.py — 語料讀取與訓練／驗證切分。
# 切分以「整首詩」為單位、固定種子：同一首詩不會同時出現在訓練與驗證兩邊，
# baseline 與每次訓練用同一個切分，數字才可比。

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SPLIT_SEED = 1337
VAL_FRACTION = 0.1


def load_poems(path=None):
    text = (path or ROOT / "data" / "poems.txt").read_text(encoding="utf-8")
    return [p for p in text.split("\n\n") if p.strip()]


def split_poems(poems, seed=SPLIT_SEED, val_fraction=VAL_FRACTION):
    # 語料裡有完全相同的重複詩，相同文本必須落在同一邊，否則驗證集會洩漏。
    unique = list(dict.fromkeys(poems))
    order = np.random.default_rng(seed).permutation(len(unique))
    target = int(round(len(poems) * val_fraction))
    val_texts = set()
    val_count = 0
    counts = {text: poems.count(text) for text in unique}
    for i in order:
        if val_count >= target:
            break
        val_texts.add(unique[i])
        val_count += counts[unique[i]]
    train = [poem for poem in poems if poem not in val_texts]
    val = [poem for poem in poems if poem in val_texts]
    return train, val


def build_vocab(poems):
    # 字彙表用全語料（含驗證集）建立，否則驗證集裡訓練沒見過的字無法編碼；
    # 模型權重只用訓練集更新，這一點在 README 有註明。
    return sorted(set("\n\n".join(poems)))


def encode(poems, stoi):
    text = "\n\n".join(poems)
    return np.array([stoi[c] for c in text], dtype=np.int32)
