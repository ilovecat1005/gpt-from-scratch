# test_training.py — 切分、baseline、checkpoint 的正確性。

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from baseline import ngram_val_loss  # noqa: E402
from checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from corpus import load_poems, split_poems  # noqa: E402
from model import GPT  # noqa: E402


def test_split_is_by_poem_and_deterministic():
    poems = load_poems()
    train_a, val_a = split_poems(poems)
    train_b, val_b = split_poems(poems)
    assert train_a == train_b and val_a == val_b, "同種子切分必須可重現"
    assert len(train_a) + len(val_a) == len(poems)
    assert not set(train_a) & set(val_a), "同一首詩不能同時在訓練與驗證"
    assert abs(len(val_a) / len(poems) - 0.1) < 0.01
    print(f"✓ split by poem: train {len(train_a)} / val {len(val_a)}, disjoint, deterministic")


def test_baseline_bigram_beats_unigram_on_pattern():
    # 固定循環資料：bigram 應該接近完美，unigram 停在 log(vocab)
    ids = np.tile(np.arange(8), 200).astype(np.int32)
    uni = ngram_val_loss(ids, ids, 8, order=1, alpha=0.1)
    bi = ngram_val_loss(ids, ids, 8, order=2, alpha=0.1)
    assert bi < 0.1 < uni, f"bigram {bi:.3f} 應遠低於 unigram {uni:.3f}"
    print(f"✓ baseline pattern: unigram {uni:.3f}, bigram {bi:.3f}")


def test_checkpoint_roundtrip_no_pickle():
    model = GPT(20, block_size=8, n_layer=2, n_head=2, n_embd=16, seed=1)
    named = model.named_parameters()
    assert len(named) == len(model.parameters())
    assert {id(p) for _, p in named} == {id(p) for p in model.parameters()}
    assert len({name for name, _ in named}) == len(named), "參數名稱不能重複"
    with tempfile.TemporaryDirectory() as directory:
        save_checkpoint(directory, model, list("abcdefghijklmnopqrst"), {"step": 3})
        assert os.path.exists(os.path.join(directory, "checkpoint.npz"))
        assert os.path.exists(os.path.join(directory, "config.json"))
        loaded, vocab, meta = load_checkpoint(directory)
        assert meta == {"step": 3} and len(vocab) == 20
        for (_, a), (_, b) in zip(named, loaded.named_parameters()):
            assert np.array_equal(a.data, b.data)
    print("✓ checkpoint npz+json roundtrip, named parameters complete")


if __name__ == "__main__":
    test_split_is_by_poem_and_deterministic()
    test_baseline_bigram_beats_unigram_on_pattern()
    test_checkpoint_roundtrip_no_pickle()
    print("\nAll training tests passed")
