# export_web.py — 把 checkpoint 匯出成瀏覽器用的靜態檔案。
# 權重轉 float16 存 weights.bin，config.json 記錄每個張量的名稱、形狀、型別、位移。
# 用法：python3 export_web.py --ckpt ckpt-display-4l128 [--out web/model]

import argparse
import json
from pathlib import Path

import numpy as np

from checkpoint import load_checkpoint
from model import GPT

ROOT = Path(__file__).resolve().parent


def write_weights(path, model):
    tensors = []
    offset = 0
    with open(path, "wb") as f:
        for name, p in model.named_parameters():
            data = p.data.astype(np.float16)
            tensors.append({"name": name, "shape": list(p.data.shape),
                            "dtype": "float16", "offset": offset})
            f.write(data.tobytes())
            offset += data.nbytes
    return tensors, offset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="checkpoint 資料夾")
    parser.add_argument("--out", default=str(ROOT / "web" / "model"))
    args = parser.parse_args()

    ckpt = Path(args.ckpt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, vocab, meta = load_checkpoint(ckpt)
    tensors, size = write_weights(out / "weights.bin", model)
    print(f"weights.bin {size / 1e6:.2f} MB（float16，{model.num_params():,} 參數）")

    snapshots = {}
    snap_dir = ckpt / "snapshots"
    if snap_dir.exists():
        for label, filename in (("step0", "step0.npz"), ("mid", None)):
            path = snap_dir / filename if filename else None
            if label == "mid":
                candidates = sorted(snap_dir.glob("step*.npz"))
                candidates = [c for c in candidates if c.name != "step0.npz"]
                path = candidates[0] if candidates else None
            if path and path.exists():
                snap_model = GPT(**model.config)
                with np.load(path) as data:
                    for name, p in snap_model.named_parameters():
                        p.data = data[name].copy()
                _, snap_size = write_weights(out / f"weights-{label}.bin", snap_model)
                step = int(path.stem.replace("step", ""))
                snapshots[label] = {"file": f"weights-{label}.bin", "step": step}
                print(f"weights-{label}.bin {snap_size / 1e6:.2f} MB（第 {step} 步）")

    config = dict(model.config)
    config["tensors"] = tensors
    config["meta"] = meta
    config["snapshots"] = snapshots
    (out / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    print(f"config.json、vocab.json（{len(vocab)} 字）已寫入 {out}")


if __name__ == "__main__":
    main()
