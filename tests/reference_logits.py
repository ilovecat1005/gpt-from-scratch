# reference_logits.py — 給 tests/test_web.mjs 用的 Python 對照組。
# 從 web/model 的 float16 權重重建模型，算固定輸入最後位置的 logits。
# stdin: {"inputs": [[token id, ...], ...]}，stdout: {"logits": [[...], ...]}

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import GPT  # noqa: E402


def main():
    payload = json.load(sys.stdin)
    config = json.loads((ROOT / "web" / "model" / "config.json").read_text(encoding="utf-8"))
    buffer = (ROOT / "web" / "model" / "weights.bin").read_bytes()
    model = GPT(vocab_size=config["vocab_size"], block_size=config["block_size"],
                n_layer=config["n_layer"], n_head=config["n_head"], n_embd=config["n_embd"])
    named = dict(model.named_parameters())
    for spec in config["tensors"]:
        count = int(np.prod(spec["shape"]))
        data = np.frombuffer(buffer, dtype=np.float16, count=count,
                             offset=spec["offset"]).astype(np.float32)
        named[spec["name"]].data = data.reshape(spec["shape"])
    outputs = []
    for ids in payload["inputs"]:
        logits = model(np.array([ids], dtype=np.int64)).data
        outputs.append([round(float(v), 6) for v in logits[0, -1]])
    json.dump({"logits": outputs}, sys.stdout)


if __name__ == "__main__":
    main()
