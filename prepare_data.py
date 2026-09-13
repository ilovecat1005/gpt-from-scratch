# prepare_data.py — 把 data/ 下的御定全唐詩 JSON 組成單一訓練語料。
# 用法：python3 prepare_data.py  （輸出 data/poems.txt）

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
out_lines = []
poem_count = 0

for path in sorted(glob.glob(str(ROOT / "data" / "raw-*.json"))):
    with open(path, encoding="utf-8") as f:
        poems = json.load(f)
    for poem in poems:
        title = (poem.get("title") or "").strip()
        author = (poem.get("author") or "").strip()
        paragraphs = [p.strip() for p in (poem.get("paragraphs") or []) if p.strip()]
        if not paragraphs:
            continue
        out_lines.append(f"《{title}》")
        if author:
            out_lines.append(f"〔{author}〕")
        out_lines.extend(paragraphs)
        out_lines.append("")
        poem_count += 1

text = "\n".join(out_lines)
(ROOT / "data" / "poems.txt").write_text(text, encoding="utf-8")

vocab = sorted(set(text))
print(f"詩 {poem_count} 首")
print(f"總字數 {len(text):,}")
print(f"字彙表 {len(vocab)} 個字符")
