# prepare_data.py — 把 data/ 下的御定全唐詩 JSON 組成單一訓練語料。
# 過濾原則：
#   1. 丟掉樂府／郊廟類詩作（標題含典禮類別字樣）——它們是公式化套語，
#      「神帝禮肅」密度極高，會主導小模型的字元分布。
#   2. 只留「整齊的詩句」：每行至少兩個句組、長度像五言或七言。
# 用法：python3 prepare_data.py  （輸出 data/poems.txt）

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CEREMONIAL = ("郊廟", "雜曲", "樂府", "橫吹", "相和", "清商", "舞曲", "琴曲", "近代曲", "新樂府")
RITUAL_CHARS = set("神帝皇禮肅薦昭靈祀廟酌祈福")


def looks_like_verse(paragraph):
    if not (8 <= len(paragraph) <= 60):
        return False
    if "，" not in paragraph or "。" not in paragraph:
        return False
    parts = [p for p in paragraph.replace("。", "，").split("，") if p]
    if len(parts) < 2 or len(parts) % 2 != 0:
        return False
    if max(len(p) for p in parts) > 10:
        return False
    return True


def is_ceremonial(title, paragraphs):
    if any(word in title for word in CEREMONIAL):
        return True
    body = "".join(paragraphs)
    if len(body) > 20 and sum(c in RITUAL_CHARS for c in body) / len(body) > 0.18:
        return True
    return False


out_lines = []
poem_count = 0
dropped = 0

for path in sorted(glob.glob(str(ROOT / "data" / "raw-*.json"))):
    with open(path, encoding="utf-8") as f:
        poems = json.load(f)
    for poem in poems:
        title = (poem.get("title") or "").strip()
        paragraphs = [p.strip() for p in (poem.get("paragraphs") or []) if p.strip()]
        good = [p for p in paragraphs if looks_like_verse(p)]
        if len(good) < 2 or is_ceremonial(title, paragraphs):
            dropped += 1
            continue
        out_lines.extend(good)
        out_lines.append("")
        poem_count += 1

text = "\n".join(out_lines)
(ROOT / "data" / "poems.txt").write_text(text, encoding="utf-8")

vocab = sorted(set(text))
print(f"詩 {poem_count} 首（濾掉 {dropped} 首）")
print(f"總字數 {len(text):,}")
print(f"字彙表 {len(vocab)} 個字符")
