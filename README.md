# gpt-from-scratch

不使用 PyTorch，也不使用任何機器學習函式庫——只使用 numpy，手寫自動微分，手寫 GPT，然後在 CPU 上訓練出一個會寫唐詩的模型。

這個專案要回答一個問題：**「用 AI 工具」和「懂 AI」之間的那段距離，到底長什麼樣子。** 答案是一千多行可以全部讀完的程式碼。

訓練結果請見下方樣本。過程中，反向傳播的數學是利用 **數值梯度檢查** 一項項核對的（16 個運算，解析梯度對比有限差分，相對誤差全在 1e-5 以下）；寫測試的過程中還抓到了一個真實的 bug：`parameters()` 沒有遍歷 list，導致整個 transformer block 從未參與訓練，而模型竟然還能透過 embedding 背誦課文通過測試——深度測試的價值就在這裡。

## 會寫詩的樣子

（訓練完成後生成，見 `samples.md`；這裡是一段示意）

## 目錄結構

```
tensor.py    自動微分引擎：Tensor + 20 個運算，每個運算手寫 backward
model.py     Linear / Embedding / LayerNorm / 因果注意力 / Block / GPT / AdamW
train.py     字元級訓練迴圈（cosine 學習率、warmup）
generate.py  溫度 + top-k 取樣生成
prepare_data.py   把御定全唐詩 JSON 組成訓練語料
tests/       數值梯度檢查 + 因果遮罩 + 微型過擬合測試
```

## 怎麼跑

```bash
python3 -m venv .venv && .venv/bin/pip install numpy
.venv/bin/python tests/test_autograd.py   # 16 項梯度檢查
.venv/bin/python tests/test_model.py      # 遮罩 / 梯度覆蓋 / 過擬合
.venv/bin/python prepare_data.py          # 語料已在 data/，重跑也行
.venv/bin/python train.py --steps 4000    # M 系列晶片約 20 分鐘
.venv/bin/python generate.py --prompt 《 --seed 1
```

## 這個框架的邊界

刻意保持小。只有 GPT 需要的運算：没有 conv、没有 RNN、没有 GPU、没有分散式。廣播的梯度用一個 `_unbroadcast` 函式處理；embedding 的梯度用 `np.add.at` 散回。想加什麼，先寫數值梯度檢查再寫實作。

## 語料

[御定全唐詩](https://github.com/chinese-poetry/chinese-poetry)（繁體），取前 103 檔共 4,460 首、約 39 萬字。字元級 tokenizer，字彙 5,029。訓練資料屬於公版領域（public domain）。

## 授權

MIT
