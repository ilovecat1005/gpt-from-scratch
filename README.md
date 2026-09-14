# gpt-from-scratch

不使用 PyTorch，也不使用任何機器學習函式庫——只使用 numpy，手寫自動微分，手寫 GPT，然後在 CPU 上訓練出一個會寫唐詩的模型。

這個專案要回答一個問題：**「用 AI 工具」和「懂 AI」之間的那段距離，到底長什麼樣子。** 答案是一千多行可以全部讀完的程式碼。

## 這個專案抓到了什麼 bug

整個框架是「測試先行」逼出來的，過程中抓到三個真實的問題，每一個都值得記下來：

1. **`parameters()` 沒有遍歷 list**——transformer 的 blocks 放在 list 裡，參數收集直接跳過。最可怕的是模型照樣能學：殘差連接讓 embedding 硬背資料就通過了過擬合測試。修法是讓 `parameters()` 走訪 list/tuple，並加一條「參數數量 ≥ 18」的斷言。

2. **attention 的 q/k/v 切分軸寫錯**——`reshape(B,T,3,H,Dh)` 之後的提取/轉軸順序不對，時間軸被攪進 head 維度，attention 讀的是打亂的序列，而且**會偷讀未來 token**：訓練 loss 華麗地降到 2.3，短序列生成卻全面崩潰。抓到它靠兩個測試：**填充不變性測試**（前 24 個 token 的輸出不得因後面接了填充而改變——修好前差 4e-3，修好後恰好 0）和**馬可夫鏈測試**（位置編碼不夠用、必須真的讀前一個 token 才能預測，scrambled attention 學不會）。

3. **LayerNorm 寫成「乘以標準差」**——除法寫成了乘法。梯度檢查抓不到它（梯度的數學是對的，語義是錯的），馬可夫鏈測試也差點放水。最後是靠「訓練 loss 卡在語料的 unigram entropy 6.42」這條線索比對出來的。

另外一個意外發現：macOS Accelerate BLAS 的浮點捨入會受「同一矩陣其他列的數值」影響（float64 下 ~4e-3），所以因果遮罩測試只能用容差斷言，沒辦法要求位元級相等。

## 訓練結果

最終 loss ≈ 5.29（8000 步、約 1,640 萬 tokens）。參考：語料 unigram entropy 6.45、
bigram 條件熵 4.09——模型落在兩者之間。樣本、誠實解讀與重現參數見 [samples.md](samples.md)。

特別記錄：attention 有 bug 的版本在同一訓練量下 loss 是 2.3——低是因為模型偷讀未來。
作弊版樣本看似更像詩，生成時立刻崩潰。**低 loss 不等於對，測試不做滿，模型就會說謊。**

## 目錄結構

```
tensor.py    自動微分引擎：Tensor + 20 個運算，每個運算手寫 backward
model.py     Linear / Embedding / LayerNorm / 因果注意力 / Block / GPT / AdamW
train.py     字元級訓練迴圈（cosine 學習率、warmup）
generate.py  溫度 + top-k 取樣生成
prepare_data.py   把御定全唐詩 JSON 組成訓練語料
tests/       數值梯度檢查 + 因果遮罩 + 填充不變性 + 馬可夫鏈 + 過擬合測試
```

## 怎麼跑

```bash
python3 -m venv .venv && .venv/bin/pip install numpy
.venv/bin/python tests/test_autograd.py   # 16 項梯度檢查
.venv/bin/python tests/test_model.py      # 遮罩 / 填充不變性 / 梯度覆蓋 / 馬可夫鏈 / 過擬合
.venv/bin/python prepare_data.py          # 語料已在 data/，重跑也行
.venv/bin/python train.py --steps 8000    # M 系列晶片約 40 分鐘
.venv/bin/python generate.py --chars 160 --seed 1
```

想看更像詩的輸出，把 `--steps` 開到 30000 以上（CPU 約 3–5 小時），loss 會進到 4 以下。

## 這個框架的邊界

刻意保持小。只有 GPT 需要的運算：沒有 conv、沒有 RNN、沒有 GPU、沒有分散式。廣播的梯度用一個 `_unbroadcast` 函式處理；embedding 的梯度用 `np.add.at` 散回。想加什麼，先寫數值梯度檢查再寫實作。

## 語料

[御定全唐詩](https://github.com/chinese-poetry/chinese-poetry)（繁體），取前 103 檔，過濾後收錄 2,529 首整齊詩句、約 19.6 萬字（樂府／郊廟類的典禮套語會主導字元分布，已排除）。字元級 tokenizer。訓練資料屬於公版領域（public domain）。

## 授權

MIT
