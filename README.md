# gpt-from-scratch

不使用 PyTorch，也不使用任何機器學習函式庫——只使用 numpy，手寫自動微分，手寫 GPT，然後在 CPU 上訓練出一個會寫唐詩的模型。訓練好的模型匯出成 float16 權重，`web/` 裡是純 JavaScript 推論（含 KV cache），打開網頁就能玩：輸入開頭或藏頭字，看它逐字選字、每個字的候選機率與注意力。

這個專案要回答一個問題：**「用 AI 工具」和「懂 AI」之間的那段距離，到底長什麼樣子。** 答案是一千多行可以全部讀完的程式碼。

## 這個專案抓到了什麼 bug

整個框架是「測試先行」逼出來的，過程中抓到四個真實的問題，每一個都值得記下來：

1. **`parameters()` 沒有遍歷 list**——transformer 的 blocks 放在 list 裡，參數收集直接跳過。最可怕的是模型照樣能學：殘差連接讓 embedding 硬背資料就通過了過擬合測試。修法是讓 `parameters()` 走訪 list/tuple，並加一條「參數數量 ≥ 18」的斷言。

2. **attention 的 q/k/v 切分軸寫錯**——`reshape(B,T,3,H,Dh)` 之後的提取/轉軸順序不對，時間軸被攪進 head 維度，attention 讀的是打亂的序列，而且**會偷讀未來 token**：訓練 loss 華麗地降到 2.3，短序列生成卻全面崩潰。抓到它靠兩個測試：**填充不變性測試**（前 24 個 token 的輸出不得因後面接了填充而改變——修好前差 4e-3，修好後恰好 0）和**馬可夫鏈測試**（位置編碼不夠用、必須真的讀前一個 token 才能預測，scrambled attention 學不會）。

3. **LayerNorm 寫成「乘以標準差」**——除法寫成了乘法。梯度檢查抓不到它（梯度的數學是對的，語義是錯的），馬可夫鏈測試也差點放水。最後是靠「訓練 loss 卡在語料的 unigram entropy」這條線索比對出來的。

4. **AdamW 的 weight decay 加進了梯度**——那其實是 Adam + L2，不是 AdamW。Adam 會把梯度正規化，decay 的效果被扭曲。抓到它靠一條新測試：梯度為 0 時，更新後權重必須剛好是 `w * (1 - lr * weight_decay)`。修法是 decay 直接套在權重上、不經過動量（decoupled）。同設定三種子對照，驗證 loss 從 5.971 降到 5.404（見下）。

另外一個意外發現：macOS Accelerate BLAS 的浮點捨入會受「同一矩陣其他列的數值」影響（float64 下 ~4e-3），所以因果遮罩測試只能用容差斷言，沒辦法要求位元級相等。

## 訓練與驗證

語料以**整首詩**為單位切 90% 訓練／10% 驗證（固定種子，相同文本的重複詩落在同一邊，避免洩漏）：訓練 2,276 首（174,651 字）、驗證 253 首（21,381 字），字彙 4,429 字。字彙表用全語料建立（否則驗證集裡訓練沒見過的字無法編碼），模型權重只用訓練集更新。以下數字都是驗證集上的，沒有用訓練 loss 代替。

對照組（`python3 baseline.py`，同一個切分，add-0.1 平滑）：

- unigram 驗證 loss **6.5313**
- bigram 驗證 loss **6.3895**

新舊優化器對照（2 層／64 維／batch 16／block 48／lr 2e-3，1,500 步，三種子平均，記錄在 `runs/opt-*.csv`，圖由 `plot_runs.py` 產生）：

![新舊優化器驗證 loss 對照](runs/optimizer-comparison.png)

展示模型比較（batch 16／block 64，各訓練 6,000 步、每 200 步評估，存驗證 loss 最低的權重，記錄在 `runs/display-*.csv`）：

- 2 層／64 維（675,533 參數，lr 2e-3）：最佳驗證 loss **5.2818**（第 2,200 步）
- 4 層／128 維（1,939,789 參數，lr 1e-3）：最佳驗證 loss **5.2510**（第 1,800 步）

網頁用的是 4 層版。兩個模型在最佳點之後驗證 loss 都回升（語料只有約 19.6 萬字，過擬合來得早），所以 checkpoint 存的是最佳驗證權重，不是最後一步。驗證 loss 5.2510 明顯低於 bigram 的 6.3895，但離「讀得通」還有距離——樣本見 [samples.md](samples.md)，誠實解讀也在那裡。

其他實測：

- 權重轉 float16 後驗證 loss 變化小於 0.0001（5.2510 → 5.2510）；`web/model/weights.bin` 是 3.88 MB。
- JavaScript 推論與 Python 版比對 20 段固定輸入，logits 最大誤差小於 0.001（`node --test tests/test_web.mjs` 會印出實際值）；用與不用 KV cache 結果相同。
- 生成速度在本機（Node v24，1.5 核虛擬機）約 140 字/秒（測試含模型載入）。
- 背誦檢查：生成 200 首藏頭詩共 800 句，與訓練語料完全相同的句子 **0 句**（0%）。

## 網頁

`web/` 是純靜態檔案，沒有後端、不連外部網站、不用 CDN，輸入只在瀏覽器裡運算。可以接著寫（輸入 1–10 字開頭）或藏頭詩（4 或 8 字），五言／七言、溫度、固定種子；點詩裡的字看前八個候選與機率、改選後重新生成、看注意力分布；也可以同開頭比較第 0 步、中段與最佳權重的生成結果。

句長、標點位置與藏頭字是**程式排的格式，不是模型學會的**；模型只決定每個位置填哪個字。網頁上有明說這一點。

本機開啟：

```bash
python3 -m http.server --directory web 8000
# 開 http://localhost:8000
```

## 目錄結構

```
tensor.py       自動微分引擎：Tensor + 20 個運算，每個運算手寫 backward
model.py        Linear / Embedding / LayerNorm / 因果注意力 / Block / GPT / AdamW
corpus.py       語料讀取與整首詩切分（訓練／驗證不洩漏）
baseline.py     unigram / bigram 驗證 loss 對照組
train.py        訓練迴圈（cosine 學習率、warmup、每 200 步記錄、存最佳驗證權重）
checkpoint.py   checkpoint 存 .npz + JSON，不用 pickle
generate.py     載入 checkpoint，命令列生成
export_web.py   把 checkpoint 匯出成瀏覽器用的 float16 權重
plot_runs.py    把 runs/*.csv 畫成對照圖
prepare_data.py 把御定全唐詩 JSON 組成訓練語料
web/            瀏覽器版：index.html / app.js / model.js / generate.js / worker.js / model/
runs/           訓練記錄 CSV 與對照圖
tests/          梯度檢查 + 因果遮罩 + 填充不變性 + 馬可夫鏈 + 切分 + JS/Python 比對
```

## 怎麼跑

```bash
python3 -m venv .venv && .venv/bin/pip install numpy
.venv/bin/python tests/test_autograd.py   # 16 項梯度檢查
.venv/bin/python tests/test_model.py      # 遮罩 / 填充不變性 / 梯度覆蓋 / 馬可夫鏈 / 過擬合 / AdamW
.venv/bin/python tests/test_training.py   # 切分 / baseline / checkpoint
node --test tests/test_web.mjs            # JS 與 Python logits 比對 / KV cache / 藏頭 / 速度
.venv/bin/python baseline.py              # unigram / bigram 驗證 loss
.venv/bin/python train.py --steps 6000 --n-layer 4 --n-embd 128 --block 64 --batch 16 --lr 1e-3 --run-name display-4l128 --out ckpt-display-4l128 --save-snapshots
.venv/bin/python export_web.py --ckpt ckpt-display-4l128
.venv/bin/python generate.py --ckpt ckpt-display-4l128 --chars 160 --seed 1
```

訓練在一般筆電 CPU 上是小時級；上面的展示模型是在 4 核雲端機器上跑的（4 層版 6,000 步約 32 分鐘）。

## 這個框架的邊界

刻意保持小。只有 GPT 需要的運算：沒有 conv、沒有 RNN、沒有 GPU、沒有分散式。廣播的梯度用一個 `_unbroadcast` 函式處理；embedding 的梯度用 `np.add.at` 散回。想加什麼，先寫數值梯度檢查再寫實作。

## 語料

[御定全唐詩](https://github.com/chinese-poetry/chinese-poetry)（繁體），取前 103 檔，過濾後收錄 2,529 首整齊詩句、約 19.6 萬字（樂府／郊廟類的典禮套語會主導字元分布，已排除）。字元級 tokenizer。訓練資料屬於公版領域（public domain）。

## 授權

MIT
