# IEMOCAP 四類語音情緒辨識

Standalone 模型以英文單句錄音為輸入。Whisper 轉寫後由 DistilBERT 提取文字特徵，與 Wav2Vec2 語音特徵一起送入對話 Transformer。模型結合同一位說話者的前文、音量和句長，預測 `angry`、`happy`、`sad` 或 `normal`。

## 資料與切分

程式會找到工作區中雙層 `IEMOCAP_full_release` 目錄，也可以用 `--dataset` 指定含有 `Session1`–`Session5` 的路徑。採用每段錄音的共識標籤，`ang` 對應 `angry`、`hap` 和 `exc` 合併為 `happy`、`sad` 對應 `sad`、`neu` 對應 `normal`，其餘標籤略過。標籤合併方式參考 [IEMOCAP 四類評估研究](https://sail.usc.edu/publications/files/Antoniou-ICASSP2023.pdf#page=2)。

| 用途 | Session | `angry` | `happy` | `sad` | `normal` | 總數 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 訓練 | 1–3 | 606 | 891 | 696 | 1,066 | 3,259 |
| 驗證 | 4 | 327 | 303 | 143 | 258 | 1,031 |
| 測試 | 5 | 170 | 442 | 245 | 384 | 1,241 |

## 安裝與檢查

在 PowerShell 執行下列命令。使用已安裝的 `uv` 建立 Python 3.12 環境，RTX 5060 Ti 使用 CUDA 12.8 版 PyTorch。[PyTorch Blackwell 支援](https://pytorch.org/blog/pytorch-2-7/)

```powershell
cd D:\code\IEMOCAP
uv venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.\.venv\Scripts\python.exe ser.py inspect
```

最後兩條命令分別確認 CUDA 是否可用與資料是否齊全。`inspect` 只需 Python，也可以在安裝前直接執行 `python ser.py inspect`。

## 獨立訓練與推論（standalone）

有完整 IEMOCAP 資料集與上述 Python 環境即可執行。第一次使用時程式會從本機快取或 Hugging Face 取得公開的 Whisper Base、DistilBERT 和 [MSP-Podcast 語音情緒編碼器](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim) 權重。語音編碼器採 CC BY-NC-SA 4.0 授權。整個流程可以從空的 `runs/` 目錄開始。

```powershell
.\.venv\Scripts\python.exe ser.py train --device cuda
```

已有訓練結果時，可加上 `--output-dir runs/standalone-2` 開新實驗。

程式自動用 Whisper 轉寫單句錄音，逐字稿保存在 `runs/standalone/transcripts/`。首次轉寫若在建立訓練 checkpoint 前中斷，可用相同命令接續。語音編碼器固定權重，每段錄音只提取一次語音向量。每輪共同訓練 DistilBERT、語音和文字的融合層、對話 Transformer、音量與句長投影層及一個四類分類器。

模型使用當句和同一位說話者前 60 秒內已結束的最近 8 句，另標記其中前 25 秒內最近 3 句。聲學特徵包含當句音量、句長，以及相對於對方前 60 秒內最多 8 句的音量差。每筆只用當句的共識標籤計算交叉熵。

預設 batch size 8，新增層的學習率為 `2e-4`，文字編碼器使用其十分之一。Session 1–3 最多訓練 12 輪，Session 4 驗證 Accuracy 連續 3 輪沒有提高就停止。程式匯出驗證 Accuracy 最高的模型，再從匯出的資料夾載入模型，評估 Session 5。`runs/standalone/` 會保存 `metrics.json`、`accuracy.png`、`loss.png` 和 `confusion_matrix.png`。

在有本專案程式碼和 Python 環境的電腦上，複製整個 `runs/standalone/model/` 即可離線推論，包含其中的 tokenizer 與 `whisper/` 子目錄。以下命令可測試單句、重跑整批評估或重畫圖表。

```powershell
.\.venv\Scripts\python.exe ser.py predict .\example.wav --device cuda --checkpoint runs/standalone/model
.\.venv\Scripts\python.exe ser.py evaluate-audio --device cuda --checkpoint runs/standalone/model
.\.venv\Scripts\python.exe ser.py plot
```

將 `example.wav` 換成自己的錄音。單句推論可選填 `--previous`（同一人最近 25 秒）、`--older`（同一人 25 至 60 秒前）和 `--partner`（另一人最近 60 秒），每組都按錄音結束時間由早到晚傳入。整批評估會自行讀取時間戳。

## 同時學習四類情緒與三項情緒評分（standalone-vad）

從公開預訓練權重開始，程式會自行建立 Whisper 逐字稿，並將本次模型和結果存到 `runs/standalone-vad/`。

```powershell
.\.venv\Scripts\python.exe ser.py train --device cuda --recipe standalone-vad
```

Session 1–3 有 3,259 句用於四類分類，另有 2,507 句可用於預測情緒評分。程式從 `EmoEvaluation` 的共識列讀取正負向（Valence）、激動程度（Activation）和支配感（Dominance），讓模型從單句的語音與文字特徵預測這三項分數。`fru`、`xxx` 等四類以外的錄音只提供評分監督，也可依原本的時間與說話者條件作為前文。

訓練時固定 DistilBERT 的詞嵌入和前四層，微調最後兩層，並共同訓練融合層、對話 Transformer、聲學特徵投影層、四類分類器和評分預測層。訓練目標為四類交叉熵加上 0.3 倍的三項評分 Smooth L1 損失。`trainer_state.json` 的 `loss` 記錄總損失，`train_ce` 記錄四類訓練交叉熵。`loss.png` 同時畫出訓練和驗證的四類交叉熵。

只有訓練使用人工評分。程式依 Session 4 的四類驗證 Accuracy 選最佳輪次，再用 Session 5 測試。單句推論和整批評估時指定 `--checkpoint runs/standalone-vad/model`。重畫圖表時使用 `ser.py plot --run-dir runs/standalone-vad`。
