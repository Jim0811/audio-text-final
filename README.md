# IEMOCAP 語音情緒辨識｜Standalone EMA

輸入一段英文單句錄音，模型會結合說話內容、語氣和已結束的對話前文，輸出 `angry`、`happy`、`sad`、`normal` 四類機率。每次訓練都從公開預訓練編碼器開始，新的分類層與注意力層重新初始化。EMA（Exponential Moving Average，指數移動平均）只累積**這次訓練**更新過的參數。

本次模型在 Session 5 的 **1,241 句中答對 1,010 句**。評估使用 Whisper 轉寫和雙方前文，單獨輸入一段錄音時可以省略前文。

| 測試 Accuracy | Macro-F1 | UAR（各類 Recall 平均） | 交叉熵 Loss | 選用輪次 |
| ---: | ---: | ---: | ---: | ---: |
| **81.39%** | **82.33%** | 82.55% | 0.5296 | 第 6 輪 |

## EMA 訓練流程圖

![從 IEMOCAP 單句錄音、語音文字融合與三項訓練任務，到 EMA 權重更新、Session 4 選模和 Session 5 測試](docs/ema-training.png)

<details>
<summary>展開可編輯的 Mermaid 流程圖</summary>

```mermaid
flowchart TD
    WAV["Session 1–3 單句錄音與時間戳"]
    WAV --> ASR["Whisper Base<br/>英文逐字稿"]
    ASR --> TEXT["DistilBERT<br/>微調最後 2 層"]
    WAV --> AUDIO["Wav2Vec2 · 固定權重<br/>全句平均、標準差與 6 段特徵"]
    AUDIO --> ATTN["句內時間注意力"]
    TEXT --> FUSE["語音與文字融合<br/>每句 128 維"]
    ATTN --> FUSE
    FUSE --> DIALOG["對話 Transformer<br/>當句、同一人前文、對方前文"]
    DIALOG --> CLS["加入音量與句長特徵<br/>四類分類 · 3,259 句"]
    FUSE --> VAD["VAD 評分預測<br/>5,766 句"]
    FUSE --> VOTE["10 類投票分布預測<br/>5,766 句"]
    CLS --> LOSS["合併三項損失"]
    VAD --> LOSS
    VOTE --> LOSS
    LOSS --> OPT["反向傳播與 AdamW<br/>更新可訓練參數"]
    OPT --> EMA["每步更新 EMA<br/>保留 99% 前次平均，加入 1% 新權重"]
    EMA -->|每輪結束| VAL["切換到 EMA 權重並關閉 Dropout<br/>重測訓練集，驗證 Session 4"]
    VAL --> STOP{"達到早停條件<br/>或完成 12 輪？"}
    STOP -->|否| NEXT["切回訓練權重，進入下一輪"]
    NEXT --> FUSE
    STOP -->|是| BEST["依 Session 4 的 Accuracy 與 Loss<br/>選出並匯出 EMA 模型"]
    BEST --> TEST["Session 5 最終測試<br/>輸出指標、曲線和混淆矩陣"]

    classDef source fill:#e8f2ff,stroke:#3c70a0,color:#163450
    classDef average fill:#dcf6ec,stroke:#198162,color:#0c4738
    classDef objective fill:#fff2d9,stroke:#bc842b,color:#57350b
    class WAV,ASR,TEXT,AUDIO,ATTN source
    class CLS,VAD,VOTE,LOSS objective
    class EMA,VAL,BEST,TEST average
```

</details>

### 模型怎麼讀取對話

1. **切分單句**　從 `Session*/sentences/wav/` 讀取單句錄音，轉成 16 kHz 單聲道。官方逐字稿檔提供句子 ID、說話者與時間戳，文字編碼器的輸入來自 Whisper。每個句子各自得到一個預測。
2. **提取特徵**　[Whisper Base](https://huggingface.co/openai/whisper-base) 產生文字，由 [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) 編碼。[Wav2Vec2 MSP-Podcast](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim) 保留全句統計量和 6 段有序特徵。注意力層以全句平均為查詢，學習各段的重要性。語音編碼器採 CC BY-NC-SA 4.0 授權。
3. **組合前文**　只讀取同一段對話中，在當句開始前 60 秒內已結束的錄音。最多取同一人 8 句，另標記最近 25 秒內的 3 句。對方最近 3 句送入對話 Transformer，最近 8 句用來估算音量差。模型不讀取前文的情緒標籤。
4. **預測情緒**　用當句的對話表徵，加上音量、與對方的音量差及句長，預測四類機率。人工評分與投票只在訓練時用於計算輔助損失。

## 資料切分與標籤

每個 Session 使用不同的說話者組合。程式按 Session 分組，從 `dialog/EmoEvaluation/` 的共識列讀取分類標籤。

| 用途 | Session | angry · ang | happy · hap + exc | sad · sad | normal · neu | 合計 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 訓練 | 1–3 | 606 | 891 | 696 | 1,066 | 3,259 |
| 驗證與選模 | 4 | 327 | 303 | 143 | 258 | 1,031 |
| 最終測試 | 5 | 170 | 442 | 245 | 384 | 1,241 |

訓練集另有 2,507 句，例如 `fru` 和 `xxx`。這些句子不計入四類分類損失，但可以提供輔助標註，也可以作為已結束的前文。合計 5,766 句用於兩項輔助任務。

- **VAD** 預測正負向（Valence）、激動程度（Activation）和支配感（Dominance）。三項分數各減 3 後，用 Smooth L1 計算誤差。
- **投票分布** 從 `C-` 標註列讀取 10 種原始情緒。每位標註者一票，複選時均分，空白票略過。此任務保留 Happiness 與 Excited 的區別。

## 每輪如何訓練與選模

```text
總損失 = 四類交叉熵 + 0.3 × VAD 損失 + 0.2 × 投票分布交叉熵
EMA 權重 = 0.99 × 上一步 EMA 權重 + 0.01 × 這一步更新後的訓練權重
```

第一次有效更新後，直接複製可訓練參數作為 EMA 初值。後續每次 AdamW 更新才使用上式。原始訓練權重繼續學習，EMA 權重用於每輪驗證、保存檢查點及最終推論。

| 項目 | 預設設定 |
| --- | --- |
| 編碼器 | 固定 Whisper、Wav2Vec2、DistilBERT 詞嵌入和前 4 層 |
| 融合與對話 | 隱藏維度 128，4 個注意力頭，文字上限 128 tokens |
| AdamW | 新增層學習率 `2e-4`，文字層 `1e-5`，權重衰減 0.01 |
| 學習率排程 | 前 5% 的預定步數線性暖身，之後線性下降 |
| 正則化 | Dropout 0.20，前文遮蔽率 0.15，分類標籤平滑 0.04 |
| 訓練 | 每批 8 句，最多 12 輪，隨機種子 42 |

Session 4 的 Accuracy 連續 3 輪沒有創新高就停止。從距最高驗證 Accuracy **不超過 0.2 個百分點**的輪次中，選擇驗證交叉熵最低者。若損失相同，先選準確率較高者，再選較早的輪次。選模完成後，程式重新載入匯出的模型，最後才評估 Session 5。

## 本次執行成果

本次在第 9 輪停止，選用第 6 輪的 `checkpoint-2448`。下表的訓練與驗證成績都使用同一份 EMA 權重，關閉 Dropout 和前文遮蔽，交叉熵不含標籤平滑與輔助損失。

| 第 6 輪 | Accuracy | Loss |
| --- | ---: | ---: |
| 訓練集重測 | 95.86% | 0.1440 |
| Session 4 驗證 | 83.41% | 0.4608 |
| Session 5 測試 | 81.39% | 0.5296 |

### 準確率曲線（Accuracy）

第 6 輪的驗證準確率達到最高的 83.41%，與訓練集重測準確率相差 12.44 個百分點。兩張曲線圖中的垂直虛線標出這次選用的輪次。

![EMA 訓練集重測與 Session 4 驗證準確率曲線，驗證準確率在第 6 輪達到 83.41%](docs/ema-accuracy.png)

### 損失曲線（Loss）

從第 6 輪到第 9 輪，訓練集交叉熵從 0.1440 降至 0.0837，驗證交叉熵卻從 0.4608 升至 0.5098，顯示後段仍有過擬合跡象。

![EMA 訓練集重測與 Session 4 驗證交叉熵曲線，第 6 輪後兩條曲線的差距逐漸擴大](docs/ema-loss.png)

### Session 5 混淆矩陣（Confusion Matrix）

列為真實類別，欄為模型預測。最常見的錯誤是將 85 句 `happy` 判成 `normal`。

![EMA 在 Session 5 的混淆矩陣，1,241 句中答對 1,010 句，準確率為 81.39%](docs/ema-confusion-matrix.png)

<details>
<summary>查看各類別的預測筆數</summary>

| 真實類別 ＼ 預測類別 | angry | happy | sad | normal |
| --- | ---: | ---: | ---: | ---: |
| angry | **154** | 0 | 2 | 14 |
| happy | 7 | **342** | 8 | 85 |
| sad | 5 | 10 | **192** | 38 |
| normal | 16 | 23 | 23 | **322** |

</details>

## 執行方式

以下命令在專案根目錄用 PowerShell 執行。已有 `.venv` 的電腦可以直接跳到資料檢查。

### 1. 建立環境

本次環境使用 Python 3.12、PyTorch 2.9.1 + CUDA 12.8 和 Transformers 4.57.6。

```powershell
uv venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

### 2. 檢查資料

將已取得的 IEMOCAP 放在專案根目錄下的 `IEMOCAP_full_release/`，可保留解壓後的雙層同名資料夾。若放在其他位置，可在 `inspect`、`train` 或 `evaluate-audio` 後加上 `--dataset` 指向含 `Session1` 至 `Session5` 的目錄。

```powershell
.\.venv\Scripts\python.exe ser.py inspect
```

### 3. 使用已匯出的模型

預設讀取 `runs/standalone-ema/model/`。單句推論可使用自己的 WAV 或 FLAC 檔案。下列第一條命令使用資料集中的一段單句錄音。

```powershell
.\.venv\Scripts\python.exe ser.py predict .\IEMOCAP_full_release\IEMOCAP_full_release\Session1\sentences\wav\Ses01F_impro01\Ses01F_impro01_F003.wav --device cuda
.\.venv\Scripts\python.exe ser.py evaluate-audio --device cuda
.\.venv\Scripts\python.exe ser.py plot
```

- `predict` 可選填 `--previous`（同一人最近 25 秒）、`--older`（同一人 25 至 60 秒前）和 `--partner`（對方最近 60 秒），每組按結束時間由早到晚提供檔案。無聲輸入回傳空的情緒結果。
- `evaluate-audio` 重測 Session 5，另存 `audio_metrics.json`。`plot` 依完整訓練紀錄與 `metrics.json` 重畫三張圖。
- 其他執行目錄可用 `--checkpoint <執行目錄>/model` 指定模型，重畫時用 `--run-dir <執行目錄>`。沒有 CUDA 時可改用 `--device cpu`。

### 4. 獨立重新訓練

現有的 `runs/standalone-ema/` 已保存本次成果。下列命令使用新目錄，避免覆蓋現有模型。

```powershell
.\.venv\Scripts\python.exe ser.py train --device cuda --output-dir runs/standalone-ema-2
```

全新專案可省略 `--output-dir`，預設使用 `runs/standalone-ema/`。首次執行會從本機快取或 Hugging Face 取得指定版本的公開權重。若只完成部分轉寫且尚未建立檢查點，可以重新執行相同命令。檢查點保存 EMA 推論權重與訓練紀錄，未包含可接續訓練的優化器狀態。

## 檔案位置

| 路徑 | 用途 |
| --- | --- |
| `ser.py` | 命令列入口 |
| `iemocap_data.py`、`audio_input.py` | 讀取單句、共識標籤、VAD、投票與音訊 |
| `dialogue_context.py`、`whisper_transcripts.py` | 時間窗口、前文篩選與 Whisper 轉寫 |
| `standalone.py`、`emotion_model.py` | 多模態模型、聯合損失、EMA、選模與評估 |
| `training_plots.py` | 繪製準確率、損失曲線與混淆矩陣 |
| `runs/standalone-ema/model/` | 選中的模型、tokenizer 和 `whisper/`，離線推論須保留整個目錄 |
| `runs/standalone-ema/checkpoints/` | 各保留輪次的權重及 `trainer_state.json` |
| `runs/standalone-ema/transcripts/` | 訓練、驗證與測試的 Whisper 逐字稿 |
| `runs/standalone-ema/metrics.json` | 評估分數、選模紀錄和超參數 |
| `runs/standalone-ema/` 內的三張圖 | `accuracy.png`、`loss.png`、`confusion_matrix.png` |

資料集、虛擬環境和 `runs/` 都由 `.gitignore` 排除。只取得原始碼時，需自行準備資料集並訓練，或另外取得完整的 `model/` 目錄。
