# IEMOCAP 四類語音情緒辨識

輸入一段英文單句錄音後，Whisper 轉寫文字，DistilBERT 將文字編碼成一串詞元向量。同時，wav2vec 2.0 將原始錄音編碼成一串音訊片段向量。Cross-attention 用文字向量作為 Query、音訊向量作為 Key 和 Value，融合後預測 `angry`、`happy`、`sad` 或 `normal`，並輸出逐字稿與四類分數。預訓練權重首次使用時下載，微調與推論都在本機執行，無需 API 金鑰。[DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) · [wav2vec 2.0](https://huggingface.co/facebook/wav2vec2-base-960h) · [Whisper](https://huggingface.co/openai/whisper-base)

## 資料與切分

程式會找到工作區中雙層 `IEMOCAP_full_release` 目錄，也可以用 `--dataset` 指定含有 `Session1`–`Session5` 的路徑。採用每段錄音的共識標籤，`ang` 對應 `angry`、`hap` 和 `exc` 合併為 `happy`、`sad` 對應 `sad`、`neu` 對應 `normal`，其餘標籤略過。標籤合併方式參考 [IEMOCAP 四類評估研究](https://sail.usc.edu/publications/files/Antoniou-ICASSP2023.pdf#page=2)。

| 用途 | Session | `angry` | `happy` | `sad` | `normal` | 總數 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 訓練 | 1–3 | 606 | 891 | 696 | 1,066 | 3,259 |
| 驗證 | 4 | 327 | 303 | 143 | 258 | 1,031 |
| 測試 | 5 | 170 | 442 | 245 | 384 | 1,241 |

訓練和驗證同時使用原始錄音與官方逐字稿，省去先批次跑 Whisper 的時間。清理 `[LAUGHTER]` 等音效標記後，無文字的樣本仍保留，模型可從音訊擷取線索。音訊以 16 kHz 單聲道處理，每段最多 35 秒，足以涵蓋本資料集篩選後的錄音。訓練時凍結 wav2vec 2.0，只更新 DistilBERT 和融合分類部分。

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

## 開始訓練

CUDA 檢查顯示 `True` 後，請自行執行這條命令開始訓練。預設訓練 4 個 epoch，每批 8 段錄音，以 Session 4 的 macro-F1 選出最佳 checkpoint。現有 `.venv` 可以直接沿用。

```powershell
.\.venv\Scripts\python.exe ser.py train --device cuda
```

- `runs/cross_attention/model/` 保存最佳模型與 tokenizer。
- `runs/cross_attention/metrics.json` 保存以 Session 5 錄音和官方逐字稿測得的 Accuracy、UAR（四類平均召回率）、macro-F1、各類指標與混淆矩陣。
- `runs/cross_attention/accuracy.png`、`loss.png`、`confusion_matrix.png` 分別是逐 epoch 的驗證 Accuracy、訓練與驗證 Loss，以及 Session 5 的測試矩陣。
- 若要重新訓練，可用 `--output-dir runs/cross_attention-2` 保留舊結果。後續推論和評估對應加上 `--checkpoint runs/cross_attention-2/model`。
- 可用 `--epochs`、`--batch-size` 調整訓練，或用 `--device cpu` 改成 CPU。
- `--dropout` 可調整 Cross-Attention 與融合分類層的 dropout，預設為 `0.1`。加上 `--early-stopping-patience 3` 時，若連續 3 個 epoch 的驗證 Macro-F1 未改善，就停止訓練並載入最佳模型。
- `--text-dropout 0.2` 代表在訓練時有 20% 的機率拿掉整段逐字稿，仍保留該段錄音與情緒標籤。驗證和測試使用完整的可用逐字稿，預設訓練也保留逐字稿。

已有訓練結果時，可以讀取 `checkpoints` 和 `metrics.json` 重新出圖。若環境是在加入出圖功能前建立，請先安裝更新後的 `requirements.txt`。

```powershell
.\.venv\Scripts\python.exe ser.py plot --run-dir runs/cross_attention
```

## 推論與錄音評估

訓練完成後可先用資料集的一段錄音測試，也可換成自己的英文 WAV 或 FLAC 錄音。Whisper 轉錄為空字串時，新模型仍能使用音訊來分類。

```powershell
$wav = (Get-ChildItem .\IEMOCAP_full_release\IEMOCAP_full_release\Session5\sentences\wav -Recurse -Filter 'Ses*.wav' | Select-Object -First 1).FullName
.\.venv\Scripts\python.exe ser.py predict "$wav" --device cuda
```

若要測量從錄音開始的整體準確率，執行以下命令。程式會用 Whisper 轉錄 Session 5 的同一批錄音，並將結果存成 `runs/cross_attention/audio_metrics.json`。

```powershell
.\.venv\Scripts\python.exe ser.py evaluate-audio --device cuda
```

現有的純文字模型可以透過 `--checkpoint runs/distilbert/model` 指定給 `predict` 或 `evaluate-audio`，兩個模型會各自在其訓練目錄寫入錄音評估結果。用相同的 `evaluate-audio` 流程比較兩者的 Macro-F1、UAR 與 Accuracy。

## 以官方和 Whisper 逐字稿混合訓練

`prepare-whisper` 會將四類資料的 Whisper 轉寫存到本機。轉寫可接續執行，`--reuse` 可沿用先前的 Session 5 結果。已備妥 `runs/whisper_transcripts.jsonl` 時，可直接執行訓練命令。

```powershell
.\.venv\Scripts\python.exe ser.py prepare-whisper --device cuda --batch-size 32 --reuse runs/whisper_comparison/shared_transcripts.jsonl
.\.venv\Scripts\python.exe ser.py train --device cuda --epochs 12 --learning-rate 2e-5 --early-stopping-patience 3 --whisper-transcripts runs/whisper_transcripts.jsonl --output-dir runs/cross_attention-whisper-mix
```

每次取出 Session 1–3 的句段時，以 50% 機率使用官方逐字稿、50% 機率使用 Whisper 逐字稿。錄音與情緒標籤照常配對，訓練樣本數維持 3,259 段。Session 4 固定使用 Whisper 逐字稿計算驗證 Macro-F1，Session 5 使用相同設定與既有的轉寫快取計算測試分數。這組命令明確指定原先 66.32% 實驗用的學習率 `2e-5`。

## 比較直接拼接與 Cross-Attention

`--fusion concat` 會分別平均有效的文字詞元和有效的音訊片段，將兩個句段向量接起來分類。下面沿用相同的 Whisper 快取、資料切分、編碼器與訓練設定，可直接比較 Session 4 的驗證 Accuracy、Macro-F1 和 Loss。

```powershell
.\.venv\Scripts\python.exe ser.py train --device cuda --fusion concat --epochs 12 --learning-rate 2e-5 --early-stopping-patience 3 --whisper-transcripts runs/whisper_transcripts.jsonl --output-dir runs/concat-whisper-mix
```

## 以語音情緒預訓練權重做遷移學習

`emotion-transfer` 使用已在 MSP-Podcast 上做情緒維度微調的 12 層 wav2vec 2.0，取有效音訊片段的平均表示。文字使用本專案 `runs/distilbert/model` 的 CLS 向量。兩個編碼器均凍結，預設只更新兩個正規化層和拼接後的四類線性分類器。音訊權重授權為 CC BY-NC-SA 4.0。[模型與授權](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim)

```powershell
.\.venv\Scripts\python.exe ser.py train --device cuda --recipe emotion-transfer
```

此設定沿用現有 Whisper 快取，訓練時混用官方和 Whisper 逐字稿。驗證和測試固定使用 Whisper 文字。預設學習率 `3e-4`，上限 12 個 epoch；若連續 3 輪驗證交叉熵未改善，就停止並還原驗證 Loss 最低的 checkpoint。`runs/emotion-transfer/` 會保存完整實測曲線與測試結果，`metrics.json` 的 `validation_epochs_at_or_above_80pct` 列出驗證 Accuracy 達 80% 的輪次。推論時指定 `--checkpoint runs/emotion-transfer/model`。

## 從現有最佳模型微調語音特徵

`emotion-lora` 從本機的 `runs/emotion-transfer/model` 接續。在語音編碼器最後兩層的 attention query 和 value 投影加入 rank 8 的 LoRA，讓模型能針對 IEMOCAP 學習要重視哪些語音片段。更新範圍為 LoRA、融合正規化層和四類分類器，共 76,292 個參數。文字編碼器與原始語音權重維持凍結。

```powershell
.\.venv\Scripts\python.exe ser.py train --device cuda --recipe emotion-lora
```

先用 Session 4 的 Whisper 逐字稿與錄音量測第 0 輪，之後以學習率 `1e-4` 最多訓練 8 輪。只在驗證 Loss 小於或等於第 0 輪時比較 Accuracy，保留 Accuracy 嚴格較高的輪次。連續 3 輪沒有改善就停止。若沒有一輪勝過起點，最後輸出的模型會還原第 0 輪的權重。

`runs/emotion-lora/` 會輸出逐輪驗證 Accuracy、訓練與驗證 Loss、Session 5 混淆矩陣與 `metrics.json`。其中 `selected_epoch` 是實際用於測試的輪次，`selected_validation_accuracy` 與 `selected_validation_loss` 可與同一份報告中以 `starting_` 開頭的兩個指標直接比較。推論時指定 `--checkpoint runs/emotion-lora/model`。

## 用同一位說話者先前的語氣和文字輔助辨識

`evaluate-context` 載入現有的 `runs/emotion-transfer/model`，在同一批目標句上比較三種推論方式。參數依 Session 4 的驗證結果選定。每句都獨立產生四類分數，以下調整都在 softmax 之前進行。

| 報告欄位 | 使用的資訊 |
| --- | --- |
| `baseline` | 當句錄音和 Whisper 文字的原始分數 |
| `single` | 將當句文字對四類分數的貢獻乘以 0.75，保留語音分數與偏置 |
| `context` | 當句的原始分數占 50%，同一段對話中同一人最近三句的原始分數平均占 50%。前句須在當句開始前 25 秒內結束。有一或兩句時取可用句子的平均，沒有時採用 `single` |

程式從 IEMOCAP 檔名與時間戳取得對話、說話者和發言順序。所有已切好的錄音都能作為前文，包括四種評分類別以外的句子。前文只使用錄音和本機 Whisper 轉寫。這種做法適合連續對話，情緒突然改變時，前文也可能拖慢判斷。

```powershell
.\.venv\Scripts\python.exe ser.py evaluate-context --device cuda --split validation
.\.venv\Scripts\python.exe ser.py evaluate-context --device cuda --split test
```

首次執行會沿用 `runs/whisper_transcripts.jsonl`，並補轉其他句子。逐字稿快取、三種推論方式的 Accuracy、Macro-F1、交叉熵 Loss 和混淆矩陣計數會存放在 `runs/emotion-context/`。驗證與測試各有一張並排比較三種方法的混淆矩陣。此流程只做推論。

自行指定錄音時，用 `--context` 啟用調整後的單句辨識。若有同一人前 25 秒內已講完的錄音，可以在 `--previous` 後依時間由早到晚提供，程式取最後三句。自訂檔案的發言者和時間由使用者指定。

```powershell
$clips = ".\IEMOCAP_full_release\IEMOCAP_full_release\Session5\sentences\wav\Ses05F_impro01"
.\.venv\Scripts\python.exe ser.py predict "$clips\Ses05F_impro01_F008.wav" --device cuda --context --previous "$clips\Ses05F_impro01_F005.wav" "$clips\Ses05F_impro01_F006.wav" "$clips\Ses05F_impro01_F007.wav"
```

## 訓練 Context-Aware Transformer

在專案目錄執行這一條命令。需要現有的 `runs/emotion-transfer/model` 和 `runs/whisper_transcripts.jsonl`。

```powershell
.\.venv\Scripts\python.exe ser.py train --device cuda --recipe context-transformer
```

第一次執行會把缺少的前文補轉到 `runs/emotion-context/train_whisper.jsonl`。轉寫中斷時可重跑命令接續快取。程式會凍結原本的單句模型，將每段錄音和 Whisper 文字的特徵算一次，保留在記憶體中供各輪使用。前文依同一段對話、同一人、前 25 秒內結束的最近三句建立，包含四類以外的錄音。只有當句的情緒標籤用於計算 Loss。

單層、四個注意力頭的 Transformer 會讀取每句的語音與文字特徵、分類分數和相對順序，學習各句的權重並修正四類分數。第 0 輪重現固定配重的基準。Session 1–3 訓練，Session 4 驗證，預設 batch size 32、學習率 `3e-4`、dropout 0.2、最多 16 輪。驗證 Accuracy 連續 5 輪沒有提高就停止。程式從第 1 輪起選擇驗證 Accuracy 最高的模型，再用 Session 5 測試。

`runs/context-transformer/` 會保存 `accuracy.png`、`loss.png`、`confusion_matrix.png` 和 `metrics.json`。報告的 `accuracy` 是測試準確率，`fixed_context.accuracy` 是相同錄音的固定配重基準，`accuracy_gain_pp` 是兩者相差的百分點。若要再跑一次，可加上 `--output-dir runs/context-transformer-2`。

`runs/context-transformer/model` 只儲存新訓練的 Transformer，推論時也需要保留原本的 `runs/emotion-transfer/model`。以下命令可用上一節的錄音測試，或重新評估整個 Session 5。

```powershell
$clips = ".\IEMOCAP_full_release\IEMOCAP_full_release\Session5\sentences\wav\Ses05F_impro01"
.\.venv\Scripts\python.exe ser.py predict "$clips\Ses05F_impro01_F008.wav" --device cuda --checkpoint runs/context-transformer/model --previous "$clips\Ses05F_impro01_F005.wav" "$clips\Ses05F_impro01_F006.wav" "$clips\Ses05F_impro01_F007.wav"
.\.venv\Scripts\python.exe ser.py evaluate-audio --device cuda --checkpoint runs/context-transformer/model
```
