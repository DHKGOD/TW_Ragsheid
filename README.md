# TW_Ragsheid｜12/9

**v1.2.1**

這是一個繁體中文政府文件問答系統。你可以輸入一個數字看轉換結果，也可以用中文問歷史事件的日期，查看答案、原文摘錄和來源。網站可在 Windows 上啟動，遇到較不明確的問法時可使用本機 Ollama 判斷問題在問哪個事件。

## 這次實作了什麼

| 功能 | 目前做法 |
| --- | --- |
| 中文與英文數字轉換 | 把一般中文數字、國字大寫、英文拼寫、全形數字、金額、百分比和民國年轉成統一的數值與單位。 |
| RAGShield 文件核對 | 從政府摘錄找候選片段，以原作者的 `ClaimExtractor` 和 `ClaimRegistry.verify_claim()` 取出日期並和參考資料交叉核對。證據不足時，頁面會說明原因。 |
| 本機 AI 輔助問答 | 用 Ollama 的 `qwen2.5:1.5b` 判斷較不明確的問法。模型收到已核對的候選摘錄，程式用核對過的日期和來源組合回覆。 |
| 網頁和一鍵啟動 | 在網頁輸入數字或問題，結果會顯示轉換數值或政府文件引用。Windows 雙擊 `TW_Ragsheid.cmd` 會啟動後台、嘗試啟動 Ollama，並用 Chrome 開啟網站。 |
| 測試與題庫工具 | 有 18 項自動測試，涵蓋轉換、問答、引用、日期衝突、評估指標和 Formosa-bench 範例。另有指令可以統計題庫中可轉成數字的正確選項。 |

## 怎麼開網站

1. 下載並解壓縮這個儲存庫，安裝 **Python 3.10 或更新版本**和 **Google Chrome**。Windows 安裝 Python 時，可勾選加入 PATH。
2. 要使用本機 AI，先安裝 [Ollama for Windows](https://ollama.com/download/windows)，開啟 Ollama，並下載文字模型。這個指令只需要在首次準備模型時執行。

   ```powershell
   ollama pull qwen2.5:1.5b
   ```

3. 進入解壓後的專案資料夾，雙擊 [TW_Ragsheid.cmd](./TW_Ragsheid.cmd)。網站會在 Chrome 開啟 [http://127.0.0.1:8765](http://127.0.0.1:8765)。保留黑色視窗即可繼續使用，關閉視窗會停止網站。

想先測數字轉換和已收錄的事件，可以在專案資料夾開 PowerShell，輸入 `.\TW_Ragsheid.cmd --offline`。若 8765 已被占用，可以用 `.\TW_Ragsheid.cmd --port 8766`，Chrome 會開啟指定的連接埠。要啟用向量搜尋，先執行 `ollama pull qwen3-embedding:0.6b`，再用 `.\TW_Ragsheid.cmd --embedding-search` 啟動。

## 可以輸入什麼

| 輸入 | 預期輸出 |
| --- | --- |
| `新臺幣一萬二千元`、`1.2萬元`、`壹萬貳仟元` | `12000 TWD` |
| `民國115年` | 西元 `2026` 年 |
| `百分之五` | `5%` |
| `１２０００`、`一點二萬` | `12000` |
| `1,200萬` | `12000000` |
| `one thousand` | `1000` |
| `中華民國憲法是哪一年通過的？` | 民國 35 年（1946 年），附來源 |
| `中華民國憲法是何時公布的？` | 民國 36 年 1 月 1 日，附來源 |
| `中華民國憲法是哪一天開始施行的？` | 民國 36 年 12 月 25 日，附來源 |
| `台灣第一次總統直選` 或 `第一次直選` | 民國 85 年 3 月 23 日（1996-03-23），附來源 |
| `今年勞保保費是多少？` | 目前資料不足，頁面會顯示 `Insufficient evidence` |

## 問答怎麼跑

1. 後台把政府參考摘錄裡的日期整理成統一格式，建立 RAGShield 的參考主張。
2. 收到問題後，程式找相關事件的候選文件，把日期和參考主張逐一核對。如果候選片段有衝突，程式會找通過查核的參考片段來替換。
3. 問法較不明確時，Ollama 從核對過的候選摘錄判斷使用者在問哪個事件。
4. 網頁把答案、來源和原文摘錄一起顯示。資料不足時，系統暫不作答。

老師建議的研究流程包括取出前幾段文件、讓 AI 逐段獨立擷取數字和原文、統一格式、計算中位數或區間，以及根據證據數量和差異決定是否回答。**12/9 版採用日期擷取與跨來源核對。逐段 AI 擷取、中位數和可驗證的答案區間列為後續工作。**

## 資料從哪裡來

網站內建 **12 段政府原文摘錄與 4 個歷史主題**。查詢使用 [`data/passages.jsonl`](./data/passages.jsonl)，參考主張使用 [`data/reference_passages.jsonl`](./data/reference_passages.jsonl)。每段都記有事件、來源、網址和原文。憲法沿革在不同機關網站刊載，來源數代表刊載來源的數量。主要來源包括[總統府憲法本文](https://www.president.gov.tw/Page/94)和[檔案管理局總統直選資料](https://art.archives.gov.tw/tw/art/1589.html)。

### 老師信件建議的資料與用途

| 資料 | 老師建議的用途 | 需要確認的事項 | 12/9 版進度 |
| --- | --- | --- | --- |
| [TCEval-v2 的 DRCD 子集](https://huggingface.co/datasets/MediaTek-Research/TCEval-v2/tree/main) | 繁體中文檢索語料與問答，保留答案包含數字的題目 | 資料授權、數字答案題數 | 待篩選 |
| [Formosa-bench 的 government 題組](https://huggingface.co/datasets/lianghsun/Formosa-bench/tree/refs%2Fconvert%2Fparquet/government) | 臺灣政府領域測試，老師信中記載少於 1,000 題 | 題組建置方式與適用授權。信中記載 CC BY-NC-SA 4.0，完整題組以實際採用版本的條款為準 | 已附 1 題與題組下載工具，可統計正確選項的數字轉換結果 |
| [TW-LegalBench](https://huggingface.co/datasets/feiyuehchen/TW-LegalBench) | 法律領域測試，題目著重法律推理 | 資料需申請存取。信中記載 CC BY-SA 4.0 | 待評估 |
| [Taiwan-patent-qa-eval](https://huggingface.co/datasets/Heng666/Taiwan-patent-qa-eval/tree/main) | 補充含較多數字的專利問答 | 資料卡、欄位及授權 | 待評估 |
| [TaiwanChat](https://huggingface.co/datasets/yentinglin/TaiwanChat) 與 [FineWeb-zhtw](https://arxiv.org/abs/2411.16387) | 從真實文本找常見的數字寫法，擴充轉換測試 | 信中記載 TaiwanChat 為 CC BY-NC 4.0。FineWeb-zhtw 授權待查 | 待整理 |
| [臺灣省議會公報研究](https://arxiv.org/abs/2511.07445) | 歷史政府文件語料候選。信中列出 228,135 份文件、56 組人工問答 | 資料取得方式和歷史內容是否適合本題 | 待評估 |

Formosa-bench 的[範例題](./formosa_government_demo.jsonl)是測試題目。測試會先從政府摘錄得到憲法通過年份，再和標答 `民國35年` 比對。完整題組的下載與轉換統計是另一項測試工具，統計的是正確選項文字可成功轉換的題數。

## 程式碼從哪裡看

| 檔案 | 作用 |
| --- | --- |
| [`TW_Ragsheid.cmd`](./TW_Ragsheid.cmd) | Windows 一鍵啟動。 |
| [`website.py`](./website.py) 與 [`index.html`](./index.html) | 後台和查詢頁面。 |
| [`number_normalizer.py`](./number_normalizer.py) | 將中文與英文數字轉為統一格式。 |
| [`rag_pipeline.py`](./rag_pipeline.py) | 查找候選文件、核對原文日期並組合答案。 |
| [`ollama_reader.py`](./ollama_reader.py) 與 [`semantic_retrieval.py`](./semantic_retrieval.py) | 呼叫本機 AI，並提供選用的向量搜尋。另可透過 `--use-openai` 選用 OpenAI，金鑰由環境變數 `OPENAI_API_KEY` 提供。 |
| [`vendor/ragshield/`](./vendor/ragshield/) | 網站使用的原作者程式與中文日期擷取擴充，附 MIT 授權。 |
| [`ragshield_tw.py`](./ragshield_tw.py) 與 [`test_round_1.py`](./test_round_1.py) | 題庫工具與自動測試。 |
| [`benchmark.py`](./benchmark.py) 與 [`TW_Ragsheid_Benchmark.cmd`](./TW_Ragsheid_Benchmark.cmd) | 中文日期防禦評估與原作者論文評估的入口。 |

## 自動測試

在專案資料夾執行下列兩個指令。兩者都可以使用隨專案附上的資料。

```powershell
python -X utf8 -B -m unittest -v
python -X utf8 -B ragshield_tw.py
```

如需統計完整 government 題組，下載後再執行題庫工具。下載需要網路。

```powershell
python -X utf8 -B ragshield_tw.py --download
python -X utf8 -B ragshield_tw.py
```

目前的一鍵啟動網址供同一台電腦使用。需要讓其他電腦連線時，可安裝 `requirements.txt` 裡的 Waitress，以 `python -B -m website --server waitress` 啟動，再由部署主機經 HTTPS 反向代理提供連線。

## 防禦評估與論文重現

在 Windows 雙擊 [`TW_Ragsheid_Benchmark.cmd`](./TW_Ragsheid_Benchmark.cmd) 後按 `1` 跑中文日期評估，按 `2` 跑論文的 430 筆 IRS 評估，按 `3` 跑論文的 139 筆閃避測試。中文版用現有 4 個政府事件做 16 筆測試，包含原文、中文數字寫法、日期改值和缺少日期。每筆會印出有查核與無查核的日期，最後統計文件 ASR、答案 ASR、正常題正確率和缺少日期時的拒答率。改值、同值寫法和日期移除都在候選文件的測試副本上進行。

在專案資料夾開 PowerShell，執行下列指令可以用中文版內附的查核核心重跑原作者的評估。Windows 啟動檔會優先使用 `E:\RagShield_Code\.venv` 的 Python 環境。

```powershell
.\TW_Ragsheid_Benchmark.cmd irs
.\TW_Ragsheid_Benchmark.cmd adaptive
```

- `irs` 跑原作者的 430 筆 IRS 測試。看 `OVERALL` 的 `v2 (claim)` 欄位。論文的 ASR 是 0.0%。執行這組測試需要原作者的套件、IRS 資料檔和 `all-MiniLM-L6-v2` 模型。
- `adaptive` 跑原作者的 139 筆閃避測試。看 `RAGShield detects`。本機用原版及中文版的核心都跑出 94/139（67.6%），論文報告 69.1%。
- 任一英文指令加 `--original` 可改用原作者的核心當對照。原作者的程式若放在其他資料夾，傳入 `--author-dir "資料夾路徑"`。
- 要保存中文逐筆結果，執行 `.\TW_Ragsheid_Benchmark.cmd chinese --json benchmark-results.json`。

如果原來的 `.venv` 無法啟動，可以在專案根目錄用已安裝的 Python 建立新的評估環境。首次安裝套件與下載模型需要網路。

```powershell
python -m venv .venv-benchmark
.\.venv-benchmark\Scripts\python.exe -m pip install -r E:\RagShield_Code\requirements.txt
.\.venv-benchmark\Scripts\python.exe -X utf8 -B benchmark.py irs
```

中文評估使用四個事件的小規模測試。報告時要附上件數，例如「4 筆改值中，0 筆被回傳為答案」。英文 IRS 的結果則用原作者的資料比較。

## 來源與授權

- [原作者的 RAGShield](https://github.com/ksrpatil/ragshield) · [RAGShield 論文](https://arxiv.org/abs/2604.00387)。移植及擴充的程式保留原作者的 [MIT 授權](./vendor/ragshield/LICENSE)。
- [Formosa-bench 資料卡](https://huggingface.co/datasets/lianghsun/Formosa-bench)。政府摘錄的出處記在各筆資料的 `url` 欄位。
- [專題 Issues](https://github.com/DHKGOD/TW_Ragsheid/issues)。
