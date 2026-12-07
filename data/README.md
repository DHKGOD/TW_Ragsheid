# 政府文件與測試題庫

| 檔案 | 在專案裡的用途 |
| --- | --- |
| `passages.jsonl` | 網站搜尋的政府原文摘錄。 |
| `reference_passages.jsonl` | 啟動網站時建立 RAGShield 參考主張的資料。 |
| `../formosa_government_demo.jsonl` | Formosa-bench 資料卡上的一題政府題目，供程式測試。 |

兩份摘錄檔目前各有 12 段資料，內容相同。每行是一筆 JSON，包含 `topic`、`source_id`、`title`、`url` 和 `text`。`url` 是原文出處。查詢和模型輸出不會寫回參考檔。

要下載完整政府題組，在專案根目錄執行 `python -X utf8 -B ragshield_tw.py --download`，檔案會存成根目錄的 `government.jsonl`。每行一題，`answer` 欄位的 A、B、C、D 對應同一列的選項文字。執行 `python -X utf8 -B ragshield_tw.py` 可以統計正確選項中可轉成數字的題數。 [Formosa-bench 資料卡](https://huggingface.co/datasets/lianghsun/Formosa-bench)

老師建議的其他資料來源及各自用途請見[專案 README](../README.md)。
