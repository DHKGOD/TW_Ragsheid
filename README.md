# TW_Ragsheid

輔大資工畢業專題。我們以 RAGShield 為基礎，做一個能讀懂繁體中文數字的政府資料問答 Demo。

## 專案怎麼放

```text
website/     網頁資料夾，先留空
ragshield/   原作者的數值擷取與驗證核心，附 MIT 授權
data/        Formosa-bench 政府題組範例和完整題組連結
```

使用者從網頁輸入問題，主程式從 `data/` 讀取資料、處理數字，再把查到的結果和來源回傳給網頁。現在是分工用的起始版本。

## Round 1 分工

1. [做出能讀懂中文數字的辨識程式](https://github.com/DHKGOD/TW_Ragsheid/issues/1)，先讓 `一萬` 能轉成 `10000`。
2. [做網站查詢入口](https://github.com/DHKGOD/TW_Ragsheid/issues/2)，把網頁放在 `website/`。
3. [把 RAGShield 主程式整理到能跑](https://github.com/DHKGOD/TW_Ragsheid/issues/3)，串起數字辨識和政府題組。

## 來源

- [原版 RAGShield](https://github.com/ksrpatil/ragshield)，起始程式取自版本 `cb136ed`，沿用原作者的 MIT 授權。
  - `ragshield_v2_claim_extraction.py` 保留數值擷取、主張比對和時間核對核心。
  - `ragshield_v2_irs_extract.py` 是原作者的 IRS PDF 轉文字工具，使用 PyMuPDF。這次用的 Formosa-bench 已是 JSONL。
  - `requirements.txt` 是原作者的依賴清單。
- [Formosa-bench 政府題組](https://huggingface.co/datasets/lianghsun/Formosa-bench/blob/main/data/government.jsonl)。
