# TW_Ragsheid

輔大資工畢業專題。我們以 RAGShield 為基礎，做一個能讀懂繁體中文數字的政府資料問答 Demo。

## Round 1 要做什麼

1. **數字正規化**：把「一萬」、「1.2 萬元」、民國年份和英文數字轉成統一格式。
2. **接政府題庫**：用 Formosa-bench 的 government 題組，讓 RAGShield 讀正確選項，再統計有幾題的數字能成功轉換。
3. **做試用網頁**：讓老師輸入數字或問題，頁面顯示結果和資料來源。

請到 Issues 選一項，做完時留一個可以試跑的例子或畫面。

## 參考資料

- [原版 RAGShield](https://github.com/ksrpatil/ragshield)
- [Formosa-bench 政府題組](https://huggingface.co/datasets/lianghsun/Formosa-bench/blob/main/data/government.jsonl)
