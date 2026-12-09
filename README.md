# Classifying-Outcomes-of-Engineering-Related-Civil-Judgments-in-Taiwan

臺灣工程民事判決結果分類之程式與重現資料包，詳細說明請見 [README.txt](README.txt)。

## 資料取得

本 repo 不含原始與判定資料，以下內容存放於私人 repo：

- `01_原始與判定資料`（8 個 `.csv`，即 `02_傳統機器學習`、`03_深度學習` 內 `.csv` 之來源）
- `04_資料判定程式`
- `06_複核表`

如需使用請email:superwilly1122@gmail.com，核准後將加為 collaborator。

取得後，將私人 repo 中之 `01_原始與判定資料`、`04_資料判定程式`、`06_複核表` 三個資料夾複製到本專案根目錄（`02_傳統機器學習` 之部分程式以 `../06_複核表/` 相對路徑讀取複核表），再將 8 個 `.csv` 複製一份到 `02_傳統機器學習` 與 `03_深度學習`：

```powershell
Copy-Item 01_原始與判定資料\*.csv 02_傳統機器學習\; Copy-Item 01_原始與判定資料\*.csv 03_深度學習\
```

```bash
cp 01_原始與判定資料/*.csv 02_傳統機器學習/ && cp 01_原始與判定資料/*.csv 03_深度學習/
```
