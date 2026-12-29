# HW02 可重現實驗說明

## 1. 資料取得（請勿提交原始 CSV）

使用本人 Kaggle 帳號，透過 LabTube、課堂或 e 學苑公告的邀請連結加入 **IDL115 Hand Gesture Recognition 2026**，同意競賽規則，並將 Team Name 改為學號。到 Data 分頁下載三個 CSV，放在：

```
hw02/data/train_data.csv
hw02/data/test_data.csv
hw02/data/SampleSubmission.csv
```

本專案使用使用者提供的競賽 CSV（同課程資料），未自行下載或公開原始資料；`hw02/.gitignore` 排除 `data/` 和大型模型權重。結果圖僅供本課程使用。請依課程規定使用私人 Repo。

## 2. 環境及重現指令

實測 Python 3.12.16，CPU，2 個 BLAS 執行緒。使用 scikit-learn（MLPClassifier、SVC），不用 PyTorch、不需 GPU 或付費服務。實際套件版本見 `../requirements.txt`；建議 Python 3.12（作業規定 3.9+，本次精確版本不承諾在 3.9 安裝）。

從 Repo 根目錄執行：

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell（替代上一行）：
# .venv\Scripts\Activate.ps1
python -m pip install -r hw02/requirements.txt

python hw02/code/data.py
python hw02/code/train.py --reproduce
python hw02/code/robustness.py
python hw02/code/predict.py
python hw02/code/report_results.py
```

如果是完全沒有已產生結果的新專案，`python hw02/code/train.py` 也可以。交付 ZIP 已附實際數據與圖，未附大型權重；`--reproduce` 用於以原本固定設定重建權重與結果，不是允許依自留測試結果修改設定。重新執行會覆寫結果，時間因硬體而異；若更改設定，應另開實驗，不能將自留測試或 Kaggle 成績當成調參依據。

## 3. 設定／公平性

- 原始手勢標籤為 0–24（無 9），字母 A–Y（無 J）。以排序後原始標籤表轉為 0–23，預測再反查。影像為 28×28 展平像素。
- 先分層抽出 30% 暫存，再將暫存分層平分；兩次種子均為 42。全部模型使用同一索引，不共享影像（程式驗證列索引及內容雜湊）。
- 共同前處理：像素除以 255，再使用僅從訓練集估計的 PCA 64 維（randomized solver，種子 42，無 whitening、無額外標準化）。採 PCA 是為降低完整 SVC 網格搜尋成本。資料量曲線在每個訓練子集重新 fit PCA，兩模型仍共用同一 PCA。
- MLP: 64–256–128–24、ReLU、softmax/交叉熵（scikit-learn 多類別 MLP 輸出內部實作）、Adam、lr=0.001、batch=128、L2 alpha=0.0001；50 epoch；種子 42、43、44（初始化與洗牌），只以驗證準確率最高的 epoch 選權重；相同準確率取先出現的 epoch/種子。
- SVC linear 掃 C = 0.1, 1, 10, 100；RBF 完整 4×4 網格 C 相同、gamma = 0.001, 0.01, 0.05, 0.2。固定順序，驗證準確率最高者為最佳，相同時取先出現者（跨核線性先）。SVC 24 類 one-vs-one 共 276 個二元問題。
- train.py 先保存 `selection.json` 鎖定超參數，再各對乾淨自留測試集評估一次。robustness.py 使用快取的乾淨預測產生混淆矩陣與錯誤分析；預先指定的平移及資料量測試不得用於重調參數。
- 資料量曲線固定最佳 MLP 種子、epoch 與最佳 SVM 超參數；各個比例以種子 42 分層抽樣（非刻意巢狀），100% 重新訓練，不以子集結果再選超參數。
- 平移是在原始 28×28 像素影像先補零移動，再以已 fit 的原始訓練集 PCA 轉換；不做 np.roll 繞回、不重新訓練。

## 4. 檔案與輸出

| 指令 | 主要輸出 |
|---|---|
| data.py | figures/samples.png、results/class_counts.csv、results/split_indices.npz |
| train.py | figures/loss_curves.png、figures/svm_grid.png、results/accuracy.csv、results/svm_grid.csv、results/final_metrics.json、results/selection.json、results/heldout_predictions.npz、checkpoints/*.joblib |
| robustness.py | figures/confusion_matrices.png、figures/data_size_curve.png、figures/shift_robustness.png、figures/misclassified.png、results/model_size.json、results/data_size.csv、results/shift.csv、results/error_pairs.csv、results/error_examples.csv，若其他候選存在乾淨錯誤另產生 figures/other_clean_errors.png、results/other_clean_errors.csv |
| predict.py | submission.csv（與 SampleSubmission.csv 相同欄位與樣本順序，原始標籤） |
| report_results.py | report.md §1、§3、§4 實驗結果，自動讀取真實結果檔，保留 §2 推導 |

圖表為英文避免不同系統缺中文字型；報告為繁體中文。若乾淨自留測試的誤分類不足 8 張，misclassified.png 將以真實平移失敗樣本補足，清楚標記來源；乾淨與平移錯誤表分列，不捏造錯誤。

## 5. Kaggle 與課程提交（需本人操作）

1. 確認 `submission.csv`（7172 列預測，不含 header），登入競賽、學號隊名。
2. 在 Competition 的提交頁上傳 `submission.csv`，等待實際分數，將包含學號隊名的排行榜截圖另存 `hw02/figures/kaggle_leaderboard.png`。
3. 在 report.md §4 補入真實 Kaggle 分數與截圖連結，確認生成式 AI 聲明符合自己實際使用範圍。**不因 Kaggle 分數改模型。**
4. 若已取得課程提供的結構檢查器，在個人 Repo 根目錄執行 `python tools/check_structure.py hw02` 並排除 FAIL（此工具由課程提供，不是本專案重製的同名工具）。
5. 依課程流程完成多次有意義的 commit、確認 git status 與 ignore、推送個人 Repo。最後 `git tag hw02-submit`、`git push origin hw02-submit` 並到 LabTube 登記。
6. ZIP 另附本次本機版本歷史 bundle 作為可選的工作紀錄，不代表已登入或推送個人課程 Repo。可用 `git clone hw02-history.bundle hw02-local` 檢視實際歷史，或將 hw02 目錄分階段納入自己的 Repo；不要把原始 data/ 推送到 GitHub。

## 6. 執行細節

SVC 訓練時間是 fit 呼叫的 wall-clock 秒，MLP 訓練時間含每 epoch 驗證、最佳權重選擇的 wall-clock 秒；兩者均 CPU，測試預測時間只計分類器 predict（共同 PCA 時間另外記錄）。不同軟體版本、BLAS、硬體可能造成細微差異。完整模型精度、時間、驗證網格與支持向量數均保存在 results/。
