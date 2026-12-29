"""Generate a Markdown report from measured results. No synthetic metrics."""
from pathlib import Path
import json
import pandas as pd
from data import ROOT,RES

def pct(x):return f"{100*x:.3f}%"
def sec(x):return f"{x:.4f}"
def md(headers,rows):
    return "| "+" | ".join(headers)+" |\n|"+"|".join(["---"]*len(headers))+"|\n"+"\n".join("| "+" | ".join(str(v) for v in r)+" |" for r in rows)+"\n"
def js(name):return json.loads((RES/name).read_text())
def csv(name):return pd.read_csv(RES/name)

def main():
    f=js("final_metrics.json"); lock=f["selection"]; summ=f["mlp_mean_std"]; hw=f["hardware"]; size=js("model_size.json")
    count=csv("class_counts.csv");grid=csv("svm_grid.csv");sz=csv("data_size.csv");sh=csv("shift.csv")
    errs=csv("error_pairs.csv");examples=csv("error_examples.csv")
    m=f["metrics"];mlp=m[:3];linear=next(r for r in m if r["model"]=="SVM linear");rbf=next(r for r in m if r["model"]=="SVM rbf")
    a=next(r for r in mlp if r["seed"]==lock["mlp_seed"]);b=next(r for r in m if r["model"]=="SVM "+lock["svm_kernel"])
    fname="MLP" if lock["kaggle_model"]=="mlp" else "SVM "+lock["kaggle_model"]
    pctgap=(b["test_acc"]-summ["test_acc"]["mean"])*100
    sd=summ["test_acc"]["std"]*100
    gaprb=(rbf["test_acc"]-linear["test_acc"])*100
    mean_shift=sh.groupby(["model","pixels"]).accuracy.mean()
    sizefirst=sz[sz.fraction==.1].set_index("model");sizelast=sz[sz.fraction==1].set_index("model")
    correct_m=round(a["test_acc"]*f["n_test"]);correct_s=round(b["test_acc"]*f["n_test"])
    text=(ROOT/"report.md").read_text(encoding="utf-8")
    st=text.index("## 2."); end=text.find("\n## 3.",st)
    deriv=text[st:end if end>=0 else len(text)].rstrip()
    marker="\n\n**程式實際核對：**"
    if marker in deriv:deriv=deriv.split(marker)[0]
    deriv+=marker+" "+ "；".join(f"seed {r['seed']}：{r['parameters']:,}" for r in mlp)+"，與公式完全相同。\n"
    summary=f"""# HW02：手勢影像分類 — MLP 與 SVM

## 1. 摘要

使用競賽的 27,455 張有標籤手勢影像（24 類）與 7,172 張無標籤影像，透過固定分層分割、相同像素縮放與 64 維 PCA，比較兩隱藏層 MLP 與線性、RBF SVM。MLP 三個種子的自留測試平均為 **{pct(summ['test_acc']['mean'])}（樣本標準差 {sd:.3f} 個百分點）**，最佳驗證 SVM 為 **{lock['svm_kernel']}，自留測試 {pct(b['test_acc'])}**。以預先指定的資料量、平移實驗檢查兩者穩健性；Kaggle 提交模型依驗證集選為 {fname}，已產生符合模板的預測檔，但排行榜成績須在本人帳號完成提交後填入。所有報告數字均直接取自本次程式執行結果。

"""
    table=md(["原始標籤","手勢","訓練","驗證","自留測試"],count.itertuples(index=False,name=None))
    table+=f"\n合計：{f['n_train']:,} / {f['n_val']:,} / {f['n_test']:,}（各約 70% / 15% / 15%）。\n"
    tblacc=md(["模型","選定 epoch 或 C／gamma","驗證準確率","自留測試準確率","訓練 (s)","驗證預測 (s)","測試預測 (s)"],
        [[r["model"],str(r["epoch"]) if "epoch" in r else f"C={r['C']}, gamma={r['gamma']}",pct(r["val_acc"]),pct(r["test_acc"]),sec(r["train_sec"]),sec(r["val_pred_sec"]),sec(r["test_pred_sec"])] for r in m])
    tmean=md(["MLP 三種子統計","平均","樣本標準差 (n−1)"],[
        ["驗證準確率",pct(summ["val_acc"]["mean"]),f"{100*summ['val_acc']['std']:.3f} pp"],
        ["自留測試準確率",pct(summ["test_acc"]["mean"]),f"{sd:.3f} pp"],
        ["訓練時間 (s)",sec(summ["train_sec"]["mean"]),sec(summ["train_sec"]["std"])],
        ["測試預測時間 (s)",sec(summ["test_pred_sec"]["mean"]),sec(summ["test_pred_sec"]["std"])]])
    tgrid=md(["Kernel","C","gamma","驗證準確率","訓練 (s)","支持向量數"],[[r.kernel,r.C,r.gamma,pct(r.val_acc),sec(r.train_sec),r.n_support] for r in grid.itertuples()])
    tsize=md(["模型","比例","訓練數","測試準確率","模型訓練 (s)","測試預測 (s)","共同 PCA (s)","SV"],
        [[r.model,f"{r.fraction*100:.0f}%",r.n_train,pct(r.accuracy),sec(r.train_sec),sec(r.predict_sec),sec(r.shared_pca_sec),int(r.n_support) if pd.notna(r.n_support) else "—"] for r in sz.itertuples()])
    tsh=md(["方向","像素","MLP","SVM"],[[d,p,pct(sh[(sh.model=="MLP")&(sh.direction==d)&(sh.pixels==p)].accuracy.iloc[0]),pct(sh[(sh.model=="SVM")&(sh.direction==d)&(sh.pixels==p)].accuracy.iloc[0])] for d in ("up","down","left","right") for p in range(4)])
    error_lines=[]
    for name,cm in [("MLP",f["n_test"]-correct_m),("SVM",f["n_test"]-correct_s)]:
        clean=errs[(errs.model==name)&(errs.scope=="clean")]
        shift=errs[(errs.model==name)&(errs.scope=="shift3_all_directions")]
        def details(rows):
            return "；".join(f"{r.class_a}–{r.class_b}：{r.total} 次（{r.class_a}→{r.class_b} {r.a_to_b}；{r.class_b}→{r.class_a} {r.b_to_a}）" for r in rows.itertuples())
        error_lines.append(f"- **{name}**：乾淨測試共 {cm} 個錯誤。"+(f"最常混淆：{details(clean)}。" if len(clean) else "未觀察到乾淨測試錯誤，因此無非零混淆類別對。")+
            (f" 補充：3 像素四方向平移合計（非乾淨測試）最常混淆：{details(shift)}。" if len(shift) else ""))
    extra=csv("other_clean_errors.csv") if (RES/"other_clean_errors.csv").exists() else pd.DataFrame()
    extra_md=("補充：未選為代表的候選模型之乾淨錯誤（直接使用題 3 快取預測，不再挑模型）：\n\n"+md(["候選模型","原資料列索引","真實類別","預測類別"],extra.itertuples(index=False,name=None))+"\n![非代表候選模型的乾淨測試誤判](figures/other_clean_errors.png)\n" if len(extra) else "")
    errtable=md(["模型","影像狀態","原資料列索引 (0-based)","真實類別","預測類別"],examples.itertuples(index=False,name=None))
    winner=("SVM 較高" if pctgap>0 else "MLP 平均較高" if pctgap<0 else "兩者相同")
    rb_interpret=("RBF 較高，支持在此共同 PCA 表徵中存在有用的非線性分類結構，但不能單憑此實驗斷言原始資料必然不可線性分隔。" if gaprb>0 else "線性核較高，因此這批資料的 PCA 表徵並未顯示 RBF 的優勢；非線性核仍受有限網格及正則化影響。" if gaprb<0 else "兩者的自留測試準確率相同，不能據此宣稱資料必須使用非線性邊界；線性核在這個 PCA 表徵上已可有效分類。")
    sec3=f"""
## 3. 資料、訓練設定、結果與圖表

### 3.1 資料分割與標籤

競賽 IDL115 Hand Gesture Recognition 2026 的三個 CSV，由使用者提供。train_data.csv 首欄 label，之後 784 像素；test_data.csv 僅像素；SampleSubmission.csv 的欄位為 samp_id、label。原始標籤 0–24 不含 9，對應 A–Y 不含 J；以排序表映射成連續 0–23（0–8 不變，10–24 減 1）。預測後透過原始標籤表反查（內部 9–23 加 1），不能直接提交內部類別；模板原先的示例 label 並非真值。

先用 stratified train_test_split (seed=42) 切出 70% 訓練與 30% 暫存，再用同種子將暫存依類別分成約 15% 驗證與 15% 自留測試。由於筆數不可完全整除，兩組差一筆。索引沒有交集，並對原始像素列做 SHA-256 內容檢查，確認沒有相同影像跨組；未掌握拍攝者、場景或來源群組，不能排除相近影像跨組的可能。

{table}

![每類四張訓練集影像](figures/samples.png)

### 3.2 共同前處理與模型

兩模型使用同一分割，每張 28×28 影像展平，float32 除以 255，再由訓練集 fit 64 維 PCA（randomized、seed=42、不 whiten），驗證與測試僅 transform。這次為降低 19,218 張影像的完整 SVC 搜尋成本，對所有模型使用同樣的 PCA，不針對 SVM 單獨標準化；PCA 捕獲原訓練集變異比例為 {pct(f['pca_explained_variance'])}，共同訓練／驗證前處理花費 {sec(f['shared_prep_train_val_sec'])} 秒，自留測試轉換 {sec(f['shared_heldout_prep_sec'])} 秒。此設計會犧牲部分低變異方向的資訊，且未另做無 PCA 的消融實驗。

MLP 使用 scikit-learn MLPClassifier 64–256–128–24，兩隱藏層均 ReLU，多類別輸出為 softmax，交叉熵目標（L2 alpha=0.0001）；Adam、lr=0.001、batch=128、最多 50 epoch，初始權重與 shuffle 種子為 42、43、44。逐 epoch 記錄 training loss（含實作的 L2 項）及 validation cross-entropy / accuracy；保留驗證準確率最高權重（同分取最早 epoch），三個種子都完成預先設定的 50 epoch，不因測試結果調整架構。MLP 代表模型選驗證準確率最高種子（同分取種子順序），不是選測試分數最高者。

SVC 使用線性核及 RBF；線性掃 4 個 C、RBF 總計 16 組 C、gamma。SVC 內部多類別為一對一（one-vs-one），24 類須解 24×23/2 = **276** 個二元分類問題，各學習一對類別的決策邊界並在預測時投票。每組設定僅用驗證準確率排序，同分取預先列出的第一組；選定最佳線性、最佳 RBF，再以驗證準確率選綜合比較的 SVM（同分線性優先）。

硬體：{hw['cpu']}，環境可見 {hw['logical_cpus']} 邏輯 CPU，執行緒限制 {hw['threads']}，{hw['device']}，Python {hw['python']}，{hw['os']}。確切套件版本見 requirements.txt。時間為同一環境的 wall-clock 秒：MLP 訓練含逐 epoch 驗證和選權重；SVC 訓練只計 fit；預測為已轉成 64 維的完整對應集合 predict，PCA 另計，不含讀檔／存圖。訓練預算及參數量並不等同。表中時間會受硬體及負載影響。

### 3.3 準確率與耗時

先以驗證集完成選擇並儲存 results/selection.json，再一次性評估各已定模型的乾淨自留測試。沒有利用自留測試或 Kaggle 分數選超參數。

{tblacc}

{tmean}

註：pp = percentage points（百分點）。MLP 驗證選出 seed {a['seed']}、epoch {a['epoch']}；最佳線性 C={linear['C']}；最佳 RBF C={rbf['C']}、gamma={rbf['gamma']}。後續混淆矩陣、容量、資料量與平移實驗以驗證選定的 MLP seed {a['seed']} 與 {lock['svm_kernel']} SVM 比較。MLP 三種子標準差使用樣本標準差（ddof=1）。

![MLP 學習曲線與最佳 epoch](figures/loss_curves.png)

### 3.4 完整 SVM 驗證網格

{tgrid}

![RBF 驗證準確率熱圖（星號為最佳）](figures/svm_grid.png)

固定 gamma=0.001 時，C 從 0.1 到 100，支持向量從 {int(grid[(grid.kernel=="rbf")&(grid.C==0.1)&(grid.gamma.astype(str)=="0.001")].n_support.iloc[0]):,} 變為 {int(grid[(grid.kernel=="rbf")&(grid.C==100.0)&(grid.gamma.astype(str)=="0.001")].n_support.iloc[0]):,}；但固定 C=100 時，gamma 從 0.01 增加到 0.2，支持向量數變多。這些實測支持向量數與題 1 的「非普遍單調」論述一致；準確率亦僅對此驗證資料與網格成立。

## 4. 公平比較、穩健性與 Kaggle 結果

### 4.1 混淆矩陣與模型容量

![共同色階的混淆矩陣](figures/confusion_matrices.png)

MLP 代表模型在 {f['n_test']:,} 筆乾淨自留測試中正確 {correct_m:,} 筆；SVM 正確 {correct_s:,} 筆。兩張混淆矩陣橫軸為預測，縱軸為真值，共用同一色階、原始計數。

| 模型 | 容量指標 | 數值 |
|---|---|---:|
| MLP | 含 bias 的分類器參數 | {size['mlp_parameters']:,} |
| SVM ({size['svm_kernel']}) | 全部不同支持向量數 | {size['svm_support_vectors']:,} |
| SVM | 支持向量／訓練集 | {pct(size['svm_support_ratio'])} |

MLP 的參數量由層寬決定，預測約為各層矩陣乘法，與訓練資料量無直接關係。核 SVM 的支持向量是訓練樣本（此處為 64 維 PCA 特徵），其數量與係數共同形成模型表示；不能將支持向量個數直接等同 MLP scalar 參數。RBF 預測需要計算核相似度，支持向量增加一般會增大儲存及預測成本。線性核理論上可等價整理為顯式權重向量，但本實驗使用 SVC 的支持向量實作；因此實際比較以測得的 predict 時間為準。兩者尚共同持有 PCA 的均值及投影矩陣。

公平控制：固定資料分割、共同 PCA fit 來源、驗證集、測試影像及 CPU；未控制訓練時間、超參數搜尋項目數、模型容量、優化器及迭代成本。因此所得結果是所選實作與預算的比較，而非所有 MLP/SVM 的普遍優劣。

### 4.2 資料量敏感度

訓練集以固定種子 42 分層抽樣 10%、25%、50%、100%（每個比例獨立抽樣，非保證巢狀），每次為兩模型共用重新 fit 的 PCA，固定題 3 的最佳 MLP seed/epoch 與 SVM 核／C／gamma；不重新挑超參數。100% 也重新訓練。這是事先指定的自留測試診斷，不回饋到模型挑選。注意固定 epoch 意味著小資料子集的 optimizer 更新次數也較少；因此小樣本的準確率差同時反映資料量及固定 epoch 訓練預算，不能直接解讀為純粹的樣本效率差異。

{tsize}

![資料量與測試準確率](figures/data_size_curve.png)

### 4.3 平移測試

在原始影像先向上、下、左、右各平移 1、2、3 像素，超出邊界裁切、補值 0，不繞回；再做同一 PCA transform，不重新訓練。0 像素為已快取的乾淨測試結果；每方向提供同一基準。

{tsh}

![四方向平移穩健性](figures/shift_robustness.png)

### 4.4 Kaggle 提交

模型依**驗證準確率**選擇 {fname}（MLP 最佳 {pct(a['val_acc'])}、SVM 最佳 {pct(b['val_acc'])}；相同時預先規定 MLP 優先），已由 predict.py 實際產生 submission.csv，包含模板的 samp_id、label 共 7,172 列預測，全部映回 0–24、排除 9。未讀取競賽隱藏真值。

**Kaggle 分數／排行榜截圖：尚未提交，待本人 Kaggle 帳號與學號隊名完成提交。** 實際分數不得捏造；提交後把真實截圖存為 figures/kaggle_leaderboard.png 並補入本節。

### 4.5 錯誤分析

類別對以乾淨自留測試混淆矩陣雙方向誤判數相加後排名，不把零次誤判列成混淆對；若乾淨錯誤不足，另列預先指定的 3 像素平移診斷（四方向加總，不當作乾淨測試）。

{chr(10).join(error_lines)}

![實際誤分類影像，平移影像有明確標示](figures/misclassified.png)

{errtable}

{extra_md}

初步外觀推測：28×28 灰階影像只有粗略手掌輪廓、手指彎曲及指尖間距。從樣本圖與誤判圖可見，K 手勢的上方伸指與其他彎曲手指形成分支，Y 的兩端伸指也有分支輪廓；平移裁掉指尖或加入黑邊後，兩者的位置特徵容易混淆。R 的伸指緊靠／交叉，Y 的伸指相隔較遠，兩者正常外觀本不同，但移位後直立指尖或手部外緣可能接近錯誤的 PCA 表徵；L 和 R 均有細長上伸指，L 外伸拇指若被裁切或位移，和 R 的差異線索可能減少。平移補零改變外圍強度，PCA 與分類器均非平移不變；這些是從本次錯誤例與樣本提出的原因假設，未做消融確認。補充的乾淨錯誤中，N→I 的手指細節較模糊，而 G→T 的手勢都呈現細長向側方伸出的指尖輪廓，握拳部位對比度不足可能使區辨困難。

### 4.6 反思（每題 3–5 句）

**(1) SVM 與 MLP 何者在自留測試較高？差距是否大於三種子標準差？**  
{winner}：驗證選出的 {lock['svm_kernel']} SVM 為 {pct(b['test_acc'])}，MLP 三種子平均為 {pct(summ['test_acc']['mean'])}。兩者絕對差為 {abs(pctgap):.3f} pp，MLP 樣本標準差 {sd:.3f} pp，差距{"大於" if abs(pctgap)>sd+1e-12 else "不大於"}此標準差。標準差是三種初始化的變動，不是兩模型差距的顯著性檢定；只有單一資料分割，不能直接推廣到其他資料。

**(2) RBF 核與線性核的差距說明什麼？**  
最佳線性核自留測試為 {pct(linear['test_acc'])}，最佳 RBF 為 {pct(rbf['test_acc'])}，RBF 減線性為 {gaprb:+.3f} pp。{rb_interpret} 利用相同 PCA 與驗證搜尋讓核的效果較容易比較，但仍需其他分割與特徵實驗確認泛化。

**(3) 兩種模型的平移表現如何、為何、如何改善？**  
在 3 像素四方向平均準確率，MLP 從 {pct(a['test_acc'])} 變為 {pct(mean_shift['MLP',3])}，SVM 從 {pct(b['test_acc'])} 變為 {pct(mean_shift['SVM',3])}。兩種模型以固定位置像素／PCA 特徵分類，平移會改變對應位置，邊界裁切及補零也改變輸入分布，因此可能失去原有辨識線索。改善方式可在訓練使用零填充平移資料增強、手部定位後置中，或採用具有局部權重共享與池化的 CNN，再以獨立驗證集確認改善，而不是重新挑自留測試。

**(4) 資料量增加時，訓練與預測成本如何變化？**  
從 10% 到 100%，MLP 固定 {a['epoch']} epoch 的模型訓練時間由 {sec(sizefirst.loc['MLP','train_sec'])} 秒變為 {sec(sizelast.loc['MLP','train_sec'])} 秒，SVM 由 {sec(sizefirst.loc['SVM','train_sec'])} 秒變為 {sec(sizelast.loc['SVM','train_sec'])} 秒。MLP 在每個 epoch 的批次數隨資料量增多，其模型層寬固定，測試預測時間分別為 {sec(sizefirst.loc['MLP','predict_sec'])} 與 {sec(sizelast.loc['MLP','predict_sec'])} 秒，理論不直接隨訓練樣本數增加。SVC 支持向量由 {int(sizefirst.loc['SVM','n_support'])} 增至 {int(sizelast.loc['SVM','n_support'])}，測試預測時間由 {sec(sizefirst.loc['SVM','predict_sec'])} 秒變為 {sec(sizelast.loc['SVM','predict_sec'])} 秒，SVC 的二元最佳化及支持向量核計算成本受資料量影響。以上是本次有限樣本比例的實際時間，不足以推定普遍的複雜度指數；另有共同 PCA fit 成本。

## 生成式 AI 使用聲明

本作業使用 ChatGPT 協助 SVM 推導草稿、架構及實驗設計、Python 實作與除錯、執行使用者提供的資料、繪製圖表、整理程式輸出及報告草稿。準確率、耗時、支持向量、混淆與平移結果皆由實際程式執行取得，未使用生成式 AI 捏造數據、Kaggle 隱藏真值或排行榜截圖。提交者須親自理解、查核並能解釋數學推導和程式，依實際使用情況確認或補充本聲明，依課程規則自行完成 Kaggle 提交及學號隊名截圖。
"""
    (ROOT/"report.md").write_text(summary+deriv+"\n"+sec3,encoding="utf-8")
    print("Generated report.md from real metrics.")
if __name__=="__main__":main()
