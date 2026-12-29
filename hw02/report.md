# HW02：手勢影像分類 — MLP 與 SVM

## 1. 摘要

實驗結果將由實際執行後填入。

## 2. 軟間隔 SVM 對偶推導與 MLP 參數計算

### 2.1 原始問題與拉格朗日函數

先考慮二元分類 $y_i\in\{-1,+1\}$，令特徵映射為 $\phi(x_i)$、決策值為 $w^T\phi(x_i)+b$。希望間隔大（即 $\|w\|$ 小），又允許少量間隔違規。引入非負鬆弛變數 $\xi_i$，軟間隔原始問題為

$$
\min_{w,b,\xi}\;\frac12\|w\|^2+C\sum_i\xi_i,\qquad C>0,
$$

$$
1-\xi_i-y_i(w^T\phi(x_i)+b)\le0,\qquad -\xi_i\le0.
$$

第一組不等式要求正確類別的帶符號決策值至少為 $1-\xi_i$，第二組保證不會透過負的違規量降低目標。對兩組不等式分別引入非負乘數 $\alpha_i,\mu_i$，將限制加入目標：

$$
L=\frac12w^Tw+C\sum_i\xi_i
+\sum_i\alpha_i[1-\xi_i-y_i(w^T\phi(x_i)+b)]
-\sum_i\mu_i\xi_i.
$$

對固定乘數求原始變數的最小值。由駐點條件：

$$
\frac{\partial L}{\partial w}=w-\sum_i\alpha_i y_i\phi(x_i)=0
\Rightarrow w=\sum_i\alpha_i y_i\phi(x_i).
$$

這表示最終法向量由訓練資料的特徵加權組合構成；零乘數的資料不貢獻法向量。

$$
\frac{\partial L}{\partial b}=-\sum_i\alpha_i y_i=0
\Rightarrow \sum_i\alpha_i y_i=0.
$$

截距 $b$ 不受正則化，故其線性項係數必須為零，否則對 $b$ 取下確界會得到負無限大。這個等式就是正、負類別的乘數總量平衡條件。

$$
\frac{\partial L}{\partial \xi_i}=C-\alpha_i-\mu_i=0
\Rightarrow \mu_i=C-\alpha_i.
$$

因為 $\alpha_i,\mu_i\ge0$，所以 $0\le\alpha_i\le C$；$C$ 是每筆資料對偶係數的上限。

### 2.2 消去原始變數

將拉格朗日函數重排：

$$
L=\tfrac12 w^Tw-w^T\sum_i\alpha_i y_i\phi(x_i)
-b\sum_i\alpha_i y_i+\sum_i\alpha_i+\sum_i\xi_i(C-\alpha_i-\mu_i).
$$

利用上述三個駐點條件，最後兩個含 $b$、$\xi_i$ 的項消失；$w$ 的兩項合成 $-\frac12\|w\|^2$。將 $w$ 的表示代回：

$$
\inf_{w,b,\xi} L
=\sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_j y_i y_j
\langle\phi(x_i),\phi(x_j)\rangle.
$$

內積以核函數 $k(x_i,x_j)=\langle\phi(x_i),\phi(x_j)\rangle$ 取代，無須顯式建立高維特徵。原始問題是凸二次最佳化，且取 $w=b=0,\xi_i=2$ 可滿足嚴格不等式，因此 Slater 條件成立、強對偶成立。最大化上述下界即得到

$$
\boxed{\max_{\alpha}\sum_i\alpha_i-\frac12\sum_{i,j}\alpha_i\alpha_j y_i y_j k(x_i,x_j)}
$$

$$
\text{s.t.}\quad 0\le\alpha_i\le C,\qquad \sum_i\alpha_i y_i=0.
$$

### 2.3 KKT 與樣本位置

互補鬆弛條件為

$$
\alpha_i[y_i f(x_i)-1+\xi_i]=0,\quad
\mu_i\xi_i=(C-\alpha_i)\xi_i=0,
$$

其中 $f(x)=w^T\phi(x)+b$。由原始可行性與 $C>0$ 得：

| 乘數 | 推論 | 位置 | 支持向量 |
|---|---|---|---|
| $\alpha_i=0$ | $\mu_i=C>0\Rightarrow\xi_i=0$，所以 $y_if(x_i)\ge1$ | 間隔外，退化時也可能恰在間隔上 | 否 |
| $0<\alpha_i<C$ | 兩乘數都正，故 $\xi_i=0$ 且 $y_if(x_i)=1$ | 恰在間隔邊界上 | 是 |
| $\alpha_i=C$ | $\mu_i=0$ 且 $y_if(x_i)=1-\xi_i\le1$ | $\xi_i=0$ 在間隔上；$0<\xi_i<1$ 在間隔內且分類正確；$\xi_i=1$ 為決策邊界；$\xi_i>1$ 誤分類 | 是 |

因此支持向量是 $\alpha_i>0$ 的所有樣本，含間隔上的自由支持向量與達到上限的支持向量。不能將 $\alpha_i=C$ 一概視為誤分類。

### 2.4 決策函數與截距

把駐點所得的 $w$ 代入決策值，得

$$
f(x)=\sum_i\alpha_i y_i k(x_i,x)+b,\qquad \hat y=\operatorname{sign}(f(x)).
$$

當 $\alpha_i=0$ 時該項為零，所以預測只需使用支持向量。對自由支持向量 $0<\alpha_s<C$，KKT 給出 $y_s f(x_s)=1$，因 $y_s^2=1$，可得

$$
b=y_s-\sum_i\alpha_i y_i k(x_i,x_s).
$$

數值上可將所有自由支持向量算出的 $b$ 平均，降低浮點誤差。若無自由支持向量，則須利用 KKT 不等式求可行截距範圍，而非直接套用平均公式。

### 2.5 超參數與偏差–變異數

- $C$ 增大：違規成本變高，模型更努力貼合訓練資料，通常間隔較窄、偏差較低而變異數可能增加。$C$ 較小則接受更多違規，偏好較大間隔、較平滑的分類，偏差可能增加。
- RBF 核 $k(x,z)=\exp(-\gamma\|x-z\|^2)$：$\gamma$ 大時影響範圍較局部，決策邊界可更曲折，過擬合風險較高，常需要更多局部支持向量；$\gamma$ 小時影響範圍較廣，邊界較平滑且可能欠擬合。
- 支持向量數並非必然對 $C$ 或 $\gamma$ 單調：小 $C$ 可能使更多點在間隔內（$\alpha_i=C$），大 $C$ 可能讓某些點離開間隔，也可能為貼合複雜邊界增加支持向量；過小或過大 $\gamma$ 均可能使支持向量增多。應以驗證集與實測支持向量數確認，不用測試集挑參數。

### 2.6 MLP 參數（含 bias）

實際使用 PCA 的 64 維共同特徵，架構固定為 64–256–128–24（兩層 ReLU；輸出為 24 類 softmax，交叉熵）。全連接層的權重矩陣有 $d_{in}d_{out}$ 個元素，每個輸出神經元另有一個 bias，故每層為 $(d_{in}+1)d_{out}$。

| 層 | 計算 | 參數數 |
|---|---:|---:|
| 64 → 256 | $64\times256+256$ | 16,640 |
| 256 → 128 | $256\times128+128$ | 32,896 |
| 128 → 24 | $128\times24+24$ | 3,096 |
| 合計 | $16,640+32,896+3,096$ | 52,632 |

PCA 是另行由訓練資料估計的共用前處理，不列入 MLP 可訓練的分類器參數。程式以 `sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)` 核對。
