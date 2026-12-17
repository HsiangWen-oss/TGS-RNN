# TGS-RNN 技術報告

TGS-RNN 是針對不規則時間序列的獨立研究與工程專案。模型以 PyTorch 實作，將狀態轉移係數寫成當前觀測及時間間隔的函數，沿時間軸用平行掃描合成這些轉移。模型以 CfC [1] 的時間門控為設計起點，並提供複數旋轉、因果捲積與可學習的初始狀態。

## 從 LTC 到 CfC

先從 Liquid Time-constant Networks（LTC）[5] 的初值問題出發。令 $x(t)$ 為隱藏狀態，$I(t)$ 為輸入，$\omega_\tau$ 為可學習的衰減率，$A$ 為控制驅動目標的參數，$f_\theta$ 為神經網路。

$$
\frac{dx(t)}{dt}
=-\bigl[\omega_\tau+f_\theta(x(t),I(t))\bigr]x(t)
 +A f_\theta(x(t),I(t)).
\tag{1}
$$

在單神經元、單輸入且無自連接的假設下，$f_\theta$ 只依賴 $I(t)$，因此方程對 $x(t)$ 為一階線性。

$$
\frac{dx(t)}{dt}
= -\bigl[\omega_\tau+f_\theta(I(t))\bigr]x(t)+A f_\theta(I(t)).
\tag{2}
$$

接著做對稱化，令 $a(t)=\omega_\tau+f_\theta(I(t))$，並將驅動項改為 $A a(t)$。

$$
\frac{dx(t)}{dt}=-a(t)x(t)+A a(t).
\tag{3}
$$

積分因子及代入後的解為

$$
\mu(t)=\exp\!\left(\int_0^t a(s)\,ds\right),
\tag{4}
$$

$$
x(t)=x(0)e^{-\int_0^t a(s)\,ds}
+A\int_0^t e^{-\int_s^t a(v)\,dv}a(s)\,ds.
\tag{5}
$$

令

$$
q(s)=\int_s^t a(v)\,dv,\qquad dq=-a(s)\,ds,\qquad q(t)=0.
\tag{6}
$$

式 (5) 的積分項可用變數代換計算。代入 $q(0)=\omega_\tau t+\int_0^t f_\theta(I(s))\,ds$ 後得到

$$
\begin{aligned}
x(t)
&=x(0)e^{-q(0)}-A\int_{q(0)}^0 e^{-q}\,dq \\
&=x(0)e^{-q(0)}+A(1-e^{-q(0)}) \\
&=(x(0)-A)e^{-\omega_\tau t}
  e^{-\int_0^t f_\theta(I(s))\,ds}+A .
\end{aligned}
\tag{7}
$$

實際序列通常只有離散的觀測。$f_\theta$ 是非線性的，當 $t>0$ 時，先對輸入取時間平均再套用網路，一般會得到不同的結果。

$$
\int_0^t f_\theta(I(s))\,ds
\ne t\,f_\theta\!\left(\frac{1}{t}\int_0^t I(s)\,ds\right).
\tag{8}
$$

分段常數近似把每一筆輸入維持到下一次觀測，與零階保持的概念相同。設觀測時間為

$$
0=\tau_0<\tau_1<\cdots<\tau_{n-1}<\tau_n=\infty .
\tag{9}
$$

對 $s\in[\tau_i,\tau_{i+1})$ 取 $I(s)=\gamma_i$。當 $\tau_k\le t<\tau_{k+1}$ 時，積分由完整區間與當前區間的矩形面積組成。$k=0$ 時，求和項為零。

$$
\int_0^t f_\theta(I(s))\,ds
=f_\theta(\gamma_k)(t-\tau_k)
+\sum_{i=0}^{k-1}f_\theta(\gamma_i)(\tau_{i+1}-\tau_i).
\tag{10}
$$

代回式 (7)，得到分段常數輸入下的解。

$$
\begin{aligned}
S(t)&=f_\theta(\gamma_k)(t-\tau_k)
+\sum_{i=0}^{k-1}f_\theta(\gamma_i)(\tau_{i+1}-\tau_i),\\
x(t)&=(x(0)-A)e^{-\omega_\tau t}e^{-S(t)}+A.
\end{aligned}
\tag{11}
$$

接著使用 CfC [1] 的近似閉式解，以 $f_\theta(I(t))t$ 近似積分項，並乘上 $f_\theta(-I(t))$ 因子。

$$
\widetilde{x}(t)=(x(0)-A)
e^{-\left[\omega_\tau t+f_\theta(I(t))t\right]}
f_\theta(-I(t))+A .
\tag{12}
$$

在 CfC 的近似推導中，非線性函數值介於 0 與 1，所得誤差上界為
$\lvert x(t)-\widetilde{x}(t)\rvert\le \lvert x(0)-A\rvert e^{-\omega_\tau t}$，其中 $t\ge 0$。CfC 的可訓練更新以 sigmoid 為門控。令 $z_t=[x_{t-1},I(t)]$，可將更新寫成下式，其中 $f,g,h$ 共享同一個 backbone。

$$
\begin{aligned}
\alpha^{\mathrm{CfC}}_t&=\sigma\!\left(-f(z_t)\odot\Delta t_t\right),\\
x_t&=\alpha^{\mathrm{CfC}}_t\odot g(z_t)
+(1-\alpha^{\mathrm{CfC}}_t)\odot h(z_t).
\end{aligned}
\tag{13}
$$

## TGS-RNN 模型公式

TGS-RNN 的設計動機來自式 (7)。以當前輸入的值近似這段區間內的輸入，可先得到下列指數更新形式。

$$
\begin{aligned}
x(t)\approx{}&x(0)e^{-[\omega_\tau+f_\theta(I(t))]t}\\
&+A\left(1-e^{-[\omega_\tau+f_\theta(I(t))]t}\right).
\end{aligned}
\tag{14}
$$

記 $u_t=I(t)$。將區間起點改為 $x_{t-1}$、區間長度改為 $\Delta t_t$，並選用 sigmoid 門控及候選 MLP，定義 TGS-RNN 的實數更新。

$$
\begin{aligned}
d_t &= f_\theta(u_t),\qquad v_t=h_\psi(u_t),\\
\alpha_t &= \sigma(-d_t\odot\Delta t_t),\\
x_t &= \alpha_t\odot x_{t-1}+(1-\alpha_t)\odot v_t .
\end{aligned}
\tag{15}
$$

`dyn_net` 與 `h_net` 是兩個獨立 MLP，最後一層皆為線性輸出。前一個狀態直接乘上門值，$d_t$ 和 $v_t$ 由當前輸入計算。這使狀態轉移係數能在掃描前先行求出。

**複數旋轉。** 啟用旋轉時，`dyn_net` 的輸出分成衰減率與角度兩半。依歐拉公式可將旋轉寫為

$$
R_t=e^{i\phi_t}=\cos(\phi_t)+i\sin(\phi_t).
\tag{16}
$$

複數狀態更新為

$$
x_t=(\alpha_t R_t)\odot x_{t-1}+(1-\alpha_t)\odot v_t .
\tag{17}
$$

每個複數單元的實部及虛部共用一個實數門值。程式把全部實部放在前半、虛部放在後半，因此實數寬度 $H$ 必須為偶數。

**因果捲積。** 旋轉開啟時，對 $[u,\Delta t]$ 做左補零捲積與激活，取得局部特徵 $c_t$。無偏置的線性投影修正角度，得到 $\phi_t=\phi_t^{\mathrm{MLP}}+W_c c_t$，其中 $W_c$ 以零初始化。原始觀測仍直接輸入衰減及候選網路，時間間隔乘在式 (15) 的衰減率上。

**可學習初始狀態。** 零向量經旋轉仍為零。

$$
e^{i\phi}\cdot 0=0 .
\tag{18}
$$

因此在固定零初始狀態下，必須先由候選項寫入非零資訊，後續的旋轉才會作用在非零狀態上。模型預設以零初始化共享向量 $p$，並將它與其他參數一起訓練。

$$
x_0=p,\qquad p\in\mathbb{R}^{H}.
\tag{19}
$$

這個設計增加 $H$ 個可學習參數，並保留仿射遞迴結構。在初步的不規則 XOR 實驗中，可學習的初始狀態有改善收斂的情況。

## 架構圖

```mermaid
flowchart TD
    U["觀測 u"] --> D["dyn_net：衰減率／選用的旋轉角"]
    U --> V["h_net：候選狀態"]
    U --> C["選用的因果捲積"]
    DT["時間間隔 Δt"] --> G["Sigmoid 時間門控"]
    D --> G
    DT --> C
    C --> R["選用的旋轉與角度修正"]
    D --> R
    R --> A["Affine 轉移 A、B"]
    G --> A
    V --> A
    A --> S["Hillis–Steele 掃描或循序更新"]
    P["共享初始狀態或明確傳入 h0"] --> S
    S --> H["完整狀態序列及最後狀態"]
    H --> O["外部任務輸出層"]
```

## 平行掃描

先考慮逐元素仿射遞迴 $x_t=a_t x_{t-1}+b_t$。以下以乘號省略的方式表示逐元素乘法。

$$
x_t=a_t x_{t-1}+b_t .
\tag{20}
$$

展開前三個時點可看出係數合成的規律。

$$
x_1=a_1x_0+b_1.
\tag{21}
$$

$$
x_2=a_2(a_1x_0+b_1)+b_2=a_2a_1x_0+a_2b_1+b_2.
\tag{22}
$$

$$
\begin{aligned}
x_3 &=a_3(a_2a_1x_0+a_2b_1+b_2)+b_3\\
&=a_3a_2a_1x_0+a_3a_2b_1+a_3b_2+b_3.
\end{aligned}
\tag{23}
$$

式 (20) 的形式在逐步合成後仍成立。先作用 $(a_1,b_1)$，再作用 $(a_2,b_2)$，所得轉移為 $(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,a_2b_1+b_2)$。兩種三步分組都得到式 (23) 的係數，因此合成滿足結合律 [2, 3]。

在式 (15) 的實數模型中，定義

$$
A_t=\sigma(-f_\theta(u_t)\odot\Delta t_t)=\alpha_t,
\tag{24}
$$

$$
B_t=(1-\alpha_t)\odot h_\psi(u_t).
\tag{25}
$$

核心便可寫成

$$
x_t=A_t\odot x_{t-1}+B_t.
\tag{26}
$$

啟用旋轉後取 $A_t=\alpha_t R_t$，逐元素實數乘法改為逐元素複數乘法。角度可由因果捲積修正，兩個係數仍可在遞迴前求出，式 (26) 保持不變。核心以 Hillis–Steele 的方式將每輪步距加倍，得到各時間點的前綴轉移。每個狀態特徵的理論深度為 $O(\log T)$，總工作量為 $O(T\log T)$。Blelloch 掃描的總工作量則為 $O(T)$。實際速度受序列長度、張量配置及核心啟動成本影響，短序列可能用循序計算更快。

`activation="silu"` 控制兩個 MLP 的隱藏層，`causal_activation="silu"` 控制捲積輸出。完整介面、預設值及形狀見 [README](../README.md#architecture)。在 $\Delta t=0$ 時，時間門值為 0.5。呼叫端需準備缺失值、遮罩、最後有效位置與任務輸出層。跨分段傳遞 `h_last` 時，下一段的因果捲積重新從左補零開始。

## 實驗紀錄

以下是本研究的實驗結果。TGS-RNN 的結果是清除舊快取後，用 `TGSRNN` 重新訓練取得的。整理發布版時沒有重跑完整實驗。

### Dense XOR

輸入為二進位序列，目標為判斷序列中 1 的個數是奇數或偶數。Dense 版本逐位置提供輸入，原始間隔為 1。下表為單次實驗結果。

| 模型 | Loss | Accuracy |
|---|---:|---:|
| CfC | 0 | 1 |
| TGS-RNN | 0.6933 | 0.5 |
| TGS-RNN + Rotation | 0 | 1 |

### 不規則 XOR

事件編碼記錄位元變化和經過的間隔。例如 `1001110` 轉成 `(1,1), (0,1), (1,2), (0,3)`。下表為單次實驗結果。

| 模型 | Loss | Accuracy |
|---|---:|---:|
| CfC | 0.016 | 0.995 |
| TGS-RNN + Rotation | 0.65 | 0.54 |
| TGS-RNN + Rotation + Conv | 0 | 1 |

現行程式使用各自的 dense 與 event 快取，並在讀取原始間隔後除以 `pad_size` 一次。

### PhysioNet 2012

任務是以 ICU 不規則時間序列預測住院死亡，使用 4,000 筆 Set A 訓練，另以 4,000 筆 Set B 評估 AUROC。載入器以 Set A 建立正規化統計，模型輸入含 41 個資料特徵及其遮罩。資料來源為 [PhysioNet/CinC Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/)。

| 模型 | AUROC |
|---|---:|
| CfC | 0.8403 ± 0.0013 |
| TGS-RNN | 0.8422 ± 0.0012 |

模型每次都重新初始化，表中的 AUROC 為五次訓練的彙整結果。現行兩個模型的輸入時間步對齊方式有差異。TGS-RNN wrapper 會移除介面額外補上的前置零列，CfC wrapper 則把該列傳入時間迴圈，使取用的間隔索引偏移一格。TGS-RNN 的讀出索引也假設有觀測的時點連續排列在序列開頭。

### Person Activity（HAR）

使用 UCI 的穿戴式定位資料辨識活動。現行流程以長度 50、步距 25 的視窗切分序列，依視窗隨機分成 80/20 的訓練與測試資料。[UCI Localization Data for Person Activity](https://doi.org/10.24432/C57G8X)

| 模型 | Train Loss | Train Accuracy | Test Loss | Test Accuracy | Train Time (s) |
|---|---:|---:|---:|---:|---:|
| CfC | 0.2037 ± 0.0228 | 0.9293 ± 0.0077 | 0.5223 ± 0.0396 | 0.8444 ± 0.0084 | 827.2 ± 37.1 |
| TGS-RNN | 0.1778 ± 0.0035 | 0.9398 ± 0.0015 | 0.3806 ± 0.0178 | 0.8639 ± 0.0071 | 193 ± 1 |

這組實驗用 5 個不同的 seed，表中列出平均值與標準差。兩個 trainer 都會在發現負時間差時穩定排序，並同步重排觀測、遮罩和標籤。TGS-RNN 使用原值與遮罩，CfC 使用 forward fill 的值與遮罩。視窗有重疊，同一受試者的相鄰片段可能分別進入訓練集和測試集，因此結果限於這個視窗切分下的表現。

### Toy Periodic 軌跡重建

實驗合成方式源自 Latent ODE [4]。每條軌跡抽取 30 個不規則觀測點，模型以這些位置的數值和遮罩重建整條軌跡。下表為單次實驗結果。

| 模型 | Train MSE | Test MSE | Train Time (s) | Kernel Size |
|---|---:|---:|---:|---:|
| CfC | 0.018 | 0.0229 | 303.83 | — |
| TGS-RNN + Rotation + Conv | 0.0617 | 0.0674 | 84.25 | 2 |
| TGS-RNN + Rotation + Conv | 0.0162 | 0.0194 | 82.51 | 64 |

訓練時間涵蓋整個訓練迴圈，包括每輪評估與 checkpoint 儲存。

四組實驗的執行方式見 [README](../README.md#experiments)。Person Activity 與 PhysioNet 以本專案依官方資料格式實作的載入器執行。[第三方聲明與資料集授權](../THIRD_PARTY_NOTICES.md)

## 驗證環境

整理時使用 Windows、Python 3.12.2、PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、PyTorch Lightning 2.6.1、TorchMetrics 1.9.0、NumPy 1.26.4、Matplotlib 3.8.3 與 scikit-learn 1.4.1.post1。CUDA 驗證使用 NVIDIA GeForce RTX 3050 Ti Laptop GPU。XOR 的 TensorFlow baseline 以 TensorFlow 2.16.1、Keras 3.2.0 在 CPU 執行。

核心自測通過。PyTorch XOR 在 CPU 與 CUDA 完成單輪訓練與評估，兩種模式的完整合成資料也通過快取生成、重新載入與正規化檢查。TensorFlow CfC 在 CPU 完成兩種 XOR 模式的小樣本訓練與評估。Toy Periodic 的 TGS-RNN 在 CUDA 以 kernel 2 和 64 各完成一輪，兩個週期模型也在僅含發布候選檔案的乾淨副本中完成 CPU 短測。這些是可執行性測試，完整實驗尚未在本次發布整理中重現。

## 參考文獻

1. Hasani et al. Closed-form Continuous-time Neural Networks. *Nature Machine Intelligence*, 2022. [DOI](https://doi.org/10.1038/s42256-022-00556-7)
2. Martin and Cundy. Parallelizing Linear Recurrent Neural Nets Over Sequence Length. *ICLR*, 2018. [arXiv](https://arxiv.org/abs/1709.04057)
3. Hillis and Steele. Data Parallel Algorithms. *Communications of the ACM*, 1986. [DOI](https://doi.org/10.1145/7902.7903)
4. Rubanova, Chen, and Duvenaud. Latent ODEs for Irregularly-Sampled Time Series. *NeurIPS*, 2019. [arXiv](https://arxiv.org/abs/1907.03907)
5. Hasani et al. Liquid Time-constant Networks. *AAAI*, 2021. [arXiv](https://arxiv.org/abs/2006.04439)
