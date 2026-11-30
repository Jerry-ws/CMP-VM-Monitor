# CMP-VM-Monitor — CMP 虛擬量測與量測抽樣

[English](README.en.md)

量測站是晶圓廠的瓶頸，不可能每片都量。虛擬量測（Virtual Metrology, VM）用機台感測資料預測每片晶圓的結果，但耗材磨損、更換耗材後就會失準；工程師也很難判斷什麼時候該相信它，哪幾片該送去實際量測。

本專案用 PHM 2016 的真實 CMP 資料，在**量測預算有限、量測結果延遲回報**的條件下，比較三類 VM 模型：LightGBM 加 EWMA 偏差校正（本系統）、表格基礎模型 TabPFN v2，以及 NIST 2025 年發表的線上高斯過程（OGP-style 重做）。每個模型都輸出 MRR 預測值與 90% 預測區間。

## 核心成果

10% 量測預算、量測結果延遲 10 片回報，5 個起點的平均：

| 方法 | RMSE（全部） | RMSE（保養後 20 片內） | 90% 區間實際涵蓋率 |
|---|---|---|---|
| 完全不量，只靠 VM | 8.20 | 8.32 | – |
| NIST OGP-style，變異數抽樣 | 7.24 | 8.71 | 90.1% |
| NIST OGP-style，固定抽樣 | 6.66 | 8.24 | 88.3% |
| NIST OGP-style，固定抽樣 + 本系統 EWMA | 6.21 | 6.62 | 89.1% |
| 保養後就量（規則版） | 5.75 | 5.66 | 90.7% |
| **LightGBM + EWMA（本系統）** | **5.29** | 5.84 | 91.8% |
| **TabPFN v2 + EWMA** | **4.97** | **5.17** | 92.0% |
| 參考：每片都量（LightGBM，同樣延遲 10 片） | 4.57 | 4.12 | 89.7% |

![測試結果](docs/img/test_results.png)

- 本系統只量 10%，就取得「每片都量」約 80% 的 RMSE 改善：(8.20 − 5.29) ÷ (8.20 − 4.57)。
- 和保養後就量的規則版相比，RMSE 低 8%（p = 0.017），誤報從 43 次降到 15 次。5% 預算時差距更大：誤報 8 次對 104 次。
- TabPFN v2 在 3–10% 預算下顯著優於 LightGBM（RMSE 低 6–13%）；20% 和 1% 預算時沒有觀察到顯著差異。
- NIST OGP-style 在所有預算下都顯著較差（p < 0.001）；即使加上相同的 EWMA 偏差校正，仍比本系統高 0.93。

## 系統架構

```mermaid
flowchart TD
    A["PHM 2016 CMP 資料<br/>2,821 片、75 個特徵、3 組腔體"] --> B["<b>時間順序重播</b><br/>只用已回報的量測值"]
    B --> C["<b>VM 模型</b><br/>LightGBM + EWMA<br/>TabPFN v2（動態 context）<br/>NIST OGP-style（外部基準）"]
    C --> D["<b>MRR 預測</b><br/>+ 90% 預測區間"]
    D --> E{"<b>要不要量？</b><br/>固定抽樣<br/>或依不確定度抽樣"}
    E -- 量 --> F["量測站<br/>10 片後回報"]
    F -. 實際值 .-> C
    D --> G["評估與儀表板<br/>RMSE、涵蓋率、誤報、推論時間"]
```

## 資料與實驗設計

**資料**：PHM Society 2016 Data Challenge 的 CMP 資料，是一台研磨機的真實感測紀錄，每片晶圓都有研磨移除率（MRR）的量測值，包含訓練集與主辦單位公布的測試、驗證答案。

- 清掉 4 筆異常標籤（> 4000）和 4 筆時間戳錯誤後，剩 2,821 片。
- 分成 3 組腔體分別處理：腔體 1–3 的 A 段（MRR 約 151）、腔體 4–6 的 A 段（約 73）、B 段（約 80）。
- 每片的感測訊號整理成 75 個特徵：壓力、轉速、研磨液流量的統計量，耗材使用量，以及距離上次更換耗材的片數。耗材更換（修整器、研磨頭膜片、研磨墊）從使用量計數器歸零判斷。
- 原始下載連結已失效，`src/download.py` 從 Wayback Machine 的存檔下載並比對雜湊值。資料不隨本專案散布。

**時間順序重播**：

- 前 20–30% 當作每片都量過的歷史資料，其餘依加工時間逐片重播。5 個起點（20%、22.5%、25%、27.5%、30%）各跑一次。
- 被送去量測的晶圓，真實值在 10 片之後才回報。這個延遲是實驗假設，不是實際量測站的紀錄。
- 沒被量的晶圓，模型完全看不到真實值，只在事後評分時使用。`tests/test_no_leak.py` 檢查模型在每個時間點只拿得到已回報的量測值（延遲 0、10、30 片都測）。
- 規格界限資料沒有提供，用歷史資料每組的中位數 ± 3 個穩健標準差代替，用來計算誤報次數。

**統計檢定**：

- 同一預算下比較兩個方法，用配對 block bootstrap：每 50 片一個區塊，兩個方法重抽同樣的區塊，重抽 2,000 次。
- 抽樣策略與消融實驗用 5 個起點的配對 t 檢定。

## 方法

**VM 模型（LightGBM）**：3 個 LightGBM 模型取平均，作為基礎預測 $f(x_t)$。每 200 片用已回報的量測值重新訓練一次。

**EWMA 偏差校正**：每組腔體 $g$ 各自追蹤一個偏差 $b_g$。晶圓 $j$ 的量測值 $y_j$ 回報時更新：

```math
b_g \leftarrow (1-\lambda)\,b_g + \lambda\,\bigl(y_j - f(x_j)\bigr), \qquad \lambda = 0.3
```

```math
\hat y_t = f(x_t) + b_g
```

拿掉這一步，RMSE 從 5.29 升到 6.56，是本系統效果的主要來源。

**90% 預測區間**：區間寬度依偏差的不確定度 $P_g$ 調整，再用 adaptive conformal prediction 校正實際涵蓋率。

- 每過一片晶圓，偏差的不確定度增加 $q$；遇到修整器或研磨頭更換再加 $J$。
- 量測值回報時用 Kalman 增益縮小：

```math
K = \frac{P_g}{P_g + R_t}, \qquad P_g \leftarrow (1-K)\,P_g
```

- 預測的尺度：

```math
\sigma_t = \sqrt{P_g + R_t}, \qquad R_t = \sigma_n^2 + s_t^2
```

  $s_t$ 是 3 個模型預測值的標準差。$q$、$J$、雜訊變異數 $\sigma_n^2$ 都從歷史資料殘差的 variogram 估計。
- 區間半寬取該組最近 60 個標準化殘差 $|y_j-\hat y_j|/\sigma_j$ 的 $(1-\alpha_t)$ 分位數：

```math
h_t = Q_{1-\alpha_t}\!\left(\left\{\tfrac{|y_j-\hat y_j|}{\sigma_j}\right\}\right)\cdot \sigma_t
```

- 每回報一片，依有沒有落在區間內調整 $\alpha_t$（目標 $\alpha = 0.1$，步長 $\gamma = 0.01$）：

```math
\alpha_t \leftarrow \mathrm{clip}\Bigl(\alpha_t + \gamma\,\bigl(\alpha - \mathbf 1[\,|y_j-\hat y_j| > h_j\,]\bigr),\ 0.01,\ 0.5\Bigr)
```

**TabPFN v2 的動態 context**：TabPFN 不更新模型權重，而是把已回報的量測值放進 context，直接預測：

```math
\hat y_t = f_{\mathrm{TabPFN}}(x_t \mid \mathcal C_t) + b_g
```

```math
\mathcal C_t = \mathcal H \cup \{(x_j, y_j) : j \in \mathcal M,\ j + 10 \le t\}
```

$\mathcal H$ 是歷史資料，$\mathcal M$ 是已送去量測的晶圓。context 每 20 片重建一次，其餘部分（EWMA、預測區間、抽樣）和 LightGBM 版本完全相同。

**抽樣**：三組腔體各自每隔固定片數量一片，例如 10% 預算就是每 10 片量 1 片。

## 模型比較：TabPFN v2

| 量測預算 | 20% | 10% | 5% | 3% | 1% |
|---|---|---|---|---|---|
| LightGBM + EWMA（本系統） | 4.97 | 5.29 | 5.56 | 6.30 | 6.57 |
| TabPFN v2 + EWMA | 4.92 | **4.97** | **5.16** | **5.51** | 6.81 |
| 差異 | 未觀察到顯著差異 | **−6%** | **−7%** | **−13%** | 未觀察到顯著差異 |

- TabPFN 在 3–10% 預算下有明顯優勢，1% 預算時反而略差（不顯著）。各預算的區間涵蓋率都在 90% 以上。
- 依機台狀態挑選 context 的版本，在保養後最好。保養後只給 1 筆新量測值時，保養後 RMSE 4.85，LightGBM 5.51（p = 0.003）。
- TabPFN 量 5% 和 LightGBM 量 10% 沒有觀察到顯著差異（5.16 vs 5.29，p = 0.22），但這不是等效性證明，而且 TabPFN 的區間比較寬（23.5 vs 19.8）。
- 推論時間：TabPFN 每片約 75 ms，需要 GPU（RTX 4060 筆電版，顯存不到 1 GB）；LightGBM 約 7 ms。

<details>
<summary>TabPFN 完整結果（三種 context 設計）</summary>

| 預算 | 版本 | RMSE | 保養後 RMSE | 涵蓋率（全部／保養後） | 和 LightGBM 的差 [95% CI] | p |
|---|---|---|---|---|---|---|
| 20% | 全部已回報量測值 | 4.92 | 4.97 | 0.900 / 0.930 | −0.05 [−0.20, +0.10] | 0.57 |
| | 只用近期量測值 | 5.35 | 6.24 | 0.905 / 0.900 | +0.38 [+0.12, +0.67] | 0.001 |
| | 依機台狀態挑選 | 5.14 | 4.90 | 0.899 / 0.919 | +0.17 [−0.01, +0.34] | 0.058 |
| 10% | 全部已回報量測值 | **4.97** | **5.17** | 0.920 / 0.933 | **−0.31 [−0.50, −0.12]** | < 0.001 |
| | 只用近期量測值 | 5.61 | 6.71 | 0.924 / 0.909 | +0.32 [−0.03, +0.70] | 0.086 |
| | 依機台狀態挑選 | 5.19 | 5.31 | 0.914 / 0.924 | −0.09 [−0.27, +0.09] | 0.34 |
| 5% | 全部已回報量測值 | **5.16** | 5.52 | 0.937 / 0.961 | **−0.40 [−0.65, −0.15]** | 0.001 |
| | 只用近期量測值 | 5.94 | 7.51 | 0.934 / 0.915 | +0.39 [+0.04, +0.74] | 0.029 |
| | 依機台狀態挑選 | 5.33 | 5.47 | 0.935 / 0.959 | −0.23 [−0.47, +0.01] | 0.058 |
| 3% | 全部已回報量測值 | **5.51** | 5.91 | 0.953 / 0.970 | **−0.80 [−1.09, −0.50]** | < 0.001 |
| | 只用近期量測值 | 6.55 | 8.24 | 0.940 / 0.922 | +0.25 [−0.18, +0.68] | 0.27 |
| | 依機台狀態挑選 | **5.50** | **5.71** | 0.949 / 0.965 | **−0.81 [−1.08, −0.50]** | < 0.001 |
| 1% | 全部已回報量測值 | 6.81 | 6.52 | 0.964 / 0.991 | +0.23 [−0.15, +0.64] | 0.26 |
| | 只用近期量測值 | 8.33 | 9.29 | 0.946 / 0.957 | +1.76 [+1.29, +2.21] | < 0.001 |
| | 依機台狀態挑選 | 6.35 | **5.88** | 0.970 / 0.985 | −0.23 [−0.56, +0.14] | 0.23 |

「依機台狀態挑選」：從同組腔體挑 200 片，一定包含該組最近 30 筆量測值，其餘挑耗材使用量和距離保養片數最接近的。原始資料：`results/tabpfn_*.csv`。
</details>

## 外部基準：NIST OGP-style

Han 等人（IEEE TSM 2025）在同一份 PHM 2016 資料上提出線上高斯過程（OGP）VM，搭配依預測變異數決定是否量測的動態抽樣。作者沒有公開程式碼，這裡依論文文字重做，放進同一個重播、同樣 10 片延遲、同樣 5 個起點。這是 OGP-style 實作，不是完整重現。

| 量測預算 | 20% | 10% | 5% | 3% | 1% |
|---|---|---|---|---|---|
| LightGBM + EWMA（本系統） | **4.97** | **5.29** | **5.56** | **6.30** | **6.57** |
| OGP，固定抽樣 | 6.39 | 6.66 | 7.39 | 7.97 | 9.33 |
| OGP，固定抽樣 + EWMA | – | 6.21 | – | – | – |
| OGP，變異數抽樣（量測比例對齊預算） | 7.05 | 7.24 | 8.08 | 8.86 | 9.77 |
| OGP，論文設定 t = 0.8（實際量測比例） | 8.42（18.3%） | 8.43（9.5%） | 8.93（4.9%） | 8.87（3.2%） | 9.54（1.4%） |

- **所有預算、所有版本都顯著較差**（p < 0.001）。加上 EWMA 只量 10% 這一格。
- **官方資料切分下的 GP 基準驗證**：在標籤充足、沒有延遲的官方切分上，GP 和 LightGBM 相當（MSE 8.8–10.1 vs 8.8–9.7），所以落後不是因為 GP 實作得太弱。可能的原因是線上設定下標籤少又延遲，GP 對保養後的變化適應不足：保養後 RMSE 8–10.5，本系統 5–7。
- **抽樣選擇偏差**：依變異數挑選的晶圓多半不典型（這些晶圓的 RMSE 8.61，未量測的 7.08），把它們拿來更新模型，可能反而降低整體表現；而且最長有 411 片沒有量測。這是可能的解釋，不是因果證明。
- GP 本身的 90% 區間只涵蓋 75–84%，保養後 61–77%；接上本系統的 adaptive conformal 後提高到 86–91%。
- 換用 Matern kernel 沒有觀察到顯著差異（p = 0.20），三組共用一個 GP 更差，所以維持每組一個 GP。

<details>
<summary>與論文設定的差異</summary>

| 項目 | 論文 | 本專案 |
|---|---|---|
| 輸入特徵 | Table I 列出的重要特徵（完整清單無法確認） | 耗材使用量、距離耗材更換片數、歷史資料中和 MRR 最相關的 10 個特徵，以及同組最近一次量測值 |
| Kernel | SE，單一長度尺度 | 每個輸入各自一個長度尺度（ARD）加白雜訊 |
| 量測延遲 | 無 | 10 片 |
| 超參數更新 | 每批或每幾批 | 每 200 片 |
| 抽樣門檻 | 預測變異數的第 t 百分位，t ≈ 0.8 | t = 0.8 的版本另列；主要比較的版本把門檻調到實際量測比例等於預算 |
| 比較對象 | EWMA、KF、BARX 等線性方法，兩組資料 | LightGBM、TabPFN，三組資料、5 種預算、5 個起點 |

論文在它的設定下（沒有量測延遲、和線性方法比較）結論成立；在本專案的設定下沒有重現這個優勢。原始資料：`results/ogp_*.csv`、`results/ogp_benchmark.json`。
</details>

## 抽樣策略與消融實驗

<details>
<summary>各種抽樣策略（10% 預算）</summary>

| 抽樣策略 | 實際量測比例 | RMSE | 區間涵蓋率 | 誤報 |
|---|---|---|---|---|
| 完全不量 | 0% | 8.20 | – | – |
| **各組固定抽樣（本系統）** | 10.0% | **5.29** | 91.8% | **15** |
| 依漂移速度分配預算 | 9.8% | 5.27 | 91.2% | 17 |
| 挑最不確定的晶圓 | 10.9% | 5.32 | 91.7% | 25 |
| 隨機 | 10.1% | 5.54 | 91.7% | 28 |
| 保養後就量（規則版） | 8.5% | 5.75 | 90.7% | 43 |
| 每片都量 | 100% | 4.57 | 89.7% | 19 |

規則版在 10% 預算只用了 8.5%；在 15% 預算實際用到 13.3% 時，RMSE 5.36 仍比本系統的 10% 差。15% 和 20% 預算時，兩者沒有觀察到顯著差異。量測每延遲 10 片，RMSE 大約增加 0.4–0.5。
</details>

<details>
<summary>消融實驗（10% 預算）</summary>

| 版本 | RMSE | 和本系統的差 | p | 涵蓋率（全部／保養後） |
|---|---|---|---|---|
| 本系統 | 5.29 | – | – | 91.8% / 92.7% |
| 不做偏差校正 | 6.56 | +1.27 | 0.002 | 90.6% / 91.9% |
| EWMA 權重 0.1 | 5.71 | +0.42 | 0.004 | |
| EWMA 權重 0.5 | 5.24 | −0.05 | 0.10 | |
| 用 Kalman filter 取代 EWMA | 5.34 | +0.05 | 0.39 | |
| 依漂移速度分配預算 | 5.27 | −0.02 | 0.73 | |
| 區間寬度固定 | 5.29 | 0 | – | 88.5% / **83.8%** |

區間寬度如果不隨「多久沒校正」變寬，保養後的涵蓋率會掉到 84%。原始資料：`results/main.csv`、`results/ablation.csv`、`results/delay.csv`。
</details>

## 研究發現與負面結果

這些嘗試沒有帶來改善，但說明了方法選擇的理由：

- **自適應抽樣與強化學習的可行性**：用動態規劃算出事後最佳的量測時機（`src/headroom.py`），即使事先知道漂移何時發生，10% 預算下也只比固定抽樣好 11–23%。依漂移速度分配、Kalman filter、挑最不確定的晶圓、拉格朗日前瞻法（`src/lookahead.py`）都沒有拿到這段空間（改善約 0%）。在現有特徵下，目前實驗沒有顯示引入強化學習的充分效益；比較可能有幫助的是能提前反映漂移的訊號，例如 FDC 特徵。
- **挑最不確定的晶圓**：會產生抽樣選擇偏差，把偏差校正帶歪。本系統的版本和 NIST OGP 的變異數抽樣都有這個現象。
- **TabPFN 只用近期量測值**：丟掉歷史資料後，幾乎所有預算都變差。
- **TabPFN 加 EWMA 是重複校正**：EWMA 對 LightGBM 不可少，對 TabPFN 沒有幫助，因為 context 已經包含最新的量測值。只用近期資料和依機台狀態挑選的兩個版本，拿掉 EWMA 甚至略好（p ≈ 0.04–0.06）。
- **隨機切分過於樂觀**：官方切分下 LightGBM 的 MSE 是 9.73（RMSE 3.12），但依時間順序重播、每片都量時 RMSE 是 4.57。

## 監控儀表板

Streamlit 監控頁面，有四個分頁：

- **Line monitor**（產線監控）：每組腔體的 VM 預測、90% 預測區間、量測點、耗材更換點、目前狀態
- **Policy comparison**（抽樣比較）：各抽樣策略在不同預算下的 RMSE
- **Validation**（驗證）：消融實驗、量測延遲的影響
- **Model comparison**（模型比較）：LightGBM、TabPFN、OGP 的比較表、95% 信賴區間與結論摘要

![儀表板畫面](docs/img/app.jpg)

```powershell
streamlit run app/dashboard.py
```

另有 REST API（`uvicorn app.api:app`）：`/groups`、`/groups/{group}`、`/wafers/{id}`、`/summary`。

## 限制

- 只有一份資料、一台機台，方法是看著這份資料設計的。
- 5 個起點的測試區間大量重疊，不是 5 份獨立資料；bootstrap 假設每 50 片的區塊彼此獨立。
- 報告了多組檢定，p 值沒有做多重比較校正。
- 量測延遲固定 10 片，沒有模擬量測站的排隊與成本。
- MRR 經過主辦單位縮放，沒有物理單位；規格界限是用歷史資料估的。
- 超出規格的事件只有 15 次、多半是單片，偵測率的數字太少，不拿來比較方法。
- NIST OGP 是依論文文字重做的版本，特徵和抽樣門檻的細節可能和原作者不同。
- 全部是離線重播，還沒有在產線上使用。

## 環境與重現

Python 3.12，套件版本見 `requirements.txt`。主系統和 OGP 只需要 CPU（測試環境：i7-13620H、16 GB RAM）。TabPFN 使用 TabPFN 10.3.0 與公開的 v2 權重、PyTorch 2.14.1（CUDA 12.6），測試環境為 RTX 4060 筆電 GPU（8 GB）。

```powershell
pip install -r requirements.txt
python src/download.py               # 下載資料（約 11 MB）
python src/data.py                   # 原始感測資料 → 每片一列
python src/features.py               # 清理、分組、耗材更換事件
python tests/test_no_leak.py         # 檢查模型只拿得到已回報的量測值
python src/benchmark.py              # 官方切分的檢查
python src/experiment.py main        # 抽樣策略 × 預算 × 5 個起點（約 4 分鐘）
python src/experiment.py ablation    # 消融實驗
python src/experiment.py delay       # 量測延遲
python src/headroom.py               # 事後最佳上限
python src/lookahead.py              # 拉格朗日前瞻法
python src/figures.py
python src/plot_readme.py            # README 的圖
```

TabPFN（`pip install -r requirements-tabpfn.txt`，約 2.5 小時）和 OGP（約 1.5 小時）：

```powershell
powershell -File scripts/run_tabpfn.ps1; python src/tabpfn_exp.py report
python src/ogp_benchmark.py; powershell -File scripts/run_ogp.ps1; python src/ogp_exp.py report
```

主要程式：`src/stream.py`（時間順序重播、VM、偏差校正、預測區間、抽樣）、`src/tabpfn_exp.py`、`src/ogp_exp.py`、`src/headroom.py`、`app/`（儀表板與 API）。

## 參考文獻

- PHM Society 2016 Data Challenge: Wafer CMP. [Call for participation](https://phmsociety.org/wp-content/uploads/2016/05/PHM16DataChallengeCFP.pdf)
- Han, X., Miller, M., Moyne, J., Vogl, G. W., Penkova, A., & Jia, X. (2025). A comparative study of semiconductor virtual metrology methods and novel algorithmic framework for dynamic sampling. *IEEE Transactions on Semiconductor Manufacturing*, 38(2), 232–239. [doi:10.1109/TSM.2025.3531920](https://doi.org/10.1109/TSM.2025.3531920)
- Hollmann, N., et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature*, 637, 319–326.
- Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *NeurIPS 34*.
