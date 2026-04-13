# Audio Source Separation using U-Net: Depth Analysis (25 vs 50 Layers)

本專案旨在利用 U-Net 深度學習架構進行音訊盲源分離（Audio Source Separation）。目標是從混合音訊中，精準分離出**瞬態高頻音（Beep, Transient）**與**連續諧波音（Do, Sustained/Harmonics）**。

為探討模型架構對分離音質的影響，本專案實作了「模型深度」的控制變因實驗，並結合數位訊號處理（DSP）的頻譜殘差視覺化技術，客觀評估 25層 與 50層 網路的特徵萃取表現。

## 📁 Project Structure (專案架構)

```text
SideHustle_Auto/
├── Exp01_Baseline_25Layers/       # 基準模型：25層 U-Net
│   ├── Audio_Dataset.py           # 特徵工程 (STFT Spectrogram + Hilbert Envelope)
│   ├── unet_model.py              # DoubleConv 網路架構
│   ├── train.py                   # 模型訓練腳本
│   └── 05_inference.py            # 推論與音訊分離腳本
├── Exp02_ModelDepth_50Layers/     # 比較模型：50層 U-Net
│   ├── Audio_Dataset.py           
│   ├── unet_model.py              # 升級 QuadConv 以加深層數並避免池化維度崩潰
│   ├── train.py                   
│   └── 05_inference.py            
├── Generation of Spectrum.py      # 音訊視覺化 (STFT 頻譜圖生成)
├── 06_compare_models.py           # 客觀模型評估 (計算殘差與輸出差異比較圖)
└── README.md                      # 專案說明文件
```

## Experiment: 25 Layers vs. 50 Layers
本階段實驗將基礎的 25 層 U-Net 擴充至 50 層，檢驗更深層的網路是否能帶來更高解析度的音訊分離效果。

1. 訓練收斂表現 (Training Loss)
在相同的 Epoch (50) 與優化器設定下，兩者的 MSE Loss 收斂情況如下：

* Baseline (25 Layers): 收斂穩定，最終 Loss 降至 0.0279。

* Experiment (50 Layers): 收斂出現瓶頸，最終 Loss 停滯於 0.0356。

2. 聲學評估與頻譜殘差分析 (Acoustic & Spectrogram Analysis)
   由於人耳難以精確辨識細微的高頻失真，本專案開發 06_compare_models.py 腳本，將兩者的預測結果轉換為頻譜圖，並計算其絕對誤差進行視覺化診斷：

* 瞬態高頻音 (Beep): 殘差圖顯示，50 層模型在處理瞬態訊號邊緣時產生迷惘，於 1024 Hz 至 16384 Hz 中高頻段引入了高達 +20 到 +30 dB 的異常增益，導致分離音出現高頻雜訊。

* 連續諧波音 (Do): 50 層模型對連續音的泛音結構造成大面積污染，聽覺上產生明顯的機械音與金屬共鳴感。

* Root Cause Analysis (實驗結論): 實驗結果明確指出，在訓練樣本極度受限的情況下，盲目增加模型深度（從 25 到 50 層）並無法提升分離品質。過高的模型複雜度導致了嚴重的過度擬合，模型將無效的頻率特徵當作目標學習。針對單一或少量樣本的初步分離任務，25 層的 U-Net 架構為較佳的 Baseline。

## Future Work (未來優化方向)
基於上述分析結果，本專案接下來的研究規劃如下：

1. Data Augmentation & Synthetic Mixing: 開發隨機混音腳本，動態生成大量具備不同 SNR（訊噪比）與時間平移的訓練樣本，以解決過度擬合問題並釋放深層網路的潛力。

2. Time-Frequency Resolution Tuning: 調整 STFT 參數（如 n_fft 從 2048 降至 1024），測試海森堡測不準原理在時間與頻率解析度上的 Trade-off，尋找最適合瞬態與諧波混合音訊的最佳參數。

3. Feature Ablation Study: 移除 Hilbert 包絡線特徵，進行消融實驗，量化輔助特徵對模型收斂速度與分離品質的實際貢獻。

## How to Run (使用說明)
1. 環境安裝: 確保已安裝 PyTorch 及音訊處理相關套件：
```text
Bash
pip install torch librosa matplotlib numpy scipy
```
2. 執行訓練:
進入實驗資料夾，執行 train.py 進行訓練：
```text
Bash
cd Exp01_Baseline_25Layers
python train.py
```
3. 音訊推論:
執行推論腳本，模型將讀取 .pth 權重並輸出分離後的音檔：
```text
Bash
python 05_inference.py
```
4. 殘差分析 (客觀比較):
於根目錄執行比較腳本，將自動產生三合一頻譜差異圖，協助進行模型診斷：
```text
Bash
python 06_compare_models.py
```