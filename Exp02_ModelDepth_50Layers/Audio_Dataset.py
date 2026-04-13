import torch
from torch.utils.data import Dataset, DataLoader
import librosa
import numpy as np
from scipy.signal import hilbert


class DuDaDataset(Dataset):
    def __init__(self, mixed_path, beep_path, do_path, n_fft=2048, hop_length=512):
        """
        初始化資料集，讀取音檔並進行特徵轉換。
        """
        self.n_fft = n_fft
        self.hop_length = hop_length

        # 1. 讀取音檔 (為確保長度一致，使用相同的取樣率)
        self.mix_y, self.sr = librosa.load(mixed_path, sr=None)
        self.beep_y, _ = librosa.load(beep_path, sr=self.sr)
        self.do_y, _ = librosa.load(do_path, sr=self.sr)

        # 確保三個音檔長度完全一樣 (以 mix_y 為主)
        min_len = min(len(self.mix_y), len(self.beep_y), len(self.do_y))
        self.mix_y = self.mix_y[:min_len]
        self.beep_y = self.beep_y[:min_len]
        self.do_y = self.do_y[:min_len]

    def __len__(self):
        # 因為我們目前只有一組示範音檔，所以回傳 1
        # 如果你未來生成了 100 組，這裡就會是 100
        return 1

    def __getitem__(self, idx):
        # ---------------------------------------------------------
        # [步驟 A] 計算 STFT 頻譜圖 (作為基礎特徵)
        # ---------------------------------------------------------
        # 我們只取振幅 (Magnitude)，相位 (Phase) 留著最後還原聲音用
        mix_mag, _ = librosa.magphase(librosa.stft(self.mix_y, n_fft=self.n_fft, hop_length=self.hop_length))
        beep_mag, _ = librosa.magphase(librosa.stft(self.beep_y, n_fft=self.n_fft, hop_length=self.hop_length))
        do_mag, _ = librosa.magphase(librosa.stft(self.do_y, n_fft=self.n_fft, hop_length=self.hop_length))

        # 轉成對數尺度 (Log Scale)，幫助模型更容易看清細節
        mix_mag_db = librosa.amplitude_to_db(mix_mag, ref=np.max)

        # ---------------------------------------------------------
        # [步驟 B] 導入希伯特轉換 (提取包絡線作為輔助特徵)
        # ---------------------------------------------------------
        # 1. 對混合訊號做希伯特轉換，取絕對值得到瞬時振幅 (包絡線)
        analytic_signal = hilbert(self.mix_y)
        amplitude_envelope = np.abs(analytic_signal)

        # 2. 因為包絡線是 1D (時間軸)，而頻譜圖是 2D (頻率 x 時間)
        # 我們需要把包絡線「降採樣」到跟頻譜圖的時間幀數一樣多
        num_frames = mix_mag.shape[1]
        time_steps_audio = np.arange(len(amplitude_envelope))
        time_steps_frames = np.linspace(0, len(amplitude_envelope), num_frames)

        # 用內插法對齊時間軸
        env_aligned = np.interp(time_steps_frames, time_steps_audio, amplitude_envelope)

        # 3. 將 1D 的包絡線複製擴展成 2D，大小跟頻譜圖一模一樣
        env_2d = np.tile(env_aligned, (mix_mag.shape[0], 1))

        # ---------------------------------------------------------
        # [步驟 C] 組合 U-Net 的 Input 與計算 Target Mask (理想遮罩)
        # ---------------------------------------------------------
        # U-Net 輸入 (Channels=2, Freq, Time)
        # Channel 0: 混合音的 STFT 頻譜圖
        # Channel 1: 希伯特轉換包絡線
        x_input = np.stack([mix_mag_db, env_2d], axis=0)

        # 計算 Ideal Ratio Mask (IRM) - 這是 AI 要學習的「標準答案」
        # 公式：Beep 的能量 / (Beep 的能量 + Do 的能量)
        # 加上 1e-8 是為了防止分母為 0
        beep_mask = beep_mag / (beep_mag + do_mag + 1e-8)
        do_mask = do_mag / (beep_mag + do_mag + 1e-8)

        # U-Net 輸出目標 (Channels=2, Freq, Time)
        # Channel 0: Beep 的遮罩
        # Channel 1: Do 的遮罩
        y_target = np.stack([beep_mask, do_mask], axis=0)

        # 為了適應 U-Net 的池化層，將頻率軸從 1025 裁切至 1024 (去掉最頂部人耳幾乎聽不到的高頻邊緣)
        x_input = x_input[:, :-1, :]   # 變成 (2, 1024, 512)
        y_target = y_target[:, :-1, :] # 變成 (2, 1024, 512)

        # 轉成 PyTorch Tensor
        return torch.FloatTensor(x_input), torch.FloatTensor(y_target)


# --- 測試我們的 DataLoader ---
if __name__ == "__main__":
    # 建立 Dataset
    dataset = DuDaDataset("mix.wav", "beep_sample 1.wav", "do_sample 1.wav")

    # 取出一筆資料來檢查形狀
    x, y = dataset[0]

    print("✅ 資料處理成功！")
    print(f"👉 U-Net 輸入特徵 (X) 的形狀: {x.shape} (Channels, Frequency Bins, Time Frames)")
    print(f"👉 U-Net 目標遮罩 (Y) 的形狀: {y.shape} (Channels, Frequency Bins, Time Frames)")