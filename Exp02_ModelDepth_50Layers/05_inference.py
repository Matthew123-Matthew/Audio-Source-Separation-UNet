# 檔案名稱：05_inference.py
import torch
import librosa
import numpy as np
from scipy.signal import hilbert
from scipy.io import wavfile

# 匯入我們寫好的模型架構
from unet_model import UNet50


def separate_audio(mixed_audio_path, model_weight_path):
    print("🎧 開始進行音訊分離...")

    # 1. 載入訓練好的模型權重
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet50(in_channels=2, out_channels=2).to(device)
    model.load_state_dict(torch.load(model_weight_path, map_location=device))
    model.eval()  # 切換到推論模式 (非常重要，關閉 Dropout 或 BatchNorm 的更新)

    # 2. 讀取混合音檔與參數設定
    n_fft = 2048
    hop_length = 512
    y_mix, sr = librosa.load(mixed_audio_path, sr=None)

    # 3. 特徵萃取 (要跟 Dataset 裡的處理方式一模一樣)
    # 這裡除了振幅 (Magnitude)，我們還要保留相位 (Phase)！
    # 相位包含了聲音的時間細節，是最後把頻譜圖變回聲音的關鍵。
    mix_stft_complex = librosa.stft(y_mix, n_fft=n_fft, hop_length=hop_length)
    mix_mag, mix_phase = librosa.magphase(mix_stft_complex)
    mix_mag_db = librosa.amplitude_to_db(mix_mag, ref=np.max)

    # 計算希伯特包絡線
    analytic_signal = hilbert(y_mix)
    amplitude_envelope = np.abs(analytic_signal)
    num_frames = mix_mag.shape[1]
    time_steps_audio = np.arange(len(amplitude_envelope))
    time_steps_frames = np.linspace(0, len(amplitude_envelope), num_frames)
    env_aligned = np.interp(time_steps_frames, time_steps_audio, amplitude_envelope)
    env_2d = np.tile(env_aligned, (mix_mag.shape[0], 1))

    # 組合輸入特徵並裁切至 1024
    x_input = np.stack([mix_mag_db, env_2d], axis=0)
    x_input = x_input[:, :-1, :]  # 裁掉第 1025 個頻段

    # 轉換成 PyTorch Tensor，並加上 Batch 維度 (變成 1, 2, 1024, frames)
    x_tensor = torch.FloatTensor(x_input).unsqueeze(0).to(device)

    # 4. 讓 AI 預測遮罩 (Mask)
    with torch.no_grad():  # 推論時不需要計算梯度，節省記憶體
        predicted_masks = model(x_tensor)

    # 將預測結果從 GPU/CPU 拿回 Numpy 陣列
    # predicted_masks 形狀為 (1, 2, 1024, frames)，我們把它降維成 (2, 1024, frames)
    masks_np = predicted_masks.squeeze(0).cpu().numpy()
    beep_mask = masks_np[0]
    do_mask = masks_np[1]

    # 5. 補回第 1025 個頻段 (補 0 即可)，以便進行反傅立葉轉換
    # np.pad 的意思是：上方補 0 行，下方補 1 行，左邊補 0 行，右邊補 0 行
    beep_mask_padded = np.pad(beep_mask, ((0, 1), (0, 0)), mode='constant')
    do_mask_padded = np.pad(do_mask, ((0, 1), (0, 0)), mode='constant')

    # 6. 套用遮罩並還原聲音 (關鍵的 DSP 步驟！)
    # 預測出來的振幅 = 原始混合音振幅 * AI給的遮罩
    # 然後再乘回原本的複數「相位 (Phase)」
    separated_beep_stft = (mix_mag * beep_mask_padded) * mix_phase
    separated_do_stft = (mix_mag * do_mask_padded) * mix_phase

    # 執行反短時傅立葉轉換 (ISTFT)
    y_beep_separated = librosa.istft(separated_beep_stft, hop_length=hop_length)
    y_do_separated = librosa.istft(separated_do_stft, hop_length=hop_length)

    # 7. 儲存音檔
    def save_wav(filename, audio_array):
        # 避免爆音的簡單正規化
        normalized = np.int16((audio_array / np.max(np.abs(audio_array))) * 32767)
        wavfile.write(filename, sr, normalized)

    save_wav("separated_beep.wav", y_beep_separated)
    save_wav("separated_do.wav", y_do_separated)

    print("✅ 分離完成！快去聽聽看 separated_beep.wav 和 separated_do.wav")


if __name__ == "__main__":
    separate_audio("mix.wav", "unet50_duda_weights.pth")