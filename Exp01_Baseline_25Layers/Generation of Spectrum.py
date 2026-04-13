import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import os


def generate_and_save_spectrogram(audio_path, save_path, title):
    """
    讀取音檔，計算 STFT，並將頻譜圖存成圖片。
    """
    # 1. 讀取音訊檔案
    # sr=None 代表保留原始取樣率（例如 44100 Hz 或 48000 Hz）
    y, sr = librosa.load(audio_path, sr=None)

    # 2. 設定 STFT 參數 (這裡呼應海森堡測不準原理的取捨)
    # n_fft: Window size (視窗大小)。數字越大，頻率解析度越高，時間解析度越低。
    # hop_length: 視窗滑動的步長。通常設為 n_fft 的 1/4 或 1/2。
    n_fft = 2048
    hop_length = 512

    # 3. 執行短時傅立葉轉換 (STFT)
    # stft 回傳的是複數矩陣，我們取絕對值得到振幅 (Magnitude)
    D = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))

    # 4. 將振幅轉換為分貝 (Decibels, dB) 尺度
    # 因為人耳對聲音大小的感知是對數的，轉成 dB 在視覺上特徵會更明顯
    D_db = librosa.amplitude_to_db(D, ref=np.max)

    # 5. 繪製並儲存頻譜圖
    plt.figure(figsize=(10, 6))
    librosa.display.specshow(D_db, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()

    # 儲存圖片
    plt.savefig(save_path)
    plt.close()
    print(f"✅ 成功生成並儲存：{save_path}")


# --- 執行區塊 ---
# 假設你的音檔放在與這個腳本同一個資料夾
audio_files = {
    "beep_sample 1.wav": "Beep Spectrogram (Transient/High Frequency)",
    "do_sample 1.wav": "Do Spectrogram (Sustained/Harmonics)",
    "mix.wav": "Mixed Spectrogram (U-Net Input)"
}

# 建立一個資料夾來放產生的圖片
output_dir = "spectrogram_records"
os.makedirs(output_dir, exist_ok=True)

for filename, title in audio_files.items():
    if os.path.exists(filename):
        save_filename = filename.replace(".wav", "_spectrogram.png")
        save_path = os.path.join(output_dir, save_filename)
        generate_and_save_spectrogram(filename, save_path, title)
    else:
        print(f"⚠️ 找不到檔案 {filename}，請確認檔名與路徑是否正確。")