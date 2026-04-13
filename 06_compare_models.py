# 檔案名稱：06_compare_models.py
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def compare_spectrograms(audio1_path, audio2_path, title1, title2, save_name):
    # 1. 讀取音檔
    try:
        y1, sr = librosa.load(audio1_path, sr=None)
        y2, _ = librosa.load(audio2_path, sr=sr)
    except FileNotFoundError as e:
        print(f"⚠️ 找不到檔案: {e}")
        return

    # 確保長度一致以便相減
    min_len = min(len(y1), len(y2))
    y1, y2 = y1[:min_len], y2[:min_len]

    # 2. 計算 STFT 頻譜 (取絕對值轉 dB)
    n_fft = 2048
    hop_length = 512
    D1 = librosa.amplitude_to_db(np.abs(librosa.stft(y1, n_fft=n_fft, hop_length=hop_length)), ref=np.max)
    D2 = librosa.amplitude_to_db(np.abs(librosa.stft(y2, n_fft=n_fft, hop_length=hop_length)), ref=np.max)

    # 3. 計算殘差 (兩個頻譜相減的絕對值)
    # 這裡的數值代表 50層 跟 25層 到底在哪個頻段做出了不同的判斷
    D_diff = np.abs(D1 - D2)

    # 4. 繪製三合一比較圖 (MATLAB 風格)
    plt.figure(figsize=(15, 5))

    # 圖一：25層的頻譜
    plt.subplot(1, 3, 1)
    librosa.display.specshow(D1, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='magma')
    plt.title(f'{title1} (25 Layers)')
    plt.colorbar(format='%+2.0f dB')

    # 圖二：50層的頻譜
    plt.subplot(1, 3, 2)
    librosa.display.specshow(D2, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='magma')
    plt.title(f'{title2} (50 Layers)')
    plt.colorbar(format='%+2.0f dB')

    # 圖三：差異圖 (Difference)
    plt.subplot(1, 3, 3)
    # 用不同的顏色地圖 (coolwarm) 來突顯差異，顏色越深代表差異越大
    librosa.display.specshow(D_diff, sr=sr, hop_length=hop_length, x_axis='time', y_axis='log', cmap='Reds')
    plt.title('Absolute Difference (Error)')
    plt.colorbar(format='%+2.0f dB')

    plt.tight_layout()
    plt.savefig(save_name)
    plt.close()

    # 5. 客觀數值指標：平均絕對誤差 (MAE)
    mean_diff = np.mean(D_diff)
    print(f"📊 {save_name} 分析完成！")
    print(f"👉 兩者頻譜的平均差異 (Mean Absolute Difference): {mean_diff:.2f} dB")
    if mean_diff < 1.0:
        print("💡 結論：兩者差異非常小，代表增加層數對目前的少量資料並沒有帶來明顯的特徵改變。")
    else:
        print("💡 結論：兩者有顯著差異，50層可能引入了額外的噪音或過度濾波。")
    print("-" * 50)


if __name__ == "__main__":
    # 分析 Beep (瞬態高頻)
    compare_spectrograms(
        "Exp01_Baseline_25Layers/separated_beep.wav",
        "Exp02_ModelDepth_50Layers/separated_beep.wav",
        "Beep Output", "Beep Output", "Compare_Beep.png"
    )

    # 分析 Do (連續低頻)
    compare_spectrograms(
        "Exp01_Baseline_25Layers/separated_do.wav",
        "Exp02_ModelDepth_50Layers/separated_do.wav",
        "Do Output", "Do Output", "Compare_Do.png"
    )