# 檔案名稱：train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# 匯入我們寫好的 Dataset 與 模型
from Audio_Dataset import DuDaDataset
from unet_model import UNet50


def train_model():
    # 1. 硬體設定：自動偵測是否有顯示卡 (GPU)，沒有則用 CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 目前使用的運算設備: {device}")

    # 2. 準備資料集
    # 這裡會去呼叫你剛才測試成功的 Audio_Dataset.py
    dataset = DuDaDataset("mix.wav", "beep_sample 1.wav", "do_sample 1.wav")
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    # 3. 初始化模型、損失函數與優化器
    model = UNet50(in_channels=2, out_channels=2).to(device)

    # 使用 MSE (均方誤差) 作為 Loss Function
    # 因為我們預測的遮罩 (Mask) 是 0~1 之間的連續數值，MSE 能很好地衡量預測值與標準答案的差距
    criterion = nn.MSELoss()

    # 使用 Adam 優化器，這是目前處理音訊影像特徵最快收斂的演算法
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 4. 開始訓練迴圈
    epochs = 50  # 先讓模型學 50 遍看看效果
    print("🎓 開始訓練模型...")

    for epoch in range(epochs):
        model.train()  # 將模型切換到訓練模式
        running_loss = 0.0

        for inputs, targets in dataloader:
            # 將矩陣搬移到 GPU 或 CPU 記憶體中
            inputs, targets = inputs.to(device), targets.to(device)

            # 步驟 A: 將過去的梯度清零
            optimizer.zero_grad()

            # 步驟 B: 正向傳播 (讓 AI 預測目前的 Mask)
            outputs = model(inputs)

            # 步驟 C: 計算誤差 (看看 AI 預測的跟標準答案差多少)
            loss = criterion(outputs, targets)

            # 步驟 D: 反向傳播 (計算要如何調整神經網路的權重)
            loss.backward()

            # 步驟 E: 更新權重
            optimizer.step()

            running_loss += loss.item()

        # 每 10 圈印出一次進度，讓你觀察 Loss 是否有在下降
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch + 1}/{epochs}], Loss: {running_loss / len(dataloader):.6f}")

    # 5. 儲存模型的大腦 (權重)
    torch.save(model.state_dict(), "unet50_duda_weights.pth")
    print("✅ 訓練完成！模型權重已儲存為 unet50_duda_weights.pth")


if __name__ == "__main__":
    train_model()