"""
LD-Net (V2.4 - C48 + Dropout 0.2)
改动点:
1. [A] 保持 base_c = 48。
2. [B] Dropout 概率从 0.1 调回到 0.2。
3. (保持双输出, gain 参数, 移除 clamp)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    # --- 💡 关键修正 B: p_dropout 默认值改为 0.2 ---
    def __init__(self, in_channels, out_channels, mid_channels=None, p_dropout=0.2):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p_dropout), # <-- 将使用 0.2
            nn.Conv1d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(p_dropout) # <-- 将使用 0.2
        )
    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    # --- 💡 关键修正 B: p_dropout 默认值改为 0.2 ---
    def __init__(self, in_channels, out_channels, p_dropout=0.2):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool1d(2),
            DoubleConv(in_channels, out_channels, p_dropout=p_dropout)
        )
    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    # --- 💡 关键修正 B: p_dropout 默认值改为 0.2 ---
    def __init__(self, in_channels, out_channels, p_dropout=0.2):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels, mid_channels=in_channels // 2, p_dropout=p_dropout)
    def forward(self, x1, x2):
        x1 = self.up(x1)
        diff_len = x2.size()[2] - x1.size()[2]
        if diff_len > 0:
            x1 = F.pad(x1, [diff_len // 2, diff_len - diff_len // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
    def forward(self, x):
        return self.conv(x)


class LD_Net(nn.Module):
    # --- 💡 关键修正 B: p_dropout 默认值改为 0.2 ---
    def __init__(self, n_channels=9, n_out_channels=9, p_dropout=0.2):
        super(LD_Net, self).__init__()

        assert n_channels == n_out_channels
        self.n_channels = n_channels
        self.n_out_channels = n_out_channels

        # --- 💡 关键修正 A： 保持 C=48 ---
        base_c = 48

        self.inc = DoubleConv(n_channels, base_c, p_dropout=p_dropout)
        self.down1 = Down(base_c, base_c*2, p_dropout=p_dropout)
        self.down2 = Down(base_c*2, base_c*4, p_dropout=p_dropout)
        self.down3 = Down(base_c*4, base_c*8, p_dropout=p_dropout)

        self.up2 = Up(base_c*8, base_c*4, p_dropout=p_dropout)
        self.up3 = Up(base_c*4, base_c*2, p_dropout=p_dropout)
        self.up4 = Up(base_c*2, base_c, p_dropout=p_dropout)

        self.outc = OutConv(base_c, n_out_channels)
        self.gain = torch.nn.Parameter(torch.ones(1, n_channels, 1))

        print(f"LD-Net (V2.4-C48-D0.2) 初始化完成。")
        print(f"  输入/输出通道: {n_channels}")
        print(f"  Dropout 概率: {p_dropout}") # <-- 将打印 0.2
        print(f"  基础通道数 (base_c): {base_c}")


    def forward(self, x_noisy):
        x1 = self.inc(x_noisy)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up2(x4, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        raw_noise = self.outc(x)
        raw_noise = raw_noise - raw_noise.mean(dim=2, keepdim=True)

        # (保持 gamma 释放)
        gamma = torch.nn.functional.softplus(self.gain) + 1e-3

        clean_pred = x_noisy - gamma * raw_noise

        return clean_pred, raw_noise
        # --- 修正结束 ---

# (单元测试)
if __name__ == '__main__':
    pass