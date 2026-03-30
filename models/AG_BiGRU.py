import torch
import torch.nn as nn
from models.SCAttention import SCAttBlock
from models.model_utils import *
from utils.common_params import *


# --- 创新模块 1：轻量级门控卷积块 (Gated Convolution) ---
# 作用：通过学习一个 0~1 的软掩码，动态过滤 LD-Net 降噪后残留的非平稳噪声
# 优势：Gate路径参数量减少16倍，但保留了(1,5)的感受野，能精准识别噪声
class GatedBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding='same'):
        super(GatedBlock, self).__init__()

        # 1. 特征提取路径 (保持不变)
        # 负责提取 16 种丰富的时频特征
        self.conv_feature = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=padding)
        self.bn_feature = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()

        # 2. 门控路径 (关键修改：Shared Gating)
        # out_channels=1：所有特征通道共用这一个“噪声过滤器”
        # kernel_size保持不变：确保Gate能“看清”波形上下文，而不是盲目切断
        self.conv_gate = nn.Conv2d(in_channels, 1, kernel_size, stride, padding=padding)
        self.bn_gate = nn.BatchNorm2d(1) # BN 也只需要处理 1 个通道
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Feature: [Batch, 16, H, W]
        feature = self.act(self.bn_feature(self.conv_feature(x)))

        # Gate: [Batch, 1, H, W]
        # 这里的 Gate 会基于波形形状判断哪里是噪声
        gate = self.sigmoid(self.bn_gate(self.conv_gate(x)))

        # Broadcast: [B, 16, H, W] * [B, 1, H, W] -> PyTorch 会自动广播
        # 噪声区域的 gate 值接近 0，所有特征通道该位置都会被抑制
        return feature * gate

# --- 改进后的后端分类器：AG-BiGRU ---
class AG_BiGRU(nn.Module):
    def __init__(self, rnn_type='BiGRU'):
        super(AG_BiGRU, self).__init__()
        self.model_name = 'AG-' + rnn_type  # 论文统一名称：AG-BiGRU

        # 全局激活函数
        activation_fn = nn.GELU()

        # --- Layer 1: 门控卷积层 (Gated Block) ---
        # 替代了普通的 Conv2d，作为抗噪的第一道防线
        kernel_size_1, stride_1 = get_params_of_cnnBlock_1(window)

        self.cnn_part_1 = nn.Sequential(
            GatedBlock(in_channels=1, out_channels=16, kernel_size=(1, 5), stride=(1, 1), padding='same'),
            nn.MaxPool2d(kernel_size=kernel_size_1, stride=stride_1),  # 保持下采样，维持轻量化
            nn.Dropout(p=0.2),
        )

        # --- Layer 2: 空间-通道注意力 (SCAttention) ---
        # 保留原架构精华，增强关键特征
        self.cnn_attention = SCAttBlock(op_channel=16, group_kernel_size=(1, 3))

        # --- Layer 3: 普通卷积层 + 池化 ---
        # 恢复了原 CNNRNNs 中的 MaxPool，确保时间维度不会过长，保证实时性
        self.cnn_part_2 = nn.Sequential(
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(1, 3), stride=(1, 1), padding='same'),
            nn.BatchNorm2d(32),
            activation_fn,
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 4)),  # [Critical] 恢复这个池化，否则 RNN 计算量爆炸
            nn.Dropout(p=0.2),
        )

        # --- 动态计算 RNN 输入尺寸 ---
        # 这里的 C 和 window 应该来自 utils.common_params
        dummy_input = torch.zeros(1, 1, C, window)
        with torch.no_grad():
            dummy_out = self.cnn_part_1(dummy_input)
            dummy_out = self.cnn_attention(dummy_out)
            dummy_out = self.cnn_part_2(dummy_out)
            # Flatten: [Batch, Channel, Height, Width] -> [Batch, Width, Channel*Height]
            dummy_out = dummy_out.permute(0, 3, 2, 1).contiguous().view(dummy_out.size(0), dummy_out.size(-1), -1)
            rnn_input_size = dummy_out.size(-1)

        # --- Layer 4: BiGRU ---
        hidden_size = 64
        num_layers = 1  # 根据原 CNNRNNs 调整，如果是轻量级，1层通常够了，也可以设为2

        if rnn_type == 'BiGRU':
            self.rnn = nn.GRU(input_size=rnn_input_size,
                              hidden_size=hidden_size,
                              num_layers=num_layers,
                              batch_first=True,
                              bidirectional=True)
        elif rnn_type == 'BiLSTM':
            self.rnn = nn.LSTM(input_size=rnn_input_size,
                               hidden_size=hidden_size,
                               num_layers=num_layers,
                               batch_first=True,
                               bidirectional=True)
        else:  # Default/Fallback
            self.rnn = nn.GRU(input_size=rnn_input_size,
                              hidden_size=hidden_size,
                              bidirectional=True, batch_first=True)

        # LayerNorm 比 BatchNorm 更适合 RNN 的输出
        self.ln = nn.LayerNorm(hidden_size * 2)  # *2 因为是双向

        # --- Layer 5: 分类头 ---
        self.linear_part = nn.Sequential(
            nn.Linear(in_features=hidden_size * 2, out_features=32),
            nn.BatchNorm1d(32),
            activation_fn,
            nn.Dropout(p=0.2),
            nn.Linear(in_features=32, out_features=num_classes),
        )

        self.init_params()

    def forward(self, data):
        # 1. 前端特征提取 (Gated Conv -> Attention -> Conv)
        cnn_out = self.cnn_part_1(data)
        cnn_out = self.cnn_attention(cnn_out)
        cnn_out = self.cnn_part_2(cnn_out)

        # 2. 维度重排 (B, C, H, W) -> (B, W, Feature)
        rnn_in = cnn_out.permute(0, 3, 2, 1).contiguous().view(cnn_out.size(0), cnn_out.size(-1), -1)

        # 3. 时序建模
        rnn_out, _ = self.rnn(rnn_in)

        # 4. 取最后一帧并归一化
        last_step_out = rnn_out[:, -1, :]
        normed_out = self.ln(last_step_out)

        # 5. 分类
        out = self.linear_part(normed_out)

        return out

    def init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None: nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.001)
                if m.bias is not None: nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.GRU, nn.LSTM)):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_normal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)

    def get_model_name(self):
        return self.model_name
