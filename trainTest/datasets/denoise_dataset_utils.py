import numpy as np
import os
import torch
from torch.utils.data import Dataset
import random  # <-- 新增


class AddGaussianNoise:
    """在张量上添加高斯噪声 (数据增强)"""

    def __init__(self, mean=0., std=0.01):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean

    def __repr__(self):
        return self.__class__.__name__ + f'(mean={self.mean}, std={self.std})'


class RandomAmplitudeScale:
    """随机缩放信号幅度 (数据增强)"""

    def __init__(self, min_scale=0.9, max_scale=1.1):
        self.min_scale = min_scale
        self.max_scale = max_scale

    def __call__(self, tensor):
        # 注意：这个 __call__ 实际上没有被 V3 的 getitem 使用，
        # 因为我们需要确保 X 和 Y 使用 *相同* 的 scale。
        scale = (self.min_scale + (self.max_scale - self.min_scale) * random.random())
        return tensor * scale

    def __repr__(self):
        return self.__class__.__name__ + f'(min_scale={self.min_scale}, max_scale={self.max_scale})'


class DenoiseDataset(Dataset):
    """
    用于 LD-Net 降噪模型训练的自定义数据集。
    V3: 增加了高级数据增强 (Jitter, Clamp) 来防止过拟合。
    """

    def __init__(self, data_dir, subjects_list, is_train=False):
        super(DenoiseDataset, self).__init__()

        self.all_noisy_X = []
        self.all_clean_Y = []
        self.is_train = is_train

        # 定义数据增强
        if self.is_train:
            self.augmentation_noise = AddGaussianNoise(mean=0., std=0.01)
            # 我们将在 getitem 中手动实现 scale，以确保 X 和 Y 一致
            self.augmentation_scale_min = 0.9
            self.augmentation_scale_max = 1.1
            print(f"--- 激活训练数据增强 (V3 - Noise, Scale, Jitter, Clamp) ---")

        print(f"--- 正在加载 {len(subjects_list)} 个受试者的数据 ---")
        for subject in subjects_list:
            if "Sub" in subject:  # SIAT 数据 (e.g., Sub01)
                file_name = f"{subject}_XY_TrainData.npz"
            else:  # UCI 数据 (e.g., 1N)
                file_name = f"{subject}_XY_TrainData.npz"

            file_path = os.path.join(data_dir, file_name)

            try:
                data = np.load(file_path)
                # (样本数, 通道数, 窗口长度)
                self.all_noisy_X.append(data['noisy_X'])
                self.all_clean_Y.append(data['clean_Y'])
                print(f"成功加载: {file_name}")
            except Exception as e:
                print(f"警告: 加载 {file_name} 失败. 错误: {e}")

        # 将列表合并为一个大的 Numpy 数组
        if self.all_noisy_X:
            self.all_noisy_X = np.concatenate(self.all_noisy_X, axis=0).astype(np.float32)
            self.all_clean_Y = np.concatenate(self.all_clean_Y, axis=0).astype(np.float32)
            print(f"总样本数: {len(self.all_noisy_X)}")
        else:
            print("警告: 没有加载到任何数据！")

    def __len__(self):
        return len(self.all_noisy_X)

    def __getitem__(self, idx):
        noisy_X = self.all_noisy_X[idx]
        clean_Y = self.all_clean_Y[idx]

        # 转换为 Tensor
        noisy_X_tensor = torch.from_numpy(noisy_X)
        clean_Y_tensor = torch.from_numpy(clean_Y)

        # 仅在训练时应用数据增强
        if self.is_train:
            # === 数据增强 V3 ===

            # 1. 随机幅度缩放 (采纳 V2 正确逻辑, 忽略 GPT 建议 2)
            scale = (self.augmentation_scale_min +
                     (self.augmentation_scale_max - self.augmentation_scale_min) * random.random())
            noisy_X_tensor = noisy_X_tensor * scale
            clean_Y_tensor = clean_Y_tensor * scale

            # 2. 仅在 X 上添加额外的高斯噪声
            noisy_X_tensor = self.augmentation_noise(noisy_X_tensor)

            # 3. 随机时间抖动 (采纳 GPT 建议 3)
            if random.random() < 0.5:  # 50% 的概率
                shift = random.randint(-5, 5)  # 随机时移 -5 到 5
                noisy_X_tensor = torch.roll(noisy_X_tensor, shifts=shift, dims=-1)
                clean_Y_tensor = torch.roll(clean_Y_tensor, shifts=shift, dims=-1)

            # 4. 数值安全限制 (采纳 GPT 建议 1)
            # 假设数据已经 Z-score (standardization)，±3 是合理范围
            noisy_X_tensor = torch.clamp(noisy_X_tensor, -3.0, 3.0)
            clean_Y_tensor = torch.clamp(clean_Y_tensor, -3.0, 3.0)

        return noisy_X_tensor, clean_Y_tensor