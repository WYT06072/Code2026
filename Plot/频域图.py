import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import os

# ==========================================
# 1. 读取数据
# ==========================================
# 请确保此路径正确，或根据实际情况修改
file_path = r"E:\研究生\11.小论文\图表、数据\T检验、波形图数据\频域图数据.csv"

# 兼容读取逻辑
if not os.path.exists(file_path):
    print(f"❌ 找不到文件: {file_path}")
    print("请检查路径是否正确，或重新运行数据生成代码。")
else:
    df = pd.read_csv(file_path)
    print(f"✅ 数据读取成功: {len(df)} 行")

# ==========================================
# 2. 计算 dB 域平均 PSD (Robust Averaging)
# ==========================================
fs = 1000
window_ids = df['Window_ID'].unique()
psd_x_list, psd_y_list, psd_hat_list = [], [], []

# 遍历所有窗口
for wid in window_ids:
    sub_df = df[df['Window_ID'] == wid]
    if len(sub_df) < 128: continue

    # 提取信号
    sig_x = sub_df['Noisy_Input'].values
    sig_y = sub_df['Clean_Target'].values
    sig_hat = sub_df['LDNet_Output'].values

    # 计算单窗 Periodogram
    # 加上 eps 防止 log(0)
    eps = 1e-20

    f, p_x = signal.periodogram(sig_x, fs, window='hamming', scaling='density')
    _, p_y = signal.periodogram(sig_y, fs, window='hamming', scaling='density')
    _, p_hat = signal.periodogram(sig_hat, fs, window='hamming', scaling='density')

    psd_x_list.append(p_x)
    psd_y_list.append(p_y)
    psd_hat_list.append(p_hat)

# --- 先取对数 (dB)，再求平均 ---
psd_x_db = 10 * np.log10(np.array(psd_x_list) + eps)
psd_y_db = 10 * np.log10(np.array(psd_y_list) + eps)
psd_hat_db = 10 * np.log10(np.array(psd_hat_list) + eps)

mean_db_x = np.mean(psd_x_db, axis=0)
mean_db_y = np.mean(psd_y_db, axis=0)
mean_db_h = np.mean(psd_hat_db, axis=0)

# ==========================================
# 3. 绘制最终图表 (直接画 dB)
# ==========================================
plt.figure(figsize=(9, 6), dpi=300)

# 绘制曲线
plt.plot(f, mean_db_x, label='Noisy Input (Avg)', color='#999999', alpha=0.6, linewidth=1)
plt.plot(f, mean_db_y, label='Clean Target (Avg)', color='#2ca02c', linestyle='--', alpha=0.8, linewidth=1.5)
plt.plot(f, mean_db_h, label='LD-Net Output (Avg)', color='#d62728', linewidth=2.5)

# --- 美化与标注 ---
plt.title('Averaged Power Spectral Density (Log-Averaged, N=200)', fontsize=14, fontweight='bold')
plt.xlabel('Frequency (Hz)', fontsize=12)
plt.ylabel('PSD (dB/Hz)', fontsize=12)

# 限制范围
plt.ylim(bottom=-120, top=max(mean_db_x) + 10)
plt.xlim(0, 450)

# 标注修改：修改文字为 'Low–mid frequency alignment'
plt.text(120, max(mean_db_y) + 5, 'Low–mid frequency alignment', color='#d62728', fontsize=10, ha='center', fontweight='bold')

# --- 标注移除：移除了原代码中关于噪声抑制的箭头和文字块 ---

# 50Hz 参考线 (保留虚线，移除了文字)
plt.axvline(x=50, color='blue', linestyle=':', alpha=0.4)
# --- 标注移除：移除了原本显示 '50Hz' 的 plt.text ---

plt.legend(loc='upper right', frameon=True, fontsize=11)
plt.grid(True, which="both", ls="-", alpha=0.2)
plt.tight_layout()

# 保存
# 建议修改文件名以区分不同版本
save_img_path = os.path.join(os.path.dirname(file_path), "Figure_PSD_dB_Avg_Modified2.png")
plt.savefig(save_img_path, dpi=300)
print(f"✅ 修改版 PSD 图已保存: {save_img_path}")
plt.show()