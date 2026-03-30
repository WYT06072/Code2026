import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import matplotlib.font_manager as fm

# ==========================================
# 1. 配置
# ==========================================
file_path = r"E:\研究生\11.小论文\图表\数据\测试数据(LD曲线).xlsx"
save_dir = r"E:\基于肌电图的下肢运动模式识别\Code2\Plot\ 图片"
os.makedirs(save_dir, exist_ok=True)

# --- 字体与样式设置 ---
# 严格按照期刊要求：图中文字为6号 (约6.5pt)
plt.rcParams['font.size'] = 6.5
# 线条粗细统一 (1.0)
plt.rcParams['lines.linewidth'] = 1.0
# 字体族：优先 Times New Roman (英文)，其次 方正书宋 (中文)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'FZShuSong-Z01S', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'stix'
# 刻度线朝内
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'

# 设置 PDF 字体策略 (保证文本可编辑且兼容性好)
plt.rcParams['pdf.fonttype'] = 42 # 42 = TrueType (保留字体嵌入，不做轮廓化，方便编辑)
plt.rcParams['ps.fonttype'] = 42

# ==========================================
# 2. 读取数据 (不变)
# ==========================================
print(f"📂 正在读取文件: {file_path}")
if not os.path.exists(file_path):
    raise FileNotFoundError(f"❌ 找不到文件: {file_path}")

df = pd.read_excel(file_path)
df.columns = df.columns.str.strip()

col_map = {
    'Time': 'Time_ms', 'X': 'Noisy_Input_X',
    'Y': 'Clean_Target_Y', 'Y_hat': 'LDNet_Output_Y_hat'
}
time_ms = df[col_map['Time']].values
x = df[col_map['X']].values
y = df[col_map['Y']].values
y_hat = df[col_map['Y_hat']].values
residual_in = x - y
residual_out = y_hat - y
zoom_mask = (time_ms >= 65) & (time_ms <= 120)

# ==========================================
# 3. 绘图 - 图片 1：信号恢复
# ==========================================
fig1, ax1 = plt.subplots(figsize=(7.5, 2.5), constrained_layout=True)

ax1.plot(time_ms[zoom_mask], x[zoom_mask], color='#999999', alpha=0.6, linewidth=1.0, label='Noisy Input ($X$)')
ax1.plot(time_ms[zoom_mask], y[zoom_mask], color='#2ca02c', linestyle='--', linewidth=1.5, alpha=0.9, label='Clean Target ($Y$)')
ax1.plot(time_ms[zoom_mask], y_hat[zoom_mask], color='#d62728', linewidth=1.5, label='LD-Net Output ($\hat{Y}$)')

ax1.set_xlabel('Time/ms')
ax1.set_ylabel('Amplitude/mV')

y_view = x[zoom_mask]
ax1.set_ylim(y_view.min()-0.1, y_view.max()+0.1)

ax1.legend(loc='upper right', ncol=3, frameon=True, edgecolor='black', fancybox=False, framealpha=1, borderpad=0.4)
ax1.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)

# --- 保存图 1 ---
# 1. 保存 PNG (预览用)
png_path_1 = os.path.join(save_dir, "Fig1_Signal_Restoration_Wide.png")
fig1.savefig(png_path_1, dpi=400)

# 2. 保存 PDF (投稿用，矢量图)
pdf_path_1 = os.path.join(save_dir, "Fig1_Signal_Restoration_Wide.pdf")
fig1.savefig(pdf_path_1, format='pdf', bbox_inches='tight')

print(f"✅ 图1 已保存 (PNG & PDF): \n   - {png_path_1}\n   - {pdf_path_1}")


# ==========================================
# 4. 绘图 - 图片 2：残差分析
# ==========================================
fig2, ax2 = plt.subplots(figsize=(7.5, 2.5), constrained_layout=True)

ax2.plot(time_ms, residual_in, color='#999999', alpha=0.6, linewidth=1.0, label='Input Noise ($X - Y$)')
ax2.plot(time_ms, residual_out, color='#d62728', linewidth=1.2, label='Residual Error ($\hat{Y} - Y$)')

ax2.set_xlabel('Time/ms')
ax2.set_ylabel('Amplitude/mV')
ax2.set_xlim(0, 128)

ax2.legend(loc='upper right', ncol=2, frameon=True, edgecolor='black', fancybox=False, framealpha=1, borderpad=0.4)
ax2.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)

# --- 保存图 2 ---
# 1. 保存 PNG
png_path_2 = os.path.join(save_dir, "Fig2_Residual_Analysis_Wide.png")
fig2.savefig(png_path_2, dpi=400)

# 2. 保存 PDF
pdf_path_2 = os.path.join(save_dir, "Fig2_Residual_Analysis_Wide.pdf")
fig2.savefig(pdf_path_2, format='pdf', bbox_inches='tight')

print(f"✅ 图2 已保存 (PNG & PDF): \n   - {png_path_2}\n   - {pdf_path_2}")

# plt.show()