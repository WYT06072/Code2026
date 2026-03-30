import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import matplotlib.font_manager as fm

# ==========================================
# 1. 配置
# ==========================================
file_path = r"E:\研究生\11.小论文\图表、数据\T检验、波形图数据\5%.xlsx"
save_dir = r"D:\Users\王云通\Desktop\图片"
os.makedirs(save_dir, exist_ok=True)

# --- 字体与样式设置 ---
# 严格按照期刊要求：制图软件中使用 7磅 字
plt.rcParams['font.size'] = 7.0
# 线条粗细统一 (1.0)
plt.rcParams['lines.linewidth'] = 1.0

# 【核心修改区：解决中文乱码】
# 强制指定全局字体为中文字体（这里使用最兼容的黑体作为兜底，如果期刊极度严格要求宋体，把 'SimHei' 改为 'SimSun'）
# 建议先用 'SimSun' 试一下，如果还报错，说明你系统里没装标准名字的宋体，那就用 'SimHei' 或者 'Microsoft YaHei'
plt.rcParams['font.sans-serif'] = ['SimSun', 'SimHei', 'Microsoft YaHei']
plt.rcParams['font.family'] = 'sans-serif' # 将全局族设为 sans-serif 以匹配上面的设置
plt.rcParams['axes.unicode_minus'] = False # 解决负号 '-' 显示为方块的问题
plt.rcParams['mathtext.fontset'] = 'stix'  # 公式字体保持 stix

# 刻度线朝内
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
# 设置 PDF 字体策略 (保证文本可编辑且兼容性好)
plt.rcParams['pdf.fonttype'] = 42 # 42 = TrueType (保留字体嵌入，不做轮廓化，方便编辑)
plt.rcParams['ps.fonttype'] = 42

# ==========================================
# 2. 读取数据 (强制读取表格列，停止自动计算)
# ==========================================
print(f"📂 正在读取文件: {file_path}")
if not os.path.exists(file_path):
    raise FileNotFoundError(f"❌ 找不到文件: {file_path}")

df = pd.read_excel(file_path)
df.columns = df.columns.str.strip()

# 直接强行提取这 6 列，不再做任何减法计算
time_ms = df['Time_ms'].values
x = df['Noisy_Input_X'].values
y = df['Clean_Target_Y'].values
y_hat = df['LDNet_Output_Y_hat'].values

# 【核心改变】：直接用你表格里那两列残差，不用 y_hat - y 了！
residual_in = df['Input_Noise_Residual'].values
residual_out = df['Output_Error_Residual'].values

zoom_mask = (time_ms >= 65) & (time_ms <= 127)

# ==========================================
# 3. 绘图 - 图片 1：信号恢复
# ==========================================
fig1, ax1 = plt.subplots(figsize=(7.5, 2.5), constrained_layout=True)

ax1.plot(time_ms[zoom_mask], x[zoom_mask], color='#999999', alpha=0.6, linewidth=1.0, label='含噪输入 ($X$)')
ax1.plot(time_ms[zoom_mask], y[zoom_mask], color='#2ca02c', linestyle='--', linewidth=1.5, alpha=0.9, label='纯净目标 ($Y$)')
ax1.plot(time_ms[zoom_mask], y_hat[zoom_mask], color='#d62728', linewidth=1.5, label='LD-Net 输出 ($\hat{Y}$)')

ax1.set_xlabel('时间/ms')
ax1.set_ylabel('幅值/mV')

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

ax2.plot(time_ms, residual_in, color='#999999', alpha=0.6, linewidth=1.0, label='输入噪声 ($X - Y$)')
ax2.plot(time_ms, residual_out, color='#d62728', linewidth=1.2, label='残差 ($\hat{Y} - Y$)')

ax2.set_xlabel('时间 / ms')
ax2.set_ylabel('幅值 / mV')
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