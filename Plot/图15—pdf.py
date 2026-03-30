import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from matplotlib.font_manager import FontProperties

# ==========================================
# 1. 配置路径与字体
# ==========================================
save_dir = r"E:\研究生\11.小论文\图表、数据\中文图片"
os.makedirs(save_dir, exist_ok=True)

# 全局默认：英文用 Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['font.size'] = 14
plt.rcParams['axes.unicode_minus'] = False

# PDF 文字尽量可编辑
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# 中文字体：宋体（用字体文件路径更稳）
font_cn = FontProperties(fname=r"C:\Windows\Fonts\simsun.ttc", size=16)
font_cn_label = FontProperties(fname=r"C:\Windows\Fonts\simsun.ttc", size=16)

# ==========================================
# 2. 数据准备
# ==========================================
classes = ['WAK', 'STDUP', 'SITDN', 'UPS', 'DNS']

cm1 = np.array([[10, 0, 0, 14, 0], [0, 13, 0, 1, 0], [0, 0, 19, 0, 0], [0, 0, 0, 30, 0], [0, 0, 23, 0, 0]])
cm2 = np.array([[23, 1, 0, 0, 0], [0, 13, 0, 1, 0], [0, 0, 15, 0, 4], [1, 0, 0, 29, 0], [0, 0, 11, 0, 12]])
cm3 = np.array([[24, 0, 0, 0, 0], [0, 14, 0, 0, 0], [0, 0, 18, 0, 1], [0, 0, 0, 30, 0], [0, 0, 3, 0, 20]])
cm4 = np.array([[24, 0, 0, 0, 0], [0, 14, 0, 0, 0], [0, 0, 17, 0, 2], [0, 2, 0, 28, 0], [0, 0, 5, 0, 18]])
cm5 = np.array([[24, 0, 0, 0, 0], [0, 14, 0, 0, 0], [0, 0, 18, 0, 1], [1, 1, 0, 28, 0], [0, 0, 1, 0, 22]])

cm_total = cm1 + cm2 + cm3 + cm4 + cm5

# ==========================================
# 3. 绘图
# ==========================================
fig, ax = plt.subplots(figsize=(6, 5))

sns.heatmap(
    cm_total,
    annot=True,
    fmt='d',
    cmap='Blues',
    cbar=False,
    xticklabels=classes,
    yticklabels=classes,
    ax=ax,
    annot_kws={"size": 18, "weight": "bold", "family": "Times New Roman"},
    square=True
)

# 标题：英文，新罗马
ax.set_title("AG-BiGRU (Sub04)", fontsize=20, fontweight='bold', pad=20, fontfamily='Times New Roman')

# 坐标轴标签：中文，宋体
ax.set_ylabel('真实标签', fontproperties=font_cn_label, fontweight='normal', labelpad=10)
ax.set_xlabel('预测标签', fontproperties=font_cn_label, fontweight='normal', labelpad=10)

# 刻度：英文，新罗马
ax.tick_params(axis='both', which='major', labelsize=14)
plt.setp(ax.get_xticklabels(), rotation=0, fontfamily='Times New Roman')
plt.setp(ax.get_yticklabels(), rotation=0, fontfamily='Times New Roman')

# ==========================================
# 4. 保存图片
# ==========================================
plt.tight_layout()

filename_base = "Sub04_Total_Confusion_Matrix_CN"

png_path = os.path.join(save_dir, filename_base + ".png")
plt.savefig(png_path, dpi=300, bbox_inches='tight', pad_inches=0.1)

pdf_path = os.path.join(save_dir, filename_base + ".pdf")
plt.savefig(pdf_path, format='pdf', bbox_inches='tight', pad_inches=0.8)

print(f"✅ 图片已保存至:\n   PNG: {png_path}\n   PDF: {pdf_path}")

plt.show()