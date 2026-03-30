import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# ==========================================
# 1. 配置路径与字体 (期刊规范)
# ==========================================
# 建议统一保存到您之前指定的 E 盘目录，方便管理
save_dir = r"E:\基于肌电图的下肢运动模式识别\Code2\Plot\ 图片"
os.makedirs(save_dir, exist_ok=True)

# 设置全局字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'FZShuSong-Z01S', 'SimSun']
plt.rcParams['font.size'] = 14
plt.rcParams['axes.unicode_minus'] = False

# 🔥 关键设置：PDF 字体为 Type 42 (TrueType)，确保文字可编辑
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# ==========================================
# 2. 数据准备 (AG-BiLSTM - Sub02 数据)
# ==========================================
classes = ['WAK', 'STDUP', 'SITDN', 'UPS', 'DNS']

# 根据您上传的5个实验文件提取的数据 (cm_exp1 ~ cm_exp5)
cm1 = np.array([[19, 0, 0, 3, 0], [0, 10, 1, 0, 1], [2, 2, 7, 0, 2], [2, 0, 0, 24, 2], [0, 2, 1, 1, 18]])
cm2 = np.array([[17, 0, 0, 5, 0], [0, 9, 3, 0, 0], [0, 3, 9, 0, 1], [3, 0, 1, 19, 5], [1, 2, 5, 0, 14]])
cm3 = np.array([[15, 0, 0, 7, 0], [0, 9, 3, 0, 0], [0, 1, 9, 0, 3], [4, 0, 0, 21, 3], [0, 3, 0, 3, 16]])
cm4 = np.array([[16, 0, 0, 6, 0], [0, 11, 1, 0, 0], [0, 1, 11, 0, 1], [1, 0, 1, 23, 3], [0, 2, 1, 3, 16]])
cm5 = np.array([[17, 0, 0, 5, 0], [2, 8, 0, 0, 2], [1, 0, 8, 2, 2], [7, 0, 0, 20, 1], [1, 0, 0, 3, 18]])

# 计算总混淆矩阵
cm_total = cm1 + cm2 + cm3 + cm4 + cm5

# 打印一下总和供核对 (可选)
print("Total Confusion Matrix (Sub02 - AG-BiLSTM):")
print(cm_total)

# ==========================================
# 3. 绘图逻辑
# ==========================================
# figsize=(6, 5) 保持与之前单张图一致的比例
fig, ax = plt.subplots(figsize=(6, 5))

# 绘制热力图
sns.heatmap(cm_total, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=classes, yticklabels=classes, ax=ax,
            annot_kws={"size": 18, "weight": "bold", "family": "Times New Roman"},
            square=True)

# 设置顶部标题 (已更新)
ax.set_title("AG-BiLSTM (Sub02)", fontsize=20, fontweight='bold', pad=20, fontfamily='Times New Roman')

# 设置坐标轴标签
ax.set_ylabel('真实标签', fontsize=16, fontweight='normal', labelpad=10, fontfamily='SimSun')
ax.set_xlabel('预测标签', fontsize=16, fontweight='normal', labelpad=10, fontfamily='SimSun')
# 刻度字体调整
ax.tick_params(axis='both', which='major', labelsize=14)
plt.setp(ax.get_xticklabels(), rotation=0, fontfamily='Times New Roman')
plt.setp(ax.get_yticklabels(), rotation=0, fontfamily='Times New Roman')

# ==========================================
# 4. 保存图片 (PNG 和 PDF)
# ==========================================
plt.tight_layout()

# 文件名基础 (已更新)
filename_base = "Sub02_AG-BiLSTM_Total_Confusion_Matrix"

# 1. 保存 PNG (预览用，紧凑裁剪)
png_path = os.path.join(save_dir, filename_base + ".png")
plt.savefig(png_path, dpi=300, bbox_inches='tight', pad_inches=0.1)

# 2. 保存 PDF (投稿用，留出空白写字)
pdf_path = os.path.join(save_dir, filename_base + ".pdf")
# pad_inches=0.8 会在四周增加留白
plt.savefig(pdf_path, format='pdf', bbox_inches='tight', pad_inches=0.8)

print(f"✅ 图片已保存至:\n   PNG: {png_path}\n   PDF: {pdf_path}")

plt.show()