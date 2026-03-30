import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

# ==========================================
# 1. 保存路径
# ==========================================
save_dir = r"E:\研究生\11.小论文\图表、数据\中文图片"
os.makedirs(save_dir, exist_ok=True)

# ==========================================
# 2. 字体设置
# ==========================================
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False

# 导出 PDF 时尽量保留文字可编辑
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# 中文：宋体
font_cn_title = FontProperties(family="SimSun", size=14, weight="bold")
font_cn_label = FontProperties(family="SimSun", size=12)
font_cn_tick = FontProperties(family="SimSun", size=10)

# ==========================================
# 3. 数据（按图中内容重建）
# ==========================================
cm = np.array([
    [130, 0,   0,   3,   7],
    [1,   1,  44,   5,   4],
    [0,   0,  45,  10,   0],
    [0,   0,   0, 210,   0],
    [0,   0,   0,   0, 260]
])

# 中文类别标签
classes_cn = ["WAK", "STDUP", "SITDN", "UPS", "DNS"]

# ==========================================
# 4. 绘图
# ==========================================
fig, ax = plt.subplots(figsize=(3.6, 3.6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    square=True,
    linewidths=0,
    xticklabels=classes_cn,
    yticklabels=classes_cn,
    annot_kws={
        "size": 9,
        "weight": "bold",
        "family": "Times New Roman"
    },
    ax=ax
)

# 标题和坐标轴中文
ax.set_title("Fine-tuning", fontproperties=font_cn_title, pad=6)
ax.set_xlabel("预测标签", fontproperties=font_cn_label, labelpad=4)
ax.set_ylabel("真实标签", fontproperties=font_cn_label, labelpad=4)

# 刻度字体改成宋体
ax.set_xticklabels(classes_cn, rotation=0, fontproperties=font_cn_tick)
ax.set_yticklabels(classes_cn, rotation=0, fontproperties=font_cn_tick)

# 刻度样式
ax.tick_params(axis='both', which='major', labelsize=9, length=0)

# 红色虚线框（与原图一致，框住第2行第2列的“1”）
rect = Rectangle(
    (1, 1), 1, 1,
    fill=False,
    edgecolor="red",
    linewidth=1.2,
    linestyle="--"
)
ax.add_patch(rect)

plt.tight_layout()

# ==========================================
# 5. 保存
# ==========================================
png_path = os.path.join(save_dir, "Confusion_Matrix_FineTuning_CN.png")
pdf_path = os.path.join(save_dir, "Confusion_Matrix_FineTuning_CN.pdf")

plt.savefig(png_path, dpi=600, bbox_inches="tight", pad_inches=0.05)
plt.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05)

plt.show()
plt.close()

print("✅ 图片已保存：")
print("PNG:", png_path)
print("PDF:", pdf_path)