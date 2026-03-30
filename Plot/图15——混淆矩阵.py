import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# ==========================================
# 1. 数据准备 (AG-BiGRU - Sub04 数据)
# ==========================================
classes = ['WAK', 'STDUP', 'SITDN', 'UPS', 'DNS']

# Exp 1 (Sub04)
cm1 = np.array([
    [10, 0, 0, 14, 0],
    [0, 13, 0, 1, 0],
    [0, 0, 19, 0, 0],
    [0, 0, 0, 30, 0],
    [0, 0, 23, 0, 0]
])
# Exp 2 (Sub04)
cm2 = np.array([
    [23, 1, 0, 0, 0],
    [0, 13, 0, 1, 0],
    [0, 0, 15, 0, 4],
    [1, 0, 0, 29, 0],
    [0, 0, 11, 0, 12]
])
# Exp 3 (Sub04)
cm3 = np.array([
    [24, 0, 0, 0, 0],
    [0, 14, 0, 0, 0],
    [0, 0, 18, 0, 1],
    [0, 0, 0, 30, 0],
    [0, 0, 3, 0, 20]
])
# Exp 4 (Sub04)
cm4 = np.array([
    [24, 0, 0, 0, 0],
    [0, 14, 0, 0, 0],
    [0, 0, 17, 0, 2],
    [0, 2, 0, 28, 0],
    [0, 0, 5, 0, 18]
])
# Exp 5 (Sub04)
cm5 = np.array([
    [24, 0, 0, 0, 0],
    [0, 14, 0, 0, 0],
    [0, 0, 18, 0, 1],
    [1, 1, 0, 28, 0],
    [0, 0, 1, 0, 22]
])

# === 计算总混淆矩阵 ===
cm_total = cm1 + cm2 + cm3 + cm4 + cm5

# ==========================================
# 2. 全局样式设置
# ==========================================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 14

# 创建画布
fig, ax = plt.subplots(figsize=(8, 7))

# ==========================================
# 3. 绘图逻辑
# ==========================================
# 绘制热力图
sns.heatmap(cm_total, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=classes, yticklabels=classes, ax=ax,
            annot_kws={"size": 18, "weight": "bold"}, square=True)

# 设置顶部标题
ax.set_title("AG-BiGRU", fontsize=20, fontweight='bold', pad=20)

# 设置坐标轴标签
ax.set_ylabel('True Label', fontsize=16, fontweight='normal', labelpad=10)
ax.set_xlabel('Predicted Label', fontsize=16, fontweight='normal', labelpad=10)

# 刻度字体调整
ax.tick_params(axis='both', which='major', labelsize=14)
plt.setp(ax.get_xticklabels(), rotation=0)
plt.setp(ax.get_yticklabels(), rotation=0)

# ==========================================
# 4. 保存图片
# ==========================================
plt.tight_layout()

# 保存路径
save_dir = r"D:\Users\王云通\Desktop\LD_Net_Online_Classification\增加创新点\AG_BiGRU\Sub04"
save_name = "图11-第4章AG-BiGRU_Sub04_Total_Confusion_Matrix.png"

# 检查目录并保存
if os.path.exists(save_dir):
    full_path = os.path.join(save_dir, save_name)
    plt.savefig(full_path, dpi=300, bbox_inches='tight')
    print(f"图片已成功保存至: {full_path}")
else:
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    print(f"指定路径不存在，图片已保存至当前目录: {os.path.abspath(save_name)}")

plt.show()