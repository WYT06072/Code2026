import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# ==========================================
# 1. 配置路径与字体
# ==========================================
save_dir = r"E:\基于肌电图的下肢运动模式识别\Code2\Plot\ 图片"
os.makedirs(save_dir, exist_ok=True)

# 设置全局字体 (优先使用 Times New Roman)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'FZShuSong-Z01S', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False

# --- 关键修改：设置 PDF 字体为 Type 42 (TrueType)，确保生成的 PDF 文字可编辑 ---
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# ==========================================
# 2. 数据准备 (保持不变)
# ==========================================
# SC 矩阵 (对应前5个文件)
cm_sc = np.array([[110, 0, 0, 0, 0],
                  [0, 56, 4, 0, 0],
                  [0, 43, 21, 0, 1],
                  [119, 0, 0, 21, 0],
                  [0, 0, 0, 0, 110]])

# AG 矩阵 (对应后5个文件)
cm_ag = np.array([[109, 0, 0, 1, 0],
                  [0, 51, 9, 0, 0],
                  [0, 8, 57, 0, 0],
                  [55, 0, 0, 84, 1],
                  [0, 0, 0, 0, 110]])

classes = ['WAK', 'STDUP', 'SITDN', 'UPS', 'DNS']


# ==========================================
# 3. 绘图函数 (同时保存 PNG 和 PDF)
# ==========================================
def save_single_cm(cm, title, filename_base):
    """
    filename_base: 文件名不带后缀，例如 "Confusion_Matrix_AG"
    """
    # 创建单独的图形窗口
    # figsize=(6, 5) 保证单张图比例协调
    fig, ax = plt.subplots(figsize=(6, 5))

    # 绘制热力图
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=classes, yticklabels=classes, ax=ax,
                annot_kws={"size": 18, "weight": "bold", "family": "Times New Roman"},
                square=True)

    # 设置顶部标题
    ax.set_title(title, fontsize=20, fontweight='bold', pad=20, fontfamily='Times New Roman')

    # 设置坐标轴标签
    ax.set_ylabel('真实标签', fontsize=16, fontweight='normal', labelpad=10, fontfamily='SimSun')
    ax.set_xlabel('预测标签', fontsize=16, fontweight='normal', labelpad=10, fontfamily='SimSun')

    # 刻度设置
    ax.tick_params(axis='both', which='major', labelsize=14)
    plt.setp(ax.get_xticklabels(), rotation=0, fontfamily='Times New Roman')
    plt.setp(ax.get_yticklabels(), rotation=0, fontfamily='Times New Roman')

    # 布局优化
    plt.tight_layout()

    # --- 保存 PNG (预览用) ---
    png_path = os.path.join(save_dir, filename_base + ".png")
    # pad_inches=0.1: PNG 不需要留太多白边，紧凑一点好看
    plt.savefig(png_path, dpi=400, bbox_inches='tight', pad_inches=0.1)

    # --- 保存 PDF (投稿用，留出空白位置) ---
    pdf_path = os.path.join(save_dir, filename_base + ".pdf")

    # 🔥 关键点：pad_inches=0.8
    # 这会在图片上下左右额外增加 0.8 英寸的空白区域，方便您在 PDF 编辑器里写字
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight', pad_inches=0.8)

    plt.close()  # 关闭窗口释放内存
    print(f"✅ 图片已保存: \n   PNG: {png_path}\n   PDF: {pdf_path}")


# ==========================================
# 4. 执行绘图
# ==========================================

# 保存 AG-BiGRU 图 (传入不带后缀的文件名)
save_single_cm(cm_ag, "AG-BiGRU", "Confusion_Matrix_AG")

# 保存 S-C-BiGRU 图
save_single_cm(cm_sc, "S-C-BiGRU", "Confusion_Matrix_SC")

print("所有混淆矩阵图片 (PNG & PDF) 生成完毕！")