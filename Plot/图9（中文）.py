import os
import json
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties

# === 1. 期刊格式设置 ===
# 全局默认：英文 Times New Roman
config = {
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 14,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.unicode_minus": False,

    # 导出 PDF 时尽量保留可编辑文字
    "pdf.fonttype": 42,
    "ps.fonttype": 42
}
rcParams.update(config)

# 中文字体：宋体
font_cn_16 = FontProperties(family='SimSun', size=16)
font_cn_13 = FontProperties(family='SimSun', size=13)
font_cn_12 = FontProperties(family='SimSun', size=12)

# 英文字体：Times New Roman
font_en_13 = FontProperties(family='Times New Roman', size=13)
font_en_14 = FontProperties(family='Times New Roman', size=14)

# === 2. 基础路径设置 ===
base_dir = r"E:\研究生\11.小论文\图表、数据\论文（除了Focal和DIff）"


def get_data(subject_id, exp_id):
    """读取数据辅助函数"""
    path_sc = os.path.join(base_dir, f"SC_BiGRU\\{subject_id}\\loss_history_SC_BiGRU_exp{exp_id}.json")
    path_ag = os.path.join(base_dir, f"AG_BiGRU\\{subject_id}\\loss_history_AG_BiGRU_exp{exp_id}.json")

    if os.path.exists(path_sc) and os.path.exists(path_ag):
        with open(path_sc, 'r', encoding='utf-8') as f:
            sc = json.load(f)['Train_Loss']
        with open(path_ag, 'r', encoding='utf-8') as f:
            ag = json.load(f)['Train_Loss']
        return sc, ag
    else:
        print(f"❌ 错误: 找不到 {subject_id} 的 Exp{exp_id} 数据文件")
        return [], []


# === 3. 通用绘图函数 (中文版，无标题) ===
def draw_pure_plot(subject, exp, output_name, add_arrow=False):
    loss_sc, loss_ag = get_data(subject, exp)
    if not loss_sc:
        return

    # 创建单幅画布
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)

    # 画线
    ax.plot(loss_sc, label='S-C-BiGRU', linestyle='--', color='gray', linewidth=2.5, alpha=0.9)
    ax.plot(loss_ag, label='AG-BiGRU', color='#d62728', linewidth=3)

    # 坐标轴标签改成中文，并指定宋体
    ax.set_xlabel('训练轮次', fontproperties=font_cn_16, fontweight='bold')
    ax.set_ylabel('训练损失', fontproperties=font_cn_16, fontweight='bold')

    # 刻度数字保持 Times New Roman
    ax.tick_params(axis='both', labelsize=13)
    for label in ax.get_xticklabels():
        label.set_fontname('Times New Roman')
    for label in ax.get_yticklabels():
        label.set_fontname('Times New Roman')

    # 图例：模型名保留英文，使用 Times New Roman
    legend = ax.legend(
        loc='upper right',
        frameon=True,
        edgecolor='black',
        fancybox=False,
        prop=font_en_13
    )

    # 网格与范围
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_ylim(0, 1.65)
    ax.set_xlim(0, 75 if subject == 'Sub01' else 70)

    # === 特殊处理: Sub02 的箭头标注 ===
    if add_arrow:
        arrow_x = 65
        if len(loss_sc) > arrow_x:
            y_top = loss_sc[arrow_x]
            y_bottom = loss_ag[arrow_x]
            gap_val = y_top - y_bottom
            mid_y = (y_top + y_bottom) / 2

            # 双向箭头
            ax.annotate(
                '',
                xy=(arrow_x, y_bottom),
                xytext=(arrow_x, y_top),
                arrowprops=dict(arrowstyle='<->', linewidth=2, color='black')
            )

            # 中文文字说明：宋体
            ax.text(
                arrow_x - 2,
                mid_y,
                f'差值\n≈{gap_val:.2f}',
                ha='right',
                va='center',
                fontproperties=font_cn_13,
                fontweight='bold'
            )

    plt.tight_layout()

    # === 保存图片 ===
    save_path_png = os.path.join(base_dir, f"{output_name}.png")
    save_path_pdf = os.path.join(base_dir, f"{output_name}.pdf")

    plt.savefig(save_path_png, bbox_inches='tight', dpi=300)
    plt.savefig(save_path_pdf, bbox_inches='tight')

    print(f"✅ 图片已生成: {output_name}（中文版，无标题）")
    plt.show()


# === 4. 执行绘图 ===

# 左图 (Sub01)
draw_pure_plot(
    subject='Sub01',
    exp=1,
    output_name='Fig_a_Sub01_Chinese_NoTitle',
    add_arrow=False
)

# 右图 (Sub02)
draw_pure_plot(
    subject='Sub02',
    exp=3,
    output_name='Fig_b_Sub02_Chinese_NoTitle',
    add_arrow=True
)

print(f"\n📂 文件已保存在: {base_dir}")