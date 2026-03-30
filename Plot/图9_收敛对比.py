import os
import json
import matplotlib.pyplot as plt
from matplotlib import rcParams

# === 1. 期刊严格格式设置 ===
# 英文 Times New Roman，刻度朝内，字号适配
config = {
    "font.family": 'serif',
    "font.serif": ['Times New Roman'],
    "mathtext.fontset": 'stix',
    "font.size": 14,  # 保持清晰字号
    "xtick.direction": 'in',  # 刻度线朝内
    "ytick.direction": 'in',  # 刻度线朝内
    "axes.unicode_minus": False
}
rcParams.update(config)

# === 2. 基础路径设置 ===
base_dir = r"E:\研究生\11.小论文\图表、数据\论文（除了Focal和DIff）"


def get_data(subject_id, exp_id):
    """读取数据辅助函数"""
    path_sc = os.path.join(base_dir, f"SC_BiGRU\\{subject_id}\\loss_history_SC_BiGRU_exp{exp_id}.json")
    path_ag = os.path.join(base_dir, f"AG_BiGRU\\{subject_id}\\loss_history_AG_BiGRU_exp{exp_id}.json")

    if os.path.exists(path_sc) and os.path.exists(path_ag):
        with open(path_sc, 'r') as f:
            sc = json.load(f)['Train_Loss']
        with open(path_ag, 'r') as f:
            ag = json.load(f)['Train_Loss']
        return sc, ag
    else:
        print(f"❌ 错误: 找不到 {subject_id} 的 Exp{exp_id} 数据文件")
        return [], []


# === 3. 通用绘图函数 (无标题版) ===
def draw_pure_plot(subject, exp, output_name, add_arrow=False):
    loss_sc, loss_ag = get_data(subject, exp)
    if not loss_sc: return

    # 创建单幅画布 (尺寸适中，方便插入文档)
    plt.figure(figsize=(7, 5.5), dpi=300)

    # 画线
    plt.plot(loss_sc, label='S-C-BiGRU', linestyle='--', color='gray', linewidth=2.5, alpha=0.9)
    plt.plot(loss_ag, label='AG-BiGRU', color='#d62728', linewidth=3)

    # --- 关键修改：去掉了 plt.title(...) ---
    # 仅保留坐标轴标签 (加粗)
    plt.xlabel('Epochs', fontsize=16, fontweight='bold')
    plt.ylabel('Training Loss', fontsize=16, fontweight='bold')

    # 图例 (保留边框以区分曲线)
    plt.legend(fontsize=13, loc='upper right', frameon=True, edgecolor='black', fancybox=False)

    # 网格与范围
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.ylim(0, 1.65)  # 统一纵坐标
    plt.xlim(0, 75 if subject == 'Sub01' else 70)  # 横坐标微调

    # === 特殊处理: Sub02 的箭头标注 ===
    if add_arrow:
        arrow_x = 65
        if len(loss_sc) > arrow_x:
            y_top = loss_sc[arrow_x]
            y_bottom = loss_ag[arrow_x]
            gap_val = y_top - y_bottom
            mid_y = (y_top + y_bottom) / 2

            # 双向箭头
            plt.annotate('', xy=(arrow_x, y_bottom), xytext=(arrow_x, y_top),
                         arrowprops=dict(arrowstyle='<->', linewidth=2, color='black'))
            # 文字说明
            plt.text(arrow_x - 2, mid_y, f'Gap\n~{gap_val:.2f}',
                     ha='right', va='center', fontsize=13, fontweight='bold')

    plt.tight_layout()

    # === 保存图片 ===
    # 建议使用 PDF 格式插入论文 (矢量图，无损)
    # 同时生成 PNG 方便快速查看
    save_path_png = os.path.join(base_dir, f"{output_name}.png")
    save_path_pdf = os.path.join(base_dir, f"{output_name}.pdf")

    plt.savefig(save_path_png, bbox_inches='tight', dpi=300)
    plt.savefig(save_path_pdf, bbox_inches='tight')

    print(f"✅ 图片已生成: {output_name} (无标题版)")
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