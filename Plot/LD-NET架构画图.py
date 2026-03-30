import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as lines


def draw_paper_ready_architecture():
    # --- 1. 画布设置 ---
    # 增加高度以容纳底部的细节模块
    fig, ax = plt.subplots(figsize=(16, 14))
    ax.set_aspect('equal')
    ax.axis('off')

    # 字体设置
    try:
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
    except:
        pass

    # --- 2. 主网络参数配置 (保持你现在的正确数值) ---
    layers = [
        ("Input", 1.0, 0.3, 'input', 9),
        ("Enc1", 1.0, 0.8, 'block', 48),
        ("Enc2", 0.5, 1.2, 'block', 96),
        ("Enc3", 0.25, 1.6, 'block', 192),
        ("Bridge", 0.125, 2.4, 'block', 384),  # Bottleneck
        ("Dec3", 0.25, 1.6, 'block', 192),
        ("Dec2", 0.5, 1.2, 'block', 96),
        ("Dec1", 1.0, 0.8, 'block', 48),
        ("Noise", 1.0, 0.3, 'output', 9)
    ]

    colors = {
        'input': '#E0E0E0', 'block': '#D1E5F0',
        'output': '#FDDBC7', 'clean': '#A1D99B',
        'sub_block': '#FFF2CC',  # 米黄色，对应你的子模块颜色
        'dashed_box': '#333333'
    }

    start_x = 0
    gap = 4.0  # 稍微拉开一点间距
    h_factor = 16
    w_factor = 0.8

    coords = []

    # --- 3. 绘制主干 (U-Net) ---
    for i, (label, h_s, w_s, c_type, ch_num) in enumerate(layers):
        h = h_s * h_factor
        w = w_s * w_factor
        x = start_x
        y = -h / 2

        rect = patches.Rectangle((x, y), w, h, linewidth=1.2, edgecolor='#333333', facecolor=colors[c_type], zorder=2)
        ax.add_patch(rect)

        # 红色字体标注通道数
        ax.text(x + w / 2, y + h + 0.8, str(ch_num), ha='center', va='bottom', fontsize=12, fontweight='bold',
                color='#D6604D')

        coords.append({
            'center': (x + w / 2, 0), 'right': (x + w, 0), 'left': (x, 0),
            'top': (x + w / 2, h / 2), 'idx': i, 'h_scale': h_s
        })
        start_x += w + gap

    # --- 4. 绘制连接线 ---
    for i in range(len(coords) - 1):
        curr, next_l = coords[i], coords[i + 1]

        if next_l['h_scale'] < curr['h_scale']:  # Down
            arrow = patches.FancyArrowPatch(
                posA=(curr['center'][0], -curr['h_scale'] * h_factor / 2 - 2),
                posB=(next_l['center'][0], -curr['h_scale'] * h_factor / 2 - 2),
                connectionstyle="arc3,rad=0.3", color="#EF8A62", arrowstyle='->', mutation_scale=15, lw=2
            )
            ax.add_patch(arrow)
        elif next_l['h_scale'] > curr['h_scale']:  # Up
            arrow = patches.FancyArrowPatch(
                posA=(curr['center'][0], curr['h_scale'] * h_factor / 2 + 2),
                posB=(next_l['center'][0], curr['h_scale'] * h_factor / 2 + 2),
                connectionstyle="arc3,rad=-0.3", color="#998EC3", arrowstyle='->', mutation_scale=15, lw=2
            )
            ax.add_patch(arrow)
        elif i == len(coords) - 2:  # Last straight line
            ax.annotate("", xy=next_l['left'], xytext=curr['right'],
                        arrowprops=dict(arrowstyle="->", color="black", lw=1.5))

    # Skip Connections
    for s, e in [(1, 7), (2, 6), (3, 5)]:
        ax.annotate("", xy=coords[e]['left'], xytext=coords[s]['right'],
                    arrowprops=dict(arrowstyle="->", color="#999999", linestyle="--", lw=1.5))

    # --- 5. 绘制去噪逻辑 (Input - Noise) ---
    input_xy, noise_xy = coords[0]['top'], coords[-1]['right']
    final_x = noise_xy[0] + 6
    minus_x = noise_xy[0] + 3

    # 减号
    ax.add_patch(patches.Circle((minus_x, 0), radius=0.8, edgecolor='black', facecolor='white', zorder=10))
    ax.text(minus_x, 0, "-", ha='center', va='center', fontsize=16, fontweight='bold')

    # 连线
    ax.annotate("", xy=(minus_x - 0.8, 0), xytext=noise_xy, arrowprops=dict(arrowstyle="->", lw=1.5))  # Noise -> Minus
    path_y = h_factor / 2 + 5
    line_x = [input_xy[0], input_xy[0], minus_x, minus_x]
    line_y = [input_xy[1], path_y, path_y, 0.8]  # Input 绕过上方
    ax.add_line(lines.Line2D(line_x, line_y, color='black', lw=1.5))
    ax.annotate("", xy=(minus_x, 0.8), xytext=(minus_x, 1), arrowprops=dict(arrowstyle="->", color="black", lw=1.5))

    # 结果
    ax.annotate("", xy=(final_x, 0), xytext=(minus_x + 0.8, 0), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.add_patch(patches.Rectangle((final_x, -h_factor / 2), w_factor, h_factor, linewidth=1.2, edgecolor='#333333',
                                   facecolor=colors['clean']))
    ax.text(final_x + w_factor / 2, -h_factor / 2 - 2, "Denoised", ha='center', fontsize=11, fontweight='bold')

    # ==========================================
    # --- 6. 核心修改：绘制详细的 "Double Conv" 模块 ---
    # ==========================================

    # 确定模块的中心位置 (放在主图下方)
    module_center_x = (start_x + final_x) / 2
    module_y = -22  # 纵坐标

    # 虚线框大小
    box_w, box_h = 24, 6
    box_x = module_center_x - box_w / 2
    box_y = module_y - box_h / 2

    # 画大虚线框
    dashed_box = patches.Rectangle((box_x, box_y), box_w, box_h, fill=False, linestyle='--', linewidth=2,
                                   edgecolor='#333333')
    ax.add_patch(dashed_box)

    # 标题
    ax.text(module_center_x, box_y + box_h + 0.5, "Double Convolution Module Structure", ha='center', va='bottom',
            fontsize=12, fontweight='bold')

    # 子模块组件 (Conv -> BN -> ReLU -> Drop)
    sub_components = ["Conv1D", "Batch\nNorm", "ReLU", "Drop\n(0.2)"]
    comp_w = 3.5
    comp_h = 2.5
    comp_gap = 1.5

    # 计算起始位置使其居中
    total_comp_width = len(sub_components) * comp_w + (len(sub_components) - 1) * comp_gap
    curr_comp_x = module_center_x - total_comp_width / 2

    for idx, name in enumerate(sub_components):
        # 画组件框
        rect = patches.FancyBboxPatch((curr_comp_x, module_y - comp_h / 2), comp_w, comp_h,
                                      boxstyle="round,pad=0.1",
                                      linewidth=1.2, edgecolor='#E6AC00', facecolor=colors['sub_block'])
        ax.add_patch(rect)
        ax.text(curr_comp_x + comp_w / 2, module_y, name, ha='center', va='center', fontsize=10)

        # 画箭头 (除了最后一个)
        if idx < len(sub_components) - 1:
            ax.annotate("", xy=(curr_comp_x + comp_w + comp_gap, module_y),
                        xytext=(curr_comp_x + comp_w, module_y),
                        arrowprops=dict(arrowstyle="->", color="black", lw=1.2))

        curr_comp_x += comp_w + comp_gap

    # 添加 "x2" 标记
    ax.text(curr_comp_x + 0.5, module_y, r"$\times 2$", fontsize=16, va='center', fontweight='bold')

    # 关键：加一个指向图例的关联说明
    # 意思是：主图里的浅蓝色柱子 = 这个模块
    ax.text(box_x, box_y - 1.5, "* Applied to all Encoder/Decoder blocks", fontsize=10, style='italic', color='#555555')

    # --- 7. 普通图例 (解释箭头颜色) ---
    legend_y = -32
    legend_items = [
        ("Down (Pool)", "#EF8A62"),
        ("Up (TransConv)", "#998EC3"),
        ("Skip (Cat)", "#999999")
    ]
    lx = 5
    for text, col in legend_items:
        ax.text(lx, legend_y, "■", color=col, fontsize=18, va='center')
        ax.text(lx + 1.5, legend_y, text, va='center', fontsize=11)
        lx += 10

    # 调整视野
    ax.set_xlim(-4, final_x + 6)
    ax.set_ylim(-35, 18)  # 拉低底界以显示所有内容

    plt.tight_layout()  # 这次应该不会报错，因为我们手动设了很大的figsize
    plt.show()


if __name__ == "__main__":
    draw_paper_ready_architecture()