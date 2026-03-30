import os
import json
import matplotlib.pyplot as plt
import numpy as np

# === 1. 设置文件路径 (根据你刚才提供的路径) ===
# 假设我们对比 Sub01 的第 1 次实验 (通常 Sub01 数据质量较好，适合做展示)
subject_id = 'Sub01'
exp_id = 1

# Baseline 文件的完整路径
file_sc = fr"D:\Users\王云通\Desktop\LD_Net_Online_Classification\增加创新点\SC_BiGRU\{subject_id}\loss_history_SC_BiGRU_exp{exp_id}.json"

# Ours 文件的完整路径
file_ag = fr"D:\Users\王云通\Desktop\LD_Net_Online_Classification\增加创新点\AG_BiGRU\{subject_id}\loss_history_AG_BiGRU_exp{exp_id}.json"

# === 2. 读取数据 ===
try:
    with open(file_sc, 'r') as f:
        data_sc = json.load(f)
        loss_sc = data_sc['Train_Loss']

    with open(file_ag, 'r') as f:
        data_ag = json.load(f)
        loss_ag = data_ag['Train_Loss']

    print(f"✅ 数据读取成功！")
    print(f"   SC_BiGRU 长度: {len(loss_sc)} epochs")
    print(f"   AG_BiGRU 长度: {len(loss_ag)} epochs")

    # === 3. 开始画图 (论文出版级格式) ===
    # 设置画布大小
    plt.figure(figsize=(10, 6), dpi=300)

    # 画 Baseline (灰色虚线，代表旧方法)
    # alpha=0.8 让它稍微淡一点，不抢风头
    plt.plot(loss_sc, label='Baseline (S-C-BiGRU)', linestyle='--', color='gray', linewidth=2, alpha=0.8)

    # 画 Ours (红色实线，代表你的创新)
    # 红色代表重点，实线代表稳定
    plt.plot(loss_ag, label='Ours (AG-BiGRU)', color='#d62728', linewidth=2.5)

    # === 4. 美化图表 ===
    plt.title(f'Training Convergence Comparison ({subject_id})', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Epochs', fontsize=14, fontweight='bold')
    plt.ylabel('Training Loss', fontsize=14, fontweight='bold')

    # 图例放在右上角，带阴影
    plt.legend(fontsize=12, loc='upper right', frameon=True, shadow=True)

    # 加上网格，方便看数值
    plt.grid(True, linestyle=':', alpha=0.6)

    # 设置横坐标范围 (假设跑了100轮)
    plt.xlim(0, len(loss_sc))

    # 紧凑布局，防止文字被切掉
    plt.tight_layout()

    # === 5. 保存图片 ===
    # 保存到“增加创新点”这个根目录下
    save_dir = r"D:\Users\王云通\Desktop\LD_Net_Online_Classification\增加创新点"
    save_path = os.path.join(save_dir, 'Convergence_Comparison.png')

    plt.savefig(save_path, bbox_inches='tight')
    print(f"✅ 对比图已生成并保存到: {save_path}")

    # 显示图片
    plt.show()

except FileNotFoundError as e:
    print(f"❌ 找不到文件: {e}")
    print("请检查：")
    print(f"1. 文件夹里是否有 '{subject_id}' 这个子文件夹？")
    print("2. 是否真的跑了 exp1 (第一次实验)？")