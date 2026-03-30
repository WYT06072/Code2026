import os
import numpy as np
import pandas as pd
import sys
import warnings
import re
import time
import multiprocessing
from functools import partial

# --- 导入 sEMG_LMR_Method 项目的函数 ---
# 假设此脚本与 .ipynb 位于同一目录，sys.path.append("..") 仍然有效
sys.path.append("..")
try:
    from utils.common_params import *
    from utils.processing_tools.processing import (
        signal2d_resampling,
        emg_filtering,
        Signal2dDenoise,
        data_nomalize,
        movement_classification_sample_segmentation
    )
    from sklearn.preprocessing import LabelEncoder
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保此脚本与 'UCI_processing.ipynb' 位于同一目录 (例如 'preProcessing' 文件夹下)")
    print("并且 'utils' 文件夹在上一级目录中。")
    sys.exit(1)


# ==============================================================================
#  定义并行处理的“工作函数”
#  (这部分与你之前的代码完全相同，无需修改)
# ==============================================================================
def process_subject_worker(subject,
                           current_denoise_method,
                           folder_map,
                           motion_files_suffix,
                           motion_string_labels,
                           data_root_base,
                           save_root,
                           label_encoder,
                           # 从 common_params 传入的值
                           window,
                           step,
                           raw_fs,
                           tar_fs,
                           normalize_method_to_use,
                           normalize_level_to_use):
    """
    处理单个受试者的所有动作文件并保存 .npz
    """

    # --- 【日志】在并行模式下，打印 subject 名称以跟踪进度 ---
    print(f'--- [PID: {os.getpid()}] 开始处理受试者: {subject} (方法: {current_denoise_method}) ---')

    subject_start_time = time.time()

    subject_all_segmented_samples = []
    subject_all_segmented_raw_labels = []
    subject_folder = folder_map[subject]  # 'A_TXT' or 'N_TXT'

    # --- 内部循环：处理每个运动 ---
    for k in range(len(motion_files_suffix)):
        action_start_time = time.time()

        motion_suffix = motion_files_suffix[k]
        motion_label_str = motion_string_labels[k]

        # --- 【日志】打印动作
        print(f'  [PID: {os.getpid()}] {subject}: 处理动作: {motion_label_str} ({motion_suffix}.txt)...')

        file_name = f'{subject}{motion_suffix}.txt'
        file_path = os.path.join(data_root_base, subject_folder, file_name)

        if not os.path.exists(file_path):
            print(f'    [PID: {os.getpid()}] {subject}: [警告] 文件未找到: {file_path}. 跳过此动作。')
            continue

        # --- 1. 加载单个运动的连续数据 ---
        data_df = None
        num_header_lines = None

        # --- 【重点】 自动查找数据起始行 (适配 6 行或 8+ 行等情况) ---
        try:
            data_start_line_index = -1
            with open(file_path, 'r', errors='ignore') as f_check_data:  # errors='ignore' 处理
                for idx, line_content in enumerate(f_check_data):
                    # 匹配第一个看起来像数据的行（至少5个数字/浮点数，用空格/tab分隔）
                    if re.match(r'^\s*[-+]?[\d\.]+(?:\s+[-+]?[\d\.]+){4,}\s*$', line_content.strip()):
                        data_start_line_index = idx
                        break
                    if idx > 20:  # 如果检查了20多行还没找到，停止
                        print(f"    [警告] 检查超过20行仍未找到数据起始行: {file_path}")
                        break

            if data_start_line_index != -1:
                num_header_lines = data_start_line_index  # 数据开始的行号 (0-based)
                print(f"      [PID: {os.getpid()}] {subject}: 判定数据开始于行号 (0-based): {num_header_lines}")
            else:
                print(
                    f"    [PID: {os.getpid()}] {subject}: [警告] 未能自动判定数据起始行: {file_path}. 将尝试使用默认值 6。")
                num_header_lines = 6  # 回退到默认值 6

        except Exception as header_e:
            print(f"    [PID: {os.getpid()}] {subject}: [警告] 查找数据起始行时出错: {header_e}. 将尝试使用默认值 6。")
            num_header_lines = 6
        # --- 查找结束 ---

        try:
            # --- 【重点】 初步读取：不强制 float, 不使用 nrows ---
            print(f"      [PID: {os.getpid()}] {subject}: 尝试初步读取 (skiprows={num_header_lines})...")
            data_df_raw = pd.read_csv(
                file_path,
                header=None,
                delim_whitespace=True,
                skiprows=num_header_lines,
                on_bad_lines='warn',
                encoding='latin1'
            )
            print(f"      [PID: {os.getpid()}] {subject}: 初步读取完成，原始形状: {data_df_raw.shape}")

            if data_df_raw.shape[1] < 5:
                print(
                    f"    [PID: {os.getpid()}] {subject}: [错误] 读取的数据列数少于5列 ({data_df_raw.shape[1]} 列)。跳过此文件。")
                continue

            # --- 清洗数据：尝试转换为数字，无法转换的行设为 NaN ---
            print(f"      [PID: {os.getpid()}] {subject}: 正在尝试将数据转换为数字并清洗...")
            data_df_numeric = data_df_raw.iloc[:, :5].apply(pd.to_numeric, errors='coerce')
            rows_with_any_nan = data_df_numeric.isnull().any(axis=1)

            if rows_with_any_nan.any():
                nan_row_indices = rows_with_any_nan[rows_with_any_nan].index
                print(
                    f"    [PID: {os.getpid()}] {subject}: [信息] 在 {file_name} 中发现 {len(nan_row_indices)} 行无效值（将被删除）。")
                data_df = data_df_numeric.dropna(axis=0, how='any')
                print(f"      [PID: {os.getpid()}] {subject}: 清洗后数据形状: {data_df.shape}")
                if data_df.empty:
                    print(f"    [PID: {os.getpid()}] {subject}: [警告] 清洗后数据为空: {file_path}. 跳过此文件。")
                    continue
            else:
                data_df = data_df_numeric
                print(f"      [PID: {os.getpid()}] {subject}: 数据类型转换成功，未发现无效值。")

        except Exception as e:
            print(f'    [PID: {os.getpid()}] {subject}: [错误] 读取或初步处理 {file_path} 失败: {e}. 跳过此文件。')
            continue

        if data_df is None or data_df.empty:
            print(f'    [PID: {os.getpid()}] {subject}: [警告] 未能成功加载或清洗数据为空: {file_path}. 跳过此文件。')
            continue

        # 1.2 关键：只取sEMG（前4列）
        emg_data_df = data_df.iloc[:, 0:4].copy()

        # --- 检查并处理数据中间的 NaN 或 Inf ---
        emg_data_df.replace([np.inf, -np.inf], np.nan, inplace=True)
        if emg_data_df.isnull().values.any():
            print(
                f'    [PID: {os.getpid()}] {subject}: [信息] 文件 {file_name} 中（可能在数据中间）发现 NaN 值。正在进行线性插值...')
            emg_data_df.interpolate(method='linear', axis=0, inplace=True, limit_direction='both')
            emg_data_df.fillna(0, inplace=True)

        emg_data_continuous = emg_data_df.values

        if emg_data_continuous.shape[0] < window:
            print(
                f'    [PID: {os.getpid()}] {subject}: [警告] 数据长度 ({emg_data_continuous.shape[0]}) 小于窗口大小 ({window}). 跳过此动作。')
            continue

        # 2.1 重采样
        X_resampled = signal2d_resampling(emg_data_continuous, raw_fs, tar_fs)
        # 2.2 滤波
        X_filtered = emg_filtering(X_resampled, tar_fs)

        # --- 2.3 降噪 ---
        print(
            f"      [PID: {os.getpid()}] {subject}: 正在应用 {current_denoise_method} 降噪 (Signal Length: {X_filtered.shape[0]})...")
        try:
            denoiser = Signal2dDenoise(data=X_filtered, denoise_method=current_denoise_method)
            X_denoised = denoiser.forward()
        except Exception as denoise_e:
            print(
                f"    [PID: {os.getpid()}] {subject}: [错误] 应用 {current_denoise_method} 降噪时出错: {denoise_e}. 跳过此动作。")
            continue

        # 2.4 归一化
        X_normalized = data_nomalize(X_denoised, normalize_method_to_use, normalize_level_to_use)
        # 3. 分窗
        print(f"      [PID: {os.getpid()}] {subject}: 正在分窗 (窗口 {window}, 步长 {step})...")
        try:
            segmented_samples_one_motion, segmented_labels_one_motion = movement_classification_sample_segmentation(
                motion_label_str, X_normalized, window, step
            )
        except Exception as segment_e:
            print(f"    [PID: {os.getpid()}] {subject}: [错误] 分窗时出错: {segment_e}. 跳过此动作。")
            continue

        subject_all_segmented_samples.append(segmented_samples_one_motion)
        subject_all_segmented_raw_labels.append(segmented_labels_one_motion)

        action_end_time = time.time()
        print(
            f"      [PID: {os.getpid()}] {subject}: 动作 '{motion_label_str}' 处理完成 (用时: {action_end_time - action_start_time:.2f} 秒)，得到 {segmented_samples_one_motion.shape[0]} 个窗口。")

    # --- 内部运动循环结束 ---

    if not subject_all_segmented_samples:
        print(f'  [PID: {os.getpid()}] {subject}: [错误] 未能成功处理任何动作。跳过此受试者。')
        return f"失败: {subject}"  # 返回失败信息

    try:
        final_X_segmented_before_swap = np.concatenate(subject_all_segmented_samples, axis=0)
        final_Y_raw_labels = np.concatenate(subject_all_segmented_raw_labels, axis=0)
    except ValueError as concat_e:
        print(f'  [PID: {os.getpid()}] {subject}: [错误] 合并样本/标签时出错: {concat_e}. 跳过此受试者。')
        return f"失败: {subject}"

    final_X_to_save = np.swapaxes(final_X_segmented_before_swap, 1, 2)
    final_Y_encoded_to_save = label_encoder.transform(final_Y_raw_labels)

    save_path = os.path.join(save_root, f'{subject}_targetTrainData.npz')
    try:
        np.savez(
            save_path,
            sub_emg_sample=final_X_to_save,
            sub_motion_label_encoded=final_Y_encoded_to_save
        )
        subject_end_time = time.time()
        print(
            f'  [PID: {os.getpid()}] ✅ 完成并保存 {subject}. (总用时: {subject_end_time - subject_start_time:.2f} 秒)')
        print(
            f'     [PID: {os.getpid()}] {subject}: 样本形状 (X): {final_X_to_save.shape}, 标签形状 (Y): {final_Y_encoded_to_save.shape}')
        return f"成功: {subject}"  # 返回成功信息
    except Exception as save_e:
        print(f'  [PID: {os.getpid()}] {subject}: [错误] 保存文件 {save_path} 时出错: {save_e}.')
        return f"失败: {subject}"


# ==============================================================================
#  定义主函数 (*** 这里有修改 ***)
# ==============================================================================
def main():
    warnings.filterwarnings("ignore")

    # === 1. 定义参数和路径 ===
    Nlist_full = [''.join([str(i + 1), 'N']) for i in range(11)]
    Alist_full = [''.join([str(i + 1), 'A']) for i in range(11)]

    # --- 选择 N1-5 和 A7-11 ---
    all_sub_lists = Nlist_full[:5] + Alist_full[6:]
    print(f"将处理的受试者列表 (共 {len(all_sub_lists)} 人): {all_sub_lists}")

    folder_map = {**{sub: 'N_TXT' for sub in Nlist_full}, **{sub: 'A_TXT' for sub in Alist_full}}
    motion_files_suffix = ['mar', 'sen', 'pie']
    motion_string_labels = ['walking', 'sitting', 'standing']

    data_root_base = 'E:\\基于肌电图的下肢运动模式识别\\Code2\\preProcessing\\UCI_rawData'
    save_root_base = 'E:\\基于肌电图的下肢运动模式识别\\Code2\\preProcessing\\UCI_trainData'

    denoise_methods_list = ['ICEEMDAN-PE-SVD']

    normalize_method_to_use = 'positive_negative_one'
    normalize_level_to_use = 'matrix'

    # --- 检查参数 (从 common_params.py 导入) ---
    print(f'--- 检查参数 (来自 common_params.py) ---')
    if C != 4 or num_classes != 3 or raw_fs != 1000 or tar_fs != 1000:
        print("!!!! 警告：common_params.py 中的参数与UCI数据集不匹配。请立即停止并修改 common_params.py !!!!")
        sys.exit(1)
    else:
        print("参数检查通过。")

    # --- 初始化标签编码器 ---
    label_encoder = LabelEncoder()
    label_encoder.fit(motion_string_labels)

    print('\n====== 开始处理所有去噪方法 ======')
    overall_start_time = time.time()

    # --- 遍历去噪方法 (串行) ---
    for current_denoise_method in denoise_methods_list:
        print(f'\n==================================================================================')
        print(f'============ 开始处理，使用去噪方法: {current_denoise_method} ===============')
        method_start_time = time.time()

        save_root = os.path.join(save_root_base, current_denoise_method)
        if not os.path.exists(save_root):
            os.makedirs(save_root)
            print(f'已创建目录: {save_root}')
        else:
            print(f'数据将保存到: {save_root}')

        # 使用 functools.partial 来固定 worker 函数的不变参数
        worker_with_fixed_args = partial(
            process_subject_worker,
            current_denoise_method=current_denoise_method,
            folder_map=folder_map,
            motion_files_suffix=motion_files_suffix,
            motion_string_labels=motion_string_labels,
            data_root_base=data_root_base,
            save_root=save_root,
            label_encoder=label_encoder,
            # 传入 common_params 的值
            window=window,
            step=step,
            raw_fs=raw_fs,
            tar_fs=tar_fs,
            normalize_method_to_use=normalize_method_to_use,
            normalize_level_to_use=normalize_level_to_use
        )

        # --- 【重点修改】 动态选择并行或串行 ---
        cpu_cores = os.cpu_count()
        if 'ICEEMDAN' in current_denoise_method:
            # 强制串行以避免 'daemonic' 错误
            print(f"\n检测到 {current_denoise_method} 方法。为避免进程冲突，强制使用串行处理。")
            print(f"\n--- [串行] 开始为 {len(all_sub_lists)} 名受试者启动处理... ---")

            results = []
            # 使用普通的 for 循环，在主进程中执行
            for subject in all_sub_lists:
                result = worker_with_fixed_args(subject)
                results.append(result)

        else:
            # 对于其他方法 (如 EMD-PE-SVD), 使用你设置的 3 个进程
            NUM_PROCESSES = 3
            print(f"\n检测到 {cpu_cores} 个CPU核心，将使用 {NUM_PROCESSES} 个进程并行处理。")
            print(f"\n--- [并行] 开始为 {len(all_sub_lists)} 名受试者启动 {NUM_PROCESSES} 个进程... ---")

            # 创建进程池并执行
            with multiprocessing.Pool(processes=NUM_PROCESSES) as pool:
                results = pool.map(worker_with_fixed_args, all_sub_lists)
        # --- 修改结束 ---

        print(f"\n--- [并行/串行] 方法 {current_denoise_method} 的所有受试者处理完成 ---")
        print(f"处理结果: {results}")

        method_end_time = time.time()
        print(f'  -> 方法 {current_denoise_method} 总用时: {(method_end_time - method_start_time) / 60:.2f} 分钟')

    print('\n====== 所有去噪方法处理指定受试者完毕 ======')
    overall_end_time = time.time()
    print(f'\n====== 全部处理总用时: {(overall_end_time - overall_start_time) / 60:.2f} 分钟 ======')


# ==============================================================================
#  程序入口
# ==============================================================================
if __name__ == "__main__":
    # 这是在 Windows 上运行 multiprocessing 所必需的
    multiprocessing.freeze_support()
    main()