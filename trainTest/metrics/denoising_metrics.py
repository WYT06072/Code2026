import torch


def calculate_rmse(y_true, y_pred):
    """
    计算均方根误差 (Root Mean Square Error)
    Shape: (Batch, C, Length)
    """
    # 计算 (y_true - y_pred) 的平方
    mse = torch.mean((y_true - y_pred) ** 2)
    # 开根号
    rmse = torch.sqrt(mse)
    return rmse


def calculate_snr(y_true_clean, y_pred_denoised):
    """
    计算信噪比 (Signal-to-Noise Ratio) in dB
    y_true_clean: 干净的黄金标准信号 (Y)
    y_pred_denoised: 模型预测的降噪信号 (Y_pred)

    SNR = 10 * log10( P_signal / P_noise )
    P_signal = mean(y_true_clean^2)
    P_noise = mean((y_true_clean - y_pred_denoised)^2)
    """

    # 1. 计算信号功率 P_signal
    # (B, C, L) -> (B*C*L) -> mean
    power_signal = torch.mean(y_true_clean ** 2)

    # 2. 计算噪声功率 P_noise (即 Y 和 Y_pred 之间的 MSE)
    power_noise = torch.mean((y_true_clean - y_pred_denoised) ** 2)

    # 3. 计算 SNR
    # 增加一个 epsilon 防止 power_noise 为 0 导致 log(inf)
    epsilon = 1e-9
    snr = 10 * torch.log10(power_signal / (power_noise + epsilon))

    return snr

@torch.no_grad()
def collapse_check(y_true, y_hat, x_noisy, eps=1e-9):
    """
    y_true, y_hat, x_noisy: (B,C,L) tensors in eval mode
    返回一个字典+bool，判断是否更像在复制输入
    """
    # 逐窗均值口径，稳定
    def mean_corr(a, b):
        a = a - a.mean(dim=(1,2), keepdim=True)
        b = b - b.mean(dim=(1,2), keepdim=True)
        num = (a*b).sum(dim=(1,2))
        den = (a.pow(2).sum(dim=(1,2)).sqrt() * b.pow(2).sum(dim=(1,2)).sqrt() + eps)
        return (num/den).mean().item()

    mse_y  = ((y_true - y_hat)**2).mean().item()
    mse_x  = ((x_noisy - y_hat)**2).mean().item()
    corr_y = mean_corr(y_true, y_hat)
    corr_x = mean_corr(x_noisy, y_hat)

    # 能量比例：预测是否整体被“压扁”
    eratio = (y_hat.pow(2).mean() / (y_true.pow(2).mean() + eps)).sqrt().item()

    # 坍塌启发式：更像X而不是Y，且和X的误差显著更小
    collapsed = (corr_x - corr_y > 0.2) and (mse_x < 0.7 * mse_y)

    return {
        "mse_to_Y": mse_y,
        "mse_to_X": mse_x,
        "corr_to_Y": corr_y,
        "corr_to_X": corr_x,
        "energy_ratio_hat_vs_Y": eratio,
        "collapsed_like_copyX": collapsed,
    }
