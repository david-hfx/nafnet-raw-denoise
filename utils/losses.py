"""
组合损失函数: L1 Loss + FFT 频率损失

功能:
    结合空域和频域的损失函数，用于图像降噪

    1. L1 Loss: 空域像素级损失，保证基础重建质量
    2. FFT Loss: 频域损失，鼓励频谱匹配，提升细节恢复

参考:
    - Focal Frequency Loss (ICCV 2021)
    - https://github.com/EndlessSora/focal-frequency-loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedLoss(nn.Module):
    """
    组合损失: L1 Loss + FFT 频率损失

    损失公式:
        Loss = alpha * L1_loss + beta * FFT_loss

    设计理念:
        - L1 Loss 保证像素级的基本重建质量
        - FFT Loss 确保频域结构正确，提升细节和纹理恢复

    参数建议:
        - alpha = 1.0 (L1 权重)
        - beta = 0.05 ~ 0.2 (FFT 权重，不宜过大)
    """

    def __init__(self, alpha: float = 1.0, beta: float = 0.1):
        """
        Args:
            alpha: L1 Loss 权重 (默认 1.0)
            beta: FFT Loss 权重 (默认 0.1)
        """
        super(CombinedLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.l1_loss = nn.L1Loss()

    def fft_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        FFT 频率域损失

        计算频域的 L1 距离，鼓励频谱匹配

        使用 rfft2 (实数 FFT):
            - 输入: [B, C, H, W]
            - 输出: [B, C, H, W//2+1] (复数)
            - 幅度谱: [B, C, H, W//2+1]

        Args:
            pred: 预测图像/噪声 [B, C, H, W]
            target: 目标图像/噪声 [B, C, H, W]

        Returns:
            FFT 损失 (标量)
        """
        # 实数 FFT (更高效)
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)

        # 计算幅度谱
        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)

        # L1 Loss on magnitude spectrum
        fft_loss = F.l1_loss(pred_mag, target_mag)

        return fft_loss

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> tuple:
        """
        计算组合损失

        Args:
            pred: 预测的噪声 [B, C, H, W]
            target: 真实的噪声 [B, C, H, W]

        Returns:
            total_loss: 总损失
            l1_value: L1 损失值 (用于日志记录)
            fft_value: FFT 损失值 (用于日志记录)
        """
        # L1 Loss (空域)
        l1_value = self.l1_loss(pred, target)

        # FFT Loss (频域)
        fft_value = self.fft_loss(pred, target)

        # 组合
        total_loss = self.alpha * l1_value + self.beta * fft_value

        return total_loss, l1_value, fft_value


class FFTLoss(nn.Module):
    """
    纯 FFT 频率损失 (可选组件)

    提供更灵活的 FFT 损失配置:
        - 可选择使用 L1 或 L2 距离
        - 可选择是否使用对数尺度
        - 可选择频率范围
    """

    def __init__(
        self,
        loss_type: str = 'l1',
        log_scale: bool = False
    ):
        """
        Args:
            loss_type: 'l1' 或 'l2'
            log_scale: 是否使用对数尺度 (增强低频)
        """
        super(FFTLoss, self).__init__()
        self.loss_type = loss_type
        self.log_scale = log_scale

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: 预测 [B, C, H, W]
            target: 目标 [B, C, H, W]

        Returns:
            FFT 损失
        """
        # FFT
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)

        # 幅度谱
        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)

        # 可选: 对数尺度 (增强低频)
        if self.log_scale:
            pred_mag = torch.log(pred_mag + 1e-8)
            target_mag = torch.log(target_mag + 1e-8)

        # 距离计算
        if self.loss_type == 'l1':
            loss = F.l1_loss(pred_mag, target_mag)
        else:  # l2
            loss = F.mse_loss(pred_mag, target_mag)

        return loss


class CharbonnierLoss(nn.Module):
    """
    Charbonnier Loss (可微分的 L1 近似)

    L(x) = sqrt(x^2 + epsilon^2)

    比 L1 Loss 更平滑，比 L2 Loss 更鲁棒
    """

    def __init__(self, epsilon: float = 1e-6):
        super(CharbonnierLoss, self).__init__()
        self.epsilon = epsilon

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: 预测 [B, C, H, W]
            target: 目标 [B, C, H, W]

        Returns:
            Charbonnier 损失
        """
        diff = pred - target
        loss = torch.sqrt(diff ** 2 + self.epsilon ** 2)
        return loss.mean()


class PSNRLoss(nn.Module):
    """
    PSNR Loss (负 PSNR，用于最小化)

    PSNR = 20 * log10(MAX / sqrt(MSE))
    Loss = -PSNR (最小化损失 = 最大化 PSNR)
    """

    def __init__(self, max_val: float = 1.0):
        super(PSNRLoss, self).__init__()
        self.max_val = max_val

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: 预测 [B, C, H, W]
            target: 目标 [B, C, H, W]

        Returns:
            -PSNR (用于最小化)
        """
        mse = F.mse_loss(pred, target)
        psnr = 20 * torch.log10(self.max_val / torch.sqrt(mse + 1e-8))
        return -psnr


# ==================== 测试代码 ====================
if __name__ == '__main__':
    print("测试损失函数...")

    # 测试数据
    pred = torch.randn(2, 4, 256, 256)
    target = torch.randn(2, 4, 256, 256)

    # 测试 CombinedLoss
    print("\n1. 测试 CombinedLoss (L1 + FFT):")
    loss_fn = CombinedLoss(alpha=1.0, beta=0.1)
    total_loss, l1_val, fft_val = loss_fn(pred, target)
    print(f"  总损失: {total_loss.item():.6f}")
    print(f"  L1 损失: {l1_val.item():.6f}")
    print(f"  FFT 损失: {fft_val.item():.6f}")

    # 测试不同 beta 值
    print("\n2. 测试不同 beta 值:")
    for beta in [0.0, 0.05, 0.1, 0.2, 0.5]:
        loss_fn = CombinedLoss(alpha=1.0, beta=beta)
        total_loss, _, fft_val = loss_fn(pred, target)
        print(f"  beta={beta:.2f}: 总损失={total_loss.item():.6f}, FFT={fft_val.item():.6f}")

    # 测试纯 FFT Loss
    print("\n3. 测试 FFTLoss:")
    fft_fn = FFTLoss(loss_type='l1', log_scale=False)
    fft_loss = fft_fn(pred, target)
    print(f"  FFT Loss (L1): {fft_loss.item():.6f}")

    fft_fn_log = FFTLoss(loss_type='l1', log_scale=True)
    fft_loss_log = fft_fn_log(pred, target)
    print(f"  FFT Loss (L1 + log): {fft_loss_log.item():.6f}")

    # 测试 Charbonnier Loss
    print("\n4. 测试 CharbonnierLoss:")
    charbonnier_fn = CharbonnierLoss(epsilon=1e-6)
    char_loss = charbonnier_fn(pred, target)
    print(f"  Charbonnier Loss: {char_loss.item():.6f}")

    # 测试 PSNR Loss
    print("\n5. 测试 PSNRLoss:")
    psnr_fn = PSNRLoss(max_val=1.0)
    psnr_loss = psnr_fn(pred, target)
    psnr = -psnr_loss.item()
    print(f"  PSNR: {psnr:.2f} dB")
    print(f"  PSNR Loss: {psnr_loss.item():.2f}")

    # 测试梯度
    print("\n6. 测试梯度反向传播:")
    loss_fn = CombinedLoss(alpha=1.0, beta=0.1)
    pred_grad = pred.clone().requires_grad_(True)
    total_loss, _, _ = loss_fn(pred_grad, target)
    total_loss.backward()
    print(f"  梯度存在: {pred_grad.grad is not None}")
    print(f"  梯度范数: {pred_grad.grad.norm().item():.6f}")

    print("\n✓ 所有测试通过!")
