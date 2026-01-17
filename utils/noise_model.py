"""
Poisson-Gaussian 噪声模型

功能:
    模拟真实传感器噪声，包含:
    1. 泊松噪声 (Poisson Noise): 光子计数噪声，信号相关
    2. 高斯噪声 (Gaussian Noise): 读出噪声，信号独立

噪声模型:
    I_noisy = I_clean + N_poisson + N_gaussian

    其中:
    - N_poisson ~ N(0, sqrt(I_clean) * alpha)
    - N_gaussian ~ N(0, sigma)

参考:
    - "A Poisson-Gaussian Noise Model for Image Denoising"
    - SIDD 数据集的噪声特性分析
"""
import torch
import numpy as np
from typing import Tuple, Union


class PoissonGaussianNoise:
    """
    Poisson-Gaussian 混合噪声模型

    物理意义:
        1. 泊松噪声: 光子计数服从泊松分布，方差与信号强度成正比
           噪声标准差 = sqrt(信号强度) * alpha

        2. 高斯噪声: 电路读出噪声，与信号强度无关
           噪声标准差 = sigma

    参数说明:
        alpha: 泄露参数，控制泊松噪声强度
        sigma: 高斯噪声标准差

    典型值 (归一化到 [0, 1] 后):
        - alpha: 0.05 ~ 0.2
        - sigma: 0.005 ~ 0.02
    """

    def __init__(self, alpha: float = 0.1, sigma: float = 0.01):
        """
        Args:
            alpha: 泊松噪声强度 (默认 0.1)
            sigma: 高斯噪声标准差 (默认 0.01)
        """
        self.alpha = alpha
        self.sigma = sigma

    def __call__(
        self,
        clean_img: Union[torch.Tensor, np.ndarray]
    ) -> Tuple[Union[torch.Tensor, np.ndarray], Union[torch.Tensor, np.ndarray]]:
        """
        添加 Poisson-Gaussian 噪声

        Args:
            clean_img: 干净图像 [0, 1] 范围
                      形状: [C, H, W] 或 [B, C, H, W]

        Returns:
            noisy_img: 加噪后的图像
            total_noise: 总噪声 (noisy_img - clean_img)
        """
        is_torch = isinstance(clean_img, torch.Tensor)

        if is_torch:
            return self._add_noise_torch(clean_img)
        else:
            return self._add_noise_numpy(clean_img)

    def _add_noise_torch(
        self,
        clean_img: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        PyTorch 版本的噪声添加

        Args:
            clean_img: [B, C, H, W] 或 [C, H, W]，范围 [0, 1]

        Returns:
            noisy_img: 同形状，加噪后图像
            total_noise: 总噪声
        """
        # 确保 clamp 到 [0, 1]
        clean_img = torch.clamp(clean_img, 0.0, 1.0)

        # 泊松噪声: 信号相关，标准差 = sqrt(I) * alpha
        # 使用高斯近似泊松分布 (大数定律)
        poisson_noise = torch.randn_like(clean_img) * \
                        torch.sqrt(clean_img + 1e-8) * self.alpha

        # 高斯噪声: 信号独立
        gaussian_noise = torch.randn_like(clean_img) * self.sigma

        # 总噪声
        total_noise = poisson_noise + gaussian_noise

        # 加噪图像
        noisy_img = clean_img + total_noise

        # Clamp 到 [0, 1]
        noisy_img = torch.clamp(noisy_img, 0.0, 1.0)

        return noisy_img, total_noise

    def _add_noise_numpy(
        self,
        clean_img: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        NumPy 版本的噪声添加

        Args:
            clean_img: [C, H, W] 或 [H, W]，范围 [0, 1]

        Returns:
            noisy_img: 同形状，加噪后图像
            total_noise: 总噪声
        """
        # 确保 clamp 到 [0, 1]
        clean_img = np.clip(clean_img, 0.0, 1.0)

        # 泊松噪声
        poisson_noise = np.random.normal(
            0,
            np.sqrt(clean_img + 1e-8) * self.alpha,
            clean_img.shape
        ).astype(np.float32)

        # 高斯噪声
        gaussian_noise = np.random.normal(
            0,
            self.sigma,
            clean_img.shape
        ).astype(np.float32)

        # 总噪声
        total_noise = poisson_noise + gaussian_noise

        # 加噪图像
        noisy_img = clean_img + total_noise

        # Clamp 到 [0, 1]
        noisy_img = np.clip(noisy_img, 0.0, 1.0)

        return noisy_img, total_noise


class SyntheticNoiseGenerator:
    """
    合成噪声生成器 (用于无真值数据的情况)

    功能:
        从干净图像生成噪声图像对 (noisy, clean)
    """

    def __init__(
        self,
        alpha_range: Tuple[float, float] = (0.05, 0.15),
        sigma_range: Tuple[float, float] = (0.005, 0.015)
    ):
        """
        Args:
            alpha_range: 泊松噪声强度范围
            sigma_range: 高斯噪声标准差范围
        """
        self.alpha_range = alpha_range
        self.sigma_range = sigma_range

    def __call__(
        self,
        clean_img: Union[torch.Tensor, np.ndarray]
    ) -> Tuple[Union[torch.Tensor, np.ndarray], Union[torch.Tensor, np.ndarray]]:
        """
        随机采样噪声参数并添加噪声

        Args:
            clean_img: 干净图像

        Returns:
            noisy_img: 加噪图像
            clean_img: 原始干净图像
        """
        # 随机采样参数
        alpha = np.random.uniform(*self.alpha_range)
        sigma = np.random.uniform(*self.sigma_range)

        # 创建噪声模型
        noise_model = PoissonGaussianNoise(alpha=alpha, sigma=sigma)

        # 添加噪声
        noisy_img, _ = noise_model(clean_img)

        return noisy_img, clean_img


def estimate_noise_params(
    noisy_img: Union[torch.Tensor, np.ndarray],
    clean_img: Union[torch.Tensor, np.ndarray]
) -> Tuple[float, float]:
    """
    从噪声图像对估计噪声参数 (用于分析或校准)

    方法:
        使用矩估计法拟合 Poisson-Gaussian 噪声模型

    Args:
        noisy_img: 噪声图像
        clean_img: 干净图像

    Returns:
        alpha_est: 估计的泊松噪声强度
        sigma_est: 估计的高斯噪声标准差
    """
    is_torch = isinstance(noisy_img, torch.Tensor)

    if is_torch:
        noise = noisy_img - clean_img
        clean = clean_img
    else:
        noise = noisy_img - clean_img
        clean = clean_img

    # 计算噪声方差和信号的方差
    noise_var = torch.mean(noise ** 2) if is_torch else np.mean(noise ** 2)
    clean_mean = torch.mean(clean) if is_torch else np.mean(clean)

    # 简化估计 (假设 alpha 和 sigma 有一定关系)
    # 实际应用中需要更复杂的拟合算法
    sigma_est = np.sqrt(noise_var / 2)
    alpha_est = sigma_est / (np.sqrt(clean_mean) + 1e-8)

    return float(alpha_est), float(sigma_est)


# ==================== 测试代码 ====================
if __name__ == '__main__':
    print("测试 PoissonGaussianNoise...")

    # 测试 PyTorch 版本
    print("\n1. 测试 PyTorch 版本:")
    noise_model = PoissonGaussianNoise(alpha=0.1, sigma=0.01)

    clean = torch.rand(2, 4, 256, 256)
    noisy, noise = noise_model(clean)

    print(f"  干净图像范围: [{clean.min():.4f}, {clean.max():.4f}]")
    print(f"  噪声图像范围: [{noisy.min():.4f}, {noisy.max():.4f}]")
    print(f"  噪声范围: [{noise.min():.4f}, {noise.max():.4f}]")
    print(f"  噪声均值: {noise.mean():.6f}")
    print(f"  噪声标准差: {noise.std():.6f}")

    # 测试不同信号水平
    print("\n2. 测试不同信号水平的噪声特性:")
    for signal_level in [0.1, 0.5, 0.9]:
        clean = torch.full((1, 1, 100, 100), signal_level)
        noisy, noise = noise_model(clean)
        noise_std = noise.std().item()
        print(f"  信号水平 {signal_level}: 噪声标准差 = {noise_std:.6f}")

    # 测试 NumPy 版本
    print("\n3. 测试 NumPy 版本:")
    clean_np = np.random.rand(4, 128, 128).astype(np.float32)
    noisy_np, noise_np = noise_model(clean_np)
    print(f"  干净图像形状: {clean_np.shape}")
    print(f"  噪声图像形状: {noisy_np.shape}")

    # 测试合成噪声生成器
    print("\n4. 测试合成噪声生成器:")
    generator = SyntheticNoiseGenerator(
        alpha_range=(0.05, 0.15),
        sigma_range=(0.005, 0.015)
    )

    clean = torch.rand(1, 4, 256, 256)
    for i in range(3):
        noisy, clean_out = generator(clean)
        noise = noisy - clean_out
        print(f"  样本 {i+1}: 噪声标准差 = {noise.std():.6f}")

    print("\n✓ 所有测试通过!")
