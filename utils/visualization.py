"""
可视化工具模块
"""
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from datetime import datetime


def calculate_psnr(img1, img2):
    """计算 PSNR"""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100
    PIXEL_MAX = 1.0
    return 20 * torch.log10(PIXEL_MAX / torch.sqrt(mse))


def create_output_dir(base_dir='outputs'):
    """创建带时间戳的输出目录"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(base_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def save_image(tensor, path):
    """
    保存 Tensor 图像
    Args:
        tensor: [C, H, W] 或 [1, C, H, W]
        path: 保存路径
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    
    # 转换为 numpy
    img_np = tensor.cpu().detach().numpy()
    
    # [C, H, W] -> [H, W, C]
    if img_np.shape[0] == 1:  # 灰度
        img_np = img_np.squeeze(0)
        plt.imsave(path, img_np, cmap='gray')
    else:  # RGB
        img_np = np.transpose(img_np, (1, 2, 0))
        # Clip
        img_np = np.clip(img_np, 0, 1)
        plt.imsave(path, img_np)


def plot_comparison(noisy, denoised, ground_truth=None, title='Denoising Result', save_path=None):
    """
    绘制对比图
    
    Args:
        noisy: 噪声图像 Tensor
        denoised: 降噪图像 Tensor
        ground_truth: 原始图像 Tensor (可选)
        save_path: 保存路径 (可选)
    """
    # 转换为 numpy 并调整维度
    def to_numpy(t):
        if t.dim() == 4:
            t = t.squeeze(0)
        img = t.cpu().detach().numpy()
        if img.shape[0] in [3, 4]:
            img = np.transpose(img, (1, 2, 0))
        return np.clip(img[:,:,:3], 0, 1)  # 只取前3个通道用于显示

    n_imgs = 3 if ground_truth is not None else 2
    fig, axes = plt.subplots(1, n_imgs, figsize=(5 * n_imgs, 5))
    
    axes[0].imshow(to_numpy(noisy))
    axes[0].set_title('Noisy Input')
    axes[0].axis('off')
    
    axes[1].imshow(to_numpy(denoised))
    axes[1].set_title('Denoised Output')
    axes[1].axis('off')
    
    if ground_truth is not None:
        axes[2].imshow(to_numpy(ground_truth))
        axes[2].set_title('Ground Truth')
        axes[2].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"对比图已保存到: {save_path}")
    
    plt.close()


def plot_training_curves(loss_history, val_psnr_history=None, save_dir='checkpoints'):
    """绘制训练曲线"""
    plt.figure(figsize=(10, 5))
    
    # 绘制 Loss
    if val_psnr_history:
        plt.subplot(1, 2, 1)
    else:
        plt.subplot(1, 1, 1)
        
    plt.plot(loss_history, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.legend()
    plt.grid(True)
    
    # 绘制 PSNR
    if val_psnr_history:
        plt.subplot(1, 2, 2)
        plt.plot(val_psnr_history, label='Validation PSNR', color='orange')
        plt.xlabel('Epoch')
        plt.ylabel('PSNR (dB)')
        plt.title('Validation PSNR Curve')
        plt.legend()
        plt.grid(True)
    
    save_path = os.path.join(save_dir, 'training_curve.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"训练曲线已保存到: {save_path}")
    
    plt.close()
