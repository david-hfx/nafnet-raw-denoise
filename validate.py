"""
NAFNet 验证脚本 - 生成对比图像

功能:
    - 加载训练好的模型
    - 在验证集上推理
    - 生成对比图像 (Noisy vs Denoised vs Ground Truth)
    - 保存结果到 outputs/nafnet/val_results/
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.nafnet import NAFNet
from data.sidd_raw_dataset import SIDDRawDataset
from config import ModelConfig, ValConfig, CHECKPOINT_DIR, OUTPUT_DIR, TRAIN_DATA_DIR


def load_model(checkpoint_path):
    """加载训练好的模型"""
    print(f"加载模型: {checkpoint_path}")

    # 创建模型
    model = NAFNet(
        in_channels=ModelConfig.IN_CHANNELS,
        out_channels=ModelConfig.OUT_CHANNELS,
        width=ModelConfig.WIDTH,
        num_enc_blocks=ModelConfig.NUM_ENC_BLOCKS,
        num_mid_blocks=ModelConfig.NUM_MID_BLOCKS,
        num_dec_blocks=ModelConfig.NUM_DEC_BLOCKS,
        expand_ratio=ModelConfig.EXPAND_RATIO,
    )

    # 加载权重
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model


def denoise_4ch(model, noisy_4ch, device):
    """
    对4通道RAW图像降噪

    Args:
        model: NAFNet模型
        noisy_4ch: 噪声图像 [4, H, W]
        device: 设备

    Returns:
        denoised_4ch: 降噪后图像 [4, H, W]
    """
    model.eval()
    with torch.no_grad():
        # 添加batch维度
        x = noisy_4ch.unsqueeze(0).to(device)  # [1, 4, H, W]

        # 推理
        noise_residual = model(x)  # [1, 4, H, W]

        # 残差相减: clean = noisy - noise
        denoised = x - noise_residual

        # 移除batch维度
        denoised = denoised.squeeze(0).cpu()

    return denoised


def raw_to_display(img_4ch):
    """
    将4通道RAW图像转换为可显示的RGB图像

    Args:
        img_4ch: [4, H, W] 格式的RAW图像 (R, G1, G2, B)

    Returns:
        rgb_img: [H*2, W*2, 3] RGB图像
    """
    r, g1, g2, b = img_4ch

    # 合并绿色通道
    h, w = r.shape
    rgb = np.zeros((h * 2, w * 2, 3), dtype=np.float32)

    # 填充Bayer模式 (RGGB)
    rgb[0::2, 0::2, 0] = r  # R
    rgb[0::2, 1::2, 1] = g1  # G1
    rgb[1::2, 0::2, 1] = g2  # G2
    rgb[1::2, 1::2, 2] = b  # B

    # 归一化到 [0, 1]
    rgb = np.clip(rgb, 0, None)
    max_val = rgb.max()
    if max_val > 0:
        rgb = rgb / max_val

    return rgb


def calculate_psnr(pred, target, max_val=1.0):
    """计算PSNR"""
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * np.log10(max_val / np.sqrt(mse))
    return psnr


def visualize_comparison(noisy, denoised, gt, save_path, scene_name, psnr_noisy, psnr_denoised):
    """
    生成对比图像

    Args:
        noisy: 噪声图像 [4, H, W]
        denoised: 降噪后图像 [4, H, W]
        gt: 真值图像 [4, H, W]
        save_path: 保存路径
        scene_name: 场景名称
        psnr_noisy: 噪声图像PSNR
        psnr_denoised: 降噪后PSNR
    """
    # 转换为显示格式
    noisy_rgb = raw_to_display(noisy)
    denoised_rgb = raw_to_display(denoised)
    gt_rgb = raw_to_display(gt)

    # 创建对比图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 第一行: 图像
    axes[0, 0].imshow(noisy_rgb)
    axes[0, 0].set_title(f'Noisy\nPSNR: {psnr_noisy:.2f} dB', fontsize=12)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(denoised_rgb)
    axes[0, 1].set_title(f'Denoised (NAFNet)\nPSNR: {psnr_denoised:.2f} dB', fontsize=12, color='green')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(gt_rgb)
    axes[0, 2].set_title('Ground Truth', fontsize=12)
    axes[0, 2].axis('off')

    # 第二行: 误差图
    # 计算误差
    error_noisy = np.abs(noisy_rgb - gt_rgb)
    error_denoised = np.abs(denoised_rgb - gt_rgb)

    # 显示误差热力图
    im1 = axes[1, 0].imshow(error_noisy.mean(axis=2), cmap='hot', vmin=0, vmax=0.1)
    axes[1, 0].set_title('Noisy Error Map', fontsize=10)
    axes[1, 0].axis('off')
    plt.colorbar(im1, ax=axes[1, 0], fraction=0.046)

    im2 = axes[1, 1].imshow(error_denoised.mean(axis=2), cmap='hot', vmin=0, vmax=0.1)
    axes[1, 1].set_title('Denoised Error Map', fontsize=10)
    axes[1, 1].axis('off')
    plt.colorbar(im2, ax=axes[1, 1], fraction=0.046)

    # PSNR对比柱状图
    axes[1, 2].bar(['Noisy', 'Denoised'], [psnr_noisy, psnr_denoised],
                   color=['red', 'green'], alpha=0.7)
    axes[1, 2].set_ylabel('PSNR (dB)', fontsize=10)
    axes[1, 2].set_title('PSNR Comparison', fontsize=10)
    axes[1, 2].set_ylim(min(psnr_noisy, psnr_denoised) - 5, max(psnr_noisy, psnr_denoised) + 5)
    axes[1, 2].grid(axis='y', alpha=0.3)

    plt.suptitle(f'Scene: {scene_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """主函数"""
    # 创建输出目录
    val_output_dir = os.path.join(OUTPUT_DIR, 'val_results')
    os.makedirs(val_output_dir, exist_ok=True)

    # 设备
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载模型
    checkpoint_path = os.path.join(CHECKPOINT_DIR, 'best.pth')
    model = load_model(checkpoint_path)
    model = model.to(device)

    # 创建验证数据集
    val_dataset = SIDDRawDataset(
        root_dir=TRAIN_DATA_DIR,
        subset='val',
        patch_size=ValConfig.VAL_CROP_SIZE if ValConfig.CENTER_CROP else 512,
        augment=False,
        unify_bayer=True
    )

    print(f"验证集大小: {len(val_dataset)}")

    # 统计
    psnr_list = []
    improvement_list = []

    # 生成对比图像
    print("\n生成对比图像...")
    for idx in tqdm(range(len(val_dataset))):
        # 获取数据
        noisy, noise = val_dataset[idx]
        gt = noisy - noise  # 真值

        # 如果需要中心裁剪
        if ValConfig.CENTER_CROP:
            _, h, w = noisy.shape
            crop_size = ValConfig.VAL_CROP_SIZE
            start_h = max(0, (h - crop_size) // 2)
            start_w = max(0, (w - crop_size) // 2)
            noisy = noisy[:, start_h:start_h+crop_size, start_w:start_w+crop_size]
            gt = gt[:, start_h:start_h+crop_size, start_w:start_w+crop_size]

        # 降噪
        denoised = denoise_4ch(model, noisy, device)

        # 转换为numpy
        noisy_np = noisy.numpy()
        denoised_np = denoised.numpy()
        gt_np = gt.numpy()

        # 计算PSNR
        psnr_noisy = calculate_psnr(noisy_np, gt_np)
        psnr_denoised = calculate_psnr(denoised_np, gt_np)
        improvement = psnr_denoised - psnr_noisy

        psnr_list.append(psnr_denoised)
        improvement_list.append(improvement)

        # 生成对比图
        scene_name = os.path.basename(val_dataset.scene_dirs[idx])
        save_path = os.path.join(val_output_dir, f'{scene_name}_comparison.png')

        # 归一化用于显示
        noisy_display = noisy_np / (noisy_np.max() + 1e-8)
        denoised_display = denoised_np / (denoised_np.max() + 1e-8)
        gt_display = gt_np / (gt_np.max() + 1e-8)

        visualize_comparison(
            noisy_display, denoised_display, gt_display,
            save_path, scene_name, psnr_noisy, psnr_denoised
        )

    # 打印统计结果
    print("\n" + "=" * 60)
    print("验证结果统计")
    print("=" * 60)
    print(f"平均 PSNR (Denoised): {np.mean(psnr_list):.2f} ± {np.std(psnr_list):.2f} dB")
    print(f"平均改善: {np.mean(improvement_list):.2f} ± {np.std(improvement_list):.2f} dB")
    print(f"最佳 PSNR: {np.max(psnr_list):.2f} dB")
    print(f"最差 PSNR: {np.min(psnr_list):.2f} dB")
    print(f"\n对比图像已保存到: {val_output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
