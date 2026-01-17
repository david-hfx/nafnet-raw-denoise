"""
Benchmark 测试集推理脚本

功能:
    - 加载 BenchmarkNoisyBlocksRaw.mat 测试数据
    - 使用训练好的 NAFNet 模型推理
    - 生成对比图像 (Noisy vs Denoised)
    - 保存结果到 outputs/test_results/
"""
import os
import torch
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.nafnet import NAFNet
from config import ModelConfig, CHECKPOINT_DIR, OUTPUT_DIR, BENCHMARK_MAT


def load_benchmark_data(mat_path):
    """
    加载 BenchmarkNoisyBlocksRaw.mat

    Returns:
        data: numpy array, shape [40, 32, 256, 256]
              40 个场景，每个场景 32 个块 (256x256)
    """
    print(f"加载测试数据: {mat_path}")
    mat_data = scipy.io.loadmat(mat_path)
    data = mat_data['BenchmarkNoisyBlocksRaw'].astype(np.float32)
    print(f"  数据形状: {data.shape}")
    return data


def raw_to_4ch(raw_img):
    """
    将 Bayer RAW 转换为 4 通道 [R, G1, G2, B]
    假设 Bayer 模式为 RGGB

    Args:
        raw_img: [H, W] RAW 图像

    Returns:
        [4, H//2, W//2] 4通道图像
    """
    H, W = raw_img.shape
    H = H // 2 * 2
    W = W // 2 * 2
    raw_img = raw_img[:H, :W]

    r = raw_img[0::2, 0::2]
    g1 = raw_img[0::2, 1::2]
    g2 = raw_img[1::2, 0::2]
    b = raw_img[1::2, 1::2]

    return np.stack([r, g1, g2, b], axis=0)


def four_ch_to_rgb(img_4ch):
    """
    将 4 通道转换为 RGB (用于可视化)

    Args:
        img_4ch: [4, H, W]

    Returns:
        [H*2, W*2, 3] RGB 图像
    """
    r, g1, g2, b = img_4ch
    h, w = r.shape
    rgb = np.zeros((h * 2, w * 2, 3), dtype=np.float32)

    # RGGB Bayer 模式
    rgb[0::2, 0::2, 0] = r  # R
    rgb[0::2, 1::2, 1] = g1  # G1
    rgb[1::2, 0::2, 1] = g2  # G2
    rgb[1::2, 1::2, 2] = b  # B

    # 归一化到 [0, 1]
    max_val = rgb.max()
    if max_val > 0:
        rgb = rgb / max_val

    return np.clip(rgb, 0, 1)


def load_model(checkpoint_path, device):
    """加载训练好的模型"""
    print(f"加载模型: {checkpoint_path}")

    model = NAFNet(
        in_channels=ModelConfig.IN_CHANNELS,
        out_channels=ModelConfig.OUT_CHANNELS,
        width=ModelConfig.WIDTH,
        num_enc_blocks=ModelConfig.NUM_ENC_BLOCKS,
        num_mid_blocks=ModelConfig.NUM_MID_BLOCKS,
        num_dec_blocks=ModelConfig.NUM_DEC_BLOCKS,
        expand_ratio=ModelConfig.EXPAND_RATIO,
    )

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()
    return model


def denoise_4ch(model, noisy_4ch, device):
    """对4通道RAW图像降噪"""
    with torch.no_grad():
        x = noisy_4ch.unsqueeze(0).to(device)  # [1, 4, H, W]
        noise_residual = model(x)  # [1, 4, H, W]
        denoised = (x - noise_residual).squeeze(0).cpu()
    return denoised.numpy()


def visualize_comparison(noisy_rgb, denoised_rgb, save_path, scene_idx, block_idx):
    """生成对比图"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Noisy
    axes[0].imshow(noisy_rgb)
    axes[0].set_title('Noisy Input', fontsize=12)
    axes[0].axis('off')

    # Denoised
    axes[1].imshow(denoised_rgb)
    axes[1].set_title('NAFNet Denoised', fontsize=12, color='green')
    axes[1].axis('off')

    # Error map
    error = np.abs(noisy_rgb - denoised_rgb).mean(axis=2)
    im = axes[2].imshow(error, cmap='hot', vmin=0, vmax=0.1)
    axes[2].set_title('Error Map', fontsize=12)
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046)

    plt.suptitle(f'Scene {scene_idx:03d} - Block {block_idx:03d}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """主函数"""
    # 创建输出目录
    test_output_dir = os.path.join(OUTPUT_DIR, 'test_results')
    os.makedirs(test_output_dir, exist_ok=True)

    # 设备
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载模型
    checkpoint_path = os.path.join(CHECKPOINT_DIR, 'nafnet', 'best.pth')
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(CHECKPOINT_DIR, 'best.pth')
    model = load_model(checkpoint_path, device)

    # 加载测试数据
    benchmark_data = load_benchmark_data(BENCHMARK_MAT)

    # 推理每个场景的每个块
    num_scenes = benchmark_data.shape[0]  # 40
    blocks_per_scene = benchmark_data.shape[1]  # 32

    print(f"\n开始推理...")
    print(f"  场景数: {num_scenes}")
    print(f"  每场景块数: {blocks_per_scene}")

    # 只处理每个场景的前 4 个块 (节省时间)
    blocks_to_process = 4

    for scene_idx in range(num_scenes):
        scene_dir = os.path.join(test_output_dir, f'scene_{scene_idx:03d}')
        os.makedirs(scene_dir, exist_ok=True)

        for block_idx in tqdm(range(blocks_to_process), desc=f'Scene {scene_idx:03d}'):
            # 获取 RAW 图像
            raw_img = benchmark_data[scene_idx, block_idx]  # [256, 256]

            # 转换为 4 通道
            noisy_4ch = raw_to_4ch(raw_img)  # [4, 128, 128]

            # 转换为 tensor
            noisy_tensor = torch.from_numpy(noisy_4ch)

            # 降噪
            denoised_4ch = denoise_4ch(model, noisy_tensor, device)  # [4, 128, 128]

            # 转换为 RGB 用于可视化
            noisy_rgb = four_ch_to_rgb(noisy_4ch)
            denoised_rgb = four_ch_to_rgb(denoised_4ch)

            # 保存对比图
            save_path = os.path.join(scene_dir, f'block_{block_idx:03d}_comparison.png')
            visualize_comparison(noisy_rgb, denoised_rgb, save_path, scene_idx, block_idx)

    print(f"\n完成! 结果保存在: {test_output_dir}")


if __name__ == '__main__':
    main()
