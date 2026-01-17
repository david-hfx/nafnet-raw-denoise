"""
validate_mat.py - 验证 data/test 中的 .mat 文件

功能:
    1. 自动寻找 data/test 中的 .mat 文件
    2. 提取 metadata (白平衡, CCM 等)
    3. 依次推理 RAW_RGB 或 raw 数组中的每张图
    4. 使用 ISP 渲染并生成原图与推理图的对比
"""

import os
import torch
import numpy as np
import scipy.io
import cv2
import matplotlib.pyplot as plt
from scipy.linalg import inv
from tqdm import tqdm

from models.nafnet import NAFNet
from config import ModelConfig, CHECKPOINT_DIR, OUTPUT_DIR

class SIDDISP:
    """参考 simple-camera-pipeline 实现的 SIDD 专用 ISP"""
    
    def __init__(self, metadata):
        # 统一处理 metadata，无论是 dict 还是 recarray
        self.meta = self._process_meta(metadata)
        
        # 标准 XYZ 到 sRGB 矩阵 (D65)
        self.xyz2srgb = np.array([
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252]
        ])
        self.xyz2srgb /= np.sum(self.xyz2srgb, axis=1, keepdims=True)

    def _process_meta(self, m):
        """解包复杂的 scipy.io metadata"""
        if isinstance(m, dict):
            return m
            
        processed = {}
        # 尝试递归解包 ndarray
        while isinstance(m, np.ndarray) and m.dtype.names is None and m.size > 0:
            m = m[0, 0] if m.ndim >= 2 else m[0]
            
        if hasattr(m, 'dtype') and m.dtype.names is not None:
            for name in m.dtype.names:
                val = m[name]
                # 进一步解包内部的 ndarray
                if isinstance(val, np.ndarray) and val.size > 0:
                    if val.ndim >= 2 and val.shape[0] == 1 and val.shape[1] == 1:
                        val = val[0, 0]
                    elif val.ndim == 1 and val.size == 1:
                        val = val[0]
                processed[name] = val
        return processed

    def run(self, img_4ch):
        """
        img_4ch: [4, H, W] (RGGB 顺序), 0-1 float
        """
        img = img_4ch.copy()
        
        # 1. 白平衡 (White Balance)
        asn = self.meta.get('AsShotNeutral', np.array([1.0, 1.0, 1.0]))
        if isinstance(asn, np.ndarray):
            asn = asn.flatten()
        
        # RGGB 对应 gains: [1/r, 1/g, 1/g, 1/b]
        gains = np.array([1.0/asn[0], 1.0/asn[1], 1.0/asn[1], 1.0/asn[2]])
        for c in range(4):
            img[c] *= gains[c]
        
        # 2. 还原为单通道 Bayer 图像用于去马赛克
        C, H, W = img.shape
        bayer = np.zeros((H * 2, W * 2), dtype=np.float32)
        bayer[0::2, 0::2] = img[0] # R
        bayer[0::2, 1::2] = img[1] # G1
        bayer[1::2, 0::2] = img[2] # G2
        bayer[1::2, 1::2] = img[3] # B
        
        # 3. 去马赛克 (Demosaicing)
        bayer_uint16 = (np.clip(bayer, 0, 1) * 65535).astype(np.uint16)
        img_rgb_uint16 = cv2.cvtColor(bayer_uint16, cv2.COLOR_BayerRG2RGB)
        img_rgb = img_rgb_uint16.astype(np.float32) / 65535.0
        
        # 4. 色彩空间转换 (Camera -> XYZ -> sRGB)
        ccm = self.meta.get('ColorMatrix1')
        if ccm is not None:
            ccm = ccm.reshape(3, 3)
            # 归一化行和为 1
            row_sum = np.sum(ccm, axis=1, keepdims=True)
            ccm = ccm / (row_sum + 1e-8)
            # CCM 是从 XYZ 到 Camera，需要求逆
            try:
                cam2xyz = inv(ccm)
                cam2srgb = self.xyz2srgb @ cam2xyz
                h, w, c = img_rgb.shape
                img_rgb = img_rgb.reshape(-1, 3) @ cam2srgb.T
                img_rgb = img_rgb.reshape(h, w, 3)
            except:
                pass # 如果矩阵不可逆，跳过 CCM
        
        # 5. Gamma 校正
        img_rgb = np.clip(img_rgb, 0, 1)
        img_rgb = np.power(img_rgb, 1.0/2.2)
        
        # 6. S-Curve 增强
        img_rgb = 3 * (img_rgb**2) - 2 * (img_rgb**3)
        
        return np.clip(img_rgb, 0, 1)

def raw_to_4ch(raw_img):
    """
    将 Bayer RAW 转换为 4 通道 [R, G1, G2, B]
    假设 RAW 已经是 0-1 范围，或者需要根据 WhiteLevel 归一化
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

def load_model(device):
    """加载模型"""
    checkpoint_path = os.path.join(CHECKPOINT_DIR, 'best.pth')
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(CHECKPOINT_DIR, 'nafnet', 'best.pth')
        
    print(f"Loading model from: {checkpoint_path}")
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
        
    model.to(device)
    model.eval()
    return model

def main():
    test_dir = 'data/test'
    output_dir = os.path.join(OUTPUT_DIR, 'mat_validation_results')
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model = load_model(device)
    
    # 查找所有 .mat 文件
    mat_files = [f for f in os.listdir(test_dir) if f.endswith('.mat')]
    
    if not mat_files:
        print(f"Error: No .mat files found in {test_dir}")
        return

    for mat_name in mat_files:
        mat_path = os.path.join(test_dir, mat_name)
        print(f"\nProcessing: {mat_name}")
        
        try:
            data = scipy.io.loadmat(mat_path)
        except Exception as e:
            print(f"Failed to load {mat_name}: {e}")
            continue
            
        # 1. 提取 metadata
        metadata = data.get('metadata')
        if metadata is None:
            print(f"Warning: No 'metadata' key found in {mat_name}, using default.")
            metadata = {}
        
        isp = SIDDISP(metadata)
        
        # 2. 提取 raw 图像数组
        # 用户提到 RAW_RGB 或 raw
        raw_key = None
        for key in ['RAW_RGB', 'raw', 'BenchmarkNoisyBlocksRaw']:
            if key in data:
                raw_key = key
                break
        
        if raw_key is None:
            print(f"Error: No raw image key found in {mat_name}. Keys are: {data.keys()}")
            continue
            
        raw_array = data[raw_key]
        print(f"Found raw data with key: {raw_key}, shape: {raw_array.shape}")
        
        # 处理不同的维度情境
        # 常见 SIDD 结构可能是 [N, H, W] 或 [N, C, H, W]
        if raw_array.ndim == 2:
            raw_array = raw_array[np.newaxis, ...] # [1, H, W]
        
        # 依次推理每张图 (或者限制数量以免太多)
        max_images = min(10, len(raw_array))
        
        for i in tqdm(range(max_images), desc=f"Inference on {mat_name}"):
            # 获取单张 RAW
            # 假设结构是 [N, H, W]
            if raw_array.ndim == 3:
                raw_img = raw_array[i].astype(np.float32)
                # 检查是否需要归一化 (如果是 uint16)
                if raw_img.max() > 1.0:
                    white_level = isp.meta.get('WhiteLevel', 16383)
                    black_level = isp.meta.get('BlackLevel', 1024)
                    if isinstance(white_level, np.ndarray): white_level = white_level.flatten()[0]
                    if isinstance(black_level, np.ndarray): black_level = black_level.flatten()[0]
                    raw_img = (raw_img - black_level) / (white_level - black_level)
                    raw_img = np.clip(raw_img, 0, 1)
                
                noisy_4ch = raw_to_4ch(raw_img)
            elif raw_array.ndim == 4:
                # 可能是已经分好块了 [N, Block, H, W] 如 BenchmarkNoisyBlocksRaw
                # 或者 [N, H, W, 1] 甚至是 [N, H, W, 3]
                # 这里针对 BenchmarkNoisyBlocksRaw 特殊处理 [40, 32, 256, 256]
                if raw_key == 'BenchmarkNoisyBlocksRaw':
                    # 假定我们处理第 i 个场景的第 0 个块
                    raw_img = raw_array[i, 0].astype(np.float32)
                    noisy_4ch = raw_to_4ch(raw_img)
                else:
                    # 降级处理
                    raw_img = raw_array[i].squeeze().astype(np.float32)
                    if raw_img.ndim == 2:
                        noisy_4ch = raw_to_4ch(raw_img)
                    else:
                        print(f"Unsupported shape for image {i}: {raw_img.shape}")
                        continue
            else:
                print(f"Unsupported raw_array dim: {raw_array.ndim}")
                break
            
            # 3. 推理
            noisy_tensor = torch.from_numpy(noisy_4ch).unsqueeze(0).to(device)
            with torch.no_grad():
                noise_residual = model(noisy_tensor)
                denoised_tensor = noisy_tensor - noise_residual
            
            denoised_4ch = denoised_tensor.squeeze(0).cpu().numpy()
            
            # 4. ISP 渲染
            noisy_srgb = isp.run(noisy_4ch)
            denoised_srgb = isp.run(denoised_4ch)
            
            # 5. 可视化并保存
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))
            axes[0].imshow(noisy_srgb)
            axes[0].set_title(f"Original Noisy (sRGB)", fontsize=15)
            axes[0].axis('off')
            
            axes[1].imshow(denoised_srgb)
            axes[1].set_title(f"Denoised by NAFNet (sRGB)", fontsize=15, color='green')
            axes[1].axis('off')
            
            plt.tight_layout()
            save_name = f"{os.path.splitext(mat_name)[0]}_img{i:02d}_comparison.png"
            plt.savefig(os.path.join(output_dir, save_name), dpi=120)
            plt.close()

    print(f"\nAll done! Results saved in: {output_dir}")

if __name__ == '__main__':
    main()
