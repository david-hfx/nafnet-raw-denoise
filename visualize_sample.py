import os
import sys
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.linalg import inv

# 添加项目根目录
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.sidd_raw_dataset import SIDDRawDataset
import config

class SIDDISP:
    """参考 simple-camera-pipeline 实现的 SIDD 专用 ISP"""
    
    def __init__(self, metadata):
        self.meta = metadata
        # 标准 XYZ 到 sRGB 矩阵 (D65)
        self.xyz2srgb = np.array([
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252]
        ])
        # 归一化矩阵行和为 1，确保白点平衡
        self.xyz2srgb /= np.sum(self.xyz2srgb, axis=1, keepdims=True)

    def run(self, img_4ch):
        """
        img_4ch: torch.Tensor [4, H, W] (RGGB 顺序)
        """
        img = img_4ch.numpy().copy() # [4, H, W]
        
        # 1. 白平衡 (White Balance)
        asn = self.meta.get('AsShotNeutral', np.array([1.0, 1.0, 1.0]))
        # RGGB 对应 gains: [1/r, 1/g, 1/g, 1/b]
        gains = np.array([1.0/asn[0], 1.0/asn[1], 1.0/asn[1], 1.0/asn[2]])
        for c in range(4):
            img[c] *= gains[c]
        
        # 2. 还原为单通道 Bayer 图像
        C, H, W = img.shape
        bayer = np.zeros((H * 2, W * 2), dtype=np.float32)
        bayer[0::2, 0::2] = img[0] # R
        bayer[0::2, 1::2] = img[1] # G1
        bayer[1::2, 0::2] = img[2] # G2
        bayer[1::2, 1::2] = img[3] # B
        
        # 3. 去马赛克 (Demosaicing)
        # OpenCV 期望 uint8 或 uint16
        bayer_uint16 = (np.clip(bayer, 0, 1) * 65535).astype(np.uint16)
        img_rgb_uint16 = cv2.cvtColor(bayer_uint16, cv2.COLOR_BayerRG2RGB)
        img_rgb = img_rgb_uint16.astype(np.float32) / 65535.0
        
        # 4. 色彩空间转换 (Camera -> XYZ -> sRGB)
        ccm = self.meta.get('ColorMatrix1')
        if ccm is not None:
            ccm = ccm.reshape(3, 3)
            # 归一化行和为 1
            ccm /= np.sum(ccm, axis=1, keepdims=True)
            # CCM 是从 XYZ 到 Camera，需要求逆
            cam2xyz = inv(ccm)
            # 合并矩阵
            cam2srgb = self.xyz2srgb @ cam2xyz
            # 应用变换
            h, w, c = img_rgb.shape
            img_rgb = img_rgb.reshape(-1, 3) @ cam2srgb.T
            img_rgb = img_rgb.reshape(h, w, 3)
        
        # 5. Gamma 校正
        img_rgb = np.clip(img_rgb, 0, 1)
        img_rgb = np.power(img_rgb, 1.0/2.2)
        
        # 6. S-Curve 增强
        img_rgb = 3 * (img_rgb**2) - 2 * (img_rgb**3)
        
        return np.clip(img_rgb, 0, 1)

def main():
    target_scene = '0001_001_S6_00100_00060_3200_L'
    save_path = 'outputs/comparison_0001_refined.png'
    os.makedirs('outputs', exist_ok=True)
    
    # 初始化数据集
    dataset = SIDDRawDataset(
        root_dir=config.TRAIN_DATA_DIR,
        subset='all',
        patch_size=1024,
        augment=False,
        unify_bayer=True
    )
    
    idx = -1
    for i, d in enumerate(dataset.scene_dirs):
        if target_scene in d:
            idx = i; break
            
    if idx == -1:
        print("未找到场景")
        return

    noisy_raw, clean_raw, meta = dataset[idx]
    
    # 渲染
    isp = SIDDISP(meta)
    print("渲染中...")
    noisy_srgb = isp.run(noisy_raw)
    clean_srgb = isp.run(clean_raw)
    
    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    axes[0].imshow(noisy_srgb)
    axes[0].set_title("Noisy sRGB (Refined ISP)", fontsize=15)
    axes[0].axis('off')
    
    axes[1].imshow(clean_srgb)
    axes[1].set_title("Ground Truth sRGB (Refined ISP)", fontsize=15)
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    print(f"完成！保存至: {save_path}")

if __name__ == '__main__':
    main()
