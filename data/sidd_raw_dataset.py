"""
SIDD RAW 数据集加载器（用于 .MAT 文件）

支持功能:
    - Bayer 模式统一转换 (异构 → RGGB)
    - 数据增强
    - 训练/验证集划分
"""
import os
import glob
import torch
from torch.utils.data import Dataset
import h5py
import numpy as np

# 尝试导入 BayerConverter
try:
    from utils.bayer_utils import BayerConverter
except ImportError:
    # 如果导入失败，定义一个简单的占位符
    class BayerConverter:
        @staticmethod
        def normalize_to_rggb(raw_4ch, cfa_pattern):
            return raw_4ch

        @staticmethod
        def infer_from_camera_id(camera_id):
            return (0, 1, 1, 2)  # 默认 RGGB


class SIDDRawDataset(Dataset):
    """
    SIDD Small Raw Dataset 加载器

    加载 .MAT 格式的 RAW 图像对（NOISY_RAW 和 GT_RAW）

    Args:
        root_dir: SIDD_Small_Raw_Only/Data 目录路径
        subset: 'train', 'val', 或 'all'
        patch_size: 随机裁剪大小
        augment: 是否使用数据增强
        unify_bayer: 是否将异构 Bayer 模式统一为 RGGB
    """

    def __init__(self, root_dir, subset='train', patch_size=512, augment=True, unify_bayer=True):
        self.root_dir = root_dir
        self.subset = subset
        self.patch_size = patch_size
        self.augment = augment
        self.is_training = augment
        self.unify_bayer = unify_bayer
        
        # 查找所有场景实例目录
        # 查找所有场景实例目录
        self.scene_dirs = sorted([
            d for d in glob.glob(os.path.join(root_dir, '*'))
            if os.path.isdir(d)
        ])
        
        if len(self.scene_dirs) == 0:
            raise RuntimeError(f"未找到场景目录: {root_dir}")
        
        # 划分训练集和验证集 (最后 20 个作为验证集)
        val_size = 20
        if len(self.scene_dirs) > val_size:
            if subset == 'train':
                self.scene_dirs = self.scene_dirs[:-val_size]
                split_name = "Training"
            elif subset == 'val':
                self.scene_dirs = self.scene_dirs[-val_size:]
                split_name = "Validation"
            else:
                split_name = "All"
        else:
            # 数据太少，不划分
            split_name = "All"
            
        print(f"[{split_name}] 找到 {len(self.scene_dirs)} 个场景实例")
    
    def __len__(self):
        return len(self.scene_dirs)
    
    def _load_mat_h5(self, mat_path):
        """加载 MATLAB v7.3 (.MAT) 文件"""
        with h5py.File(mat_path, 'r') as f:
            # SIDD RAW 数据存储在 'x' 键下
            data = np.array(f['x'])
            # h5py 读取的数据是转置的，需要转回来
            data = data.T
        return data.astype(np.float32)
    
    def _raw_to_4channel(self, raw_img):
        """
        将 Bayer RAW 图像转换为 4 通道图像
        
        Bayer 模式 (RGGB):
        R G R G ...
        G B G B ...
        R G R G ...
        ...
        
        转换为 [R, G1, G2, B] 四个通道
        
        Args:
            raw_img: RAW 图像 [H, W]
        
        Returns:
            4 通道图像 [4, H/2, W/2]
        """
        H, W = raw_img.shape
        
        # 确保尺寸是偶数
        H = H // 2 * 2
        W = W // 2 * 2
        raw_img = raw_img[:H, :W]
        
        # 提取 RGGB 四个通道
        r = raw_img[0::2, 0::2]  # R
        g1 = raw_img[0::2, 1::2]  # G (红色行)
        g2 = raw_img[1::2, 0::2]  # G (蓝色行)
        b = raw_img[1::2, 1::2]  # B
        
        # 堆叠为 [4, H/2, W/2]
        img_4ch = np.stack([r, g1, g2, b], axis=0)
        
        return img_4ch
    
    def _load_metadata(self, meta_path):
        """加载元数据并提取关键参数"""
        try:
            import scipy.io
            mat = scipy.io.loadmat(meta_path)
            
            # 获取 metadata 字段
            m = mat['metadata']
            # 自动解包嵌套数组直到获得 structured array
            while isinstance(m, np.ndarray) and m.dtype.names is None and m.size > 0:
                m = m[0, 0] if m.ndim >= 2 else m[0]
            
            if not (isinstance(m, np.ndarray) and m.dtype.names):
                print(f"警告: 无法在 {meta_path} 中找到结构化元数据")
                return None

            names = m.dtype.names
            res = {}

            # 辅助函数：安全提取（处理深度嵌套）
            def get_val(name):
                if name not in names: return None
                v = m[name]
                # 深度解包嵌套数组
                while isinstance(v, np.ndarray) and v.size > 0:
                    first = v.flatten()[0]
                    if isinstance(first, np.ndarray):
                        v = first
                    else:
                        break
                if isinstance(v, np.ndarray):
                    return v.flatten()
                return np.array([v])

            # 1. 基础参数
            white = get_val('WhiteLevel')
            res['white_level'] = float(white[0]) if white is not None and white.size > 0 else 1023.0
            
            black = get_val('BlackLevel')
            res['black_level'] = black.astype(np.float32) if black is not None else np.zeros(4, dtype=np.float32)
            
            cfa = get_val('CFAPattern')
            res['cfa_pattern'] = cfa.tolist() if cfa is not None else None

            # 2. CFAPattern 兜底 (从 UnknownTags/Tag 33422 查找)
            if res['cfa_pattern'] is None and 'UnknownTags' in names:
                tags = m['UnknownTags']
                # UnknownTags 通常是 (N, 1) 的 cell array
                if isinstance(tags, np.ndarray) and tags.size > 0:
                    for i in range(tags.shape[0]):
                        try:
                            tag_data = tags[i, 0].flatten()
                            if tag_data[0] == 33422: # Tag ID
                                # 简化提取：假设模式在偏移 2 之后
                                res['cfa_pattern'] = tag_data[2:6].astype(int).tolist()
                                break
                        except: continue

            # 3. ISP 相关参数
            for field in ['ColorMatrix1', 'ColorMatrix2', 'AsShotNeutral', 'ISOSpeedRatings', 'ExposureTime', 'Model']:
                val = get_val(field)
                if val is not None:
                    if field in ['ISOSpeedRatings', 'ExposureTime']:
                        res[field] = float(val[0]) if val.size > 0 else 0.0
                    elif field == 'Model':
                        res[field] = str(val[0]) if val.size > 0 else 'Unknown'
                    else:
                        res[field] = val.astype(np.float32)

            return res
        except Exception as e:
            print(f"警告: 无法加载元数据 {meta_path}: {e}")
            return None
        except Exception as e:
            print(f"警告: 无法加载元数据 {meta_path}: {e}")
            return None

    def __getitem__(self, idx):
        """
        获取一对 RAW 图像及元数据

        Returns:
            noisy: 噪声图像 [4, H, W]
            clean: 干净图像 [4, H, W]
            meta: 包含 ISP 参数的字典
        """
        scene_dir = self.scene_dirs[idx]

        # 1. 加载元数据
        meta_path = os.path.join(scene_dir, 'METADATA_RAW_010.MAT')
        meta_info = self._load_metadata(meta_path)
        
        # 确定 Bayer 模式
        if meta_info and meta_info.get('cfa_pattern'):
            cfa_pattern = tuple(meta_info['cfa_pattern'])
        else:
            dirname = os.path.basename(scene_dir)
            parts = dirname.split('_')
            camera_id = parts[2] if len(parts) > 2 else 'UNKNOWN'
            cfa_pattern = BayerConverter.infer_from_camera_id(camera_id)

        # 2. 加载图像数据
        noisy_path = os.path.join(scene_dir, 'NOISY_RAW_010.MAT')
        gt_path = os.path.join(scene_dir, 'GT_RAW_010.MAT')

        try:
            noisy_raw = self._load_mat_h5(noisy_path)  # [H, W]
            gt_raw = self._load_mat_h5(gt_path)        # [H, W]
        except Exception as e:
            raise RuntimeError(f"加载图像失败 {scene_dir}: {e}")

        # 准确归一化 (如果元数据中有 WhiteLevel)
        # SIDD 的 float32 通常已经是归一化后的，但这里我们确保一致性
        if meta_info and 'white_level' in meta_info:
            # 如果数据已经是 float [0,1]，则无需再次除以 white
            if noisy_raw.max() > 2.0: 
                black = meta_info['black_level'][0] # 简化处理，取第一个
                white = meta_info['white_level']
                noisy_raw = (noisy_raw - black) / (white - black)
                gt_raw = (gt_raw - black) / (white - black)
                noisy_raw = np.clip(noisy_raw, 0, 1)
                gt_raw = np.clip(gt_raw, 0, 1)

        # 3. 转换为 4 通道
        noisy_4ch = self._raw_to_4channel(noisy_raw)  # [4, H/2, W/2]
        gt_4ch = self._raw_to_4channel(gt_raw)

        # 4. Bayer 统一转换 (通过通道重排)
        if self.unify_bayer:
            noisy_4ch = BayerConverter.normalize_to_rggb(noisy_4ch, cfa_pattern)
            gt_4ch = BayerConverter.normalize_to_rggb(gt_4ch, cfa_pattern)

        # 5. 转换为 Tensor
        noisy = torch.from_numpy(noisy_4ch.copy())
        clean = torch.from_numpy(gt_4ch.copy())
        
        # 6. 数据增强
        if self.is_training:
            _, h, w = noisy.shape
            if h >= self.patch_size and w >= self.patch_size:
                i = torch.randint(0, h - self.patch_size + 1, (1,)).item()
                j = torch.randint(0, w - self.patch_size + 1, (1,)).item()
                noisy = noisy[:, i:i+self.patch_size, j:j+self.patch_size]
                clean = clean[:, i:i+self.patch_size, j:j+self.patch_size]
            
            if torch.rand(1) < 0.5:
                noisy = torch.flip(noisy, [2]); clean = torch.flip(clean, [2])
            if torch.rand(1) < 0.5:
                noisy = torch.flip(noisy, [1]); clean = torch.flip(clean, [1])
        
        elif not self.is_training:
            # 验证模式中心裁剪
            _, h, w = noisy.shape
            crop_h, crop_w = 1024, 1024
            if h > crop_h and w > crop_w:
                start_h = (h - crop_h) // 2
                start_w = (w - crop_w) // 2
                noisy = noisy[:, start_h:start_h+crop_h, start_w:start_w+crop_w]
                clean = clean[:, start_h:start_h+crop_h, start_w:start_w+crop_w]
        
        return noisy, clean, meta_info


if __name__ == '__main__':
    # 修复测试时的路径导入
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # 测试数据集
    print("测试 SIDD RAW 数据集...")
    
    # 获取绝对路径
    import config
    root_dir = config.TRAIN_DATA_DIR

    dataset = SIDDRawDataset(
        root_dir=root_dir,
        patch_size=512,
        augment=True,
        unify_bayer=True  # 启用 Bayer 统一转换
    )

    print(f"数据集大小: {len(dataset)}")

    # 测试加载一个样本
    noisy, clean, meta = dataset[0]
    print(f"Noisy shape: {noisy.shape}")
    print(f"Clean shape: {clean.shape}")
    print(f"Noisy range: [{noisy.min():.4f}, {noisy.max():.4f}]")
    print(f"Clean range: [{clean.min():.4f}, {clean.max():.4f}]")
    if meta:
        print(f"相机模型: {meta.get('Model')}")
        print(f"ISO: {meta.get('ISOSpeedRatings')}")

    # 测试多个样本
    print("\n测试不同样本...")
    for i in range(min(3, len(dataset))):
        noisy, clean, meta = dataset[i]
        scene_dir = os.path.basename(dataset.scene_dirs[i])
        print(f"  场景 {i}: {scene_dir[:30]:<30} shape={noisy.shape}")

    print("\n✓ 数据集测试完成!")
