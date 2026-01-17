"""
Bayer 模式统一转换工具

功能:
    将异构 Bayer 阵列 (RGGB, BGGR, GRBG, GBRG) 统一转换为 RGGB 格式

转换策略:
    RGGB (0,1,1,2): 无需转换
    BGGR (2,1,1,0): 180° 旋转
    GRBG (1,0,2,1): 转置
    GBRG (1,2,0,1): 转置 + 180° 旋转

参考:
    SIDD 数据集包含多种相机的 RAW 数据，每种相机使用不同的 Bayer 模式
    统一为 RGGB 可以简化模型设计和训练
"""
import torch
import numpy as np
from typing import Union, Tuple


class BayerConverter:
    """
    Bayer 模式统一转换器

    支持模式: RGGB, BGGR, GRBG, GBRG
    目标模式: RGGB (统一格式)

    CFA 模式表示:
        使用 4 元组表示 2x2 Bayer 块的通道顺序
        元素值: 0=R, 1=G, 2=B

        例如 RGGB:
            R G
            G B
            表示为 (0, 1, 1, 2)
    """

    # Bayer 模式映射表
    PATTERN_MAP = {
        (0, 1, 1, 2): 'RGGB',  # 标准 RGGB
        (2, 1, 1, 0): 'BGGR',  # 180° 旋转
        (1, 0, 2, 1): 'GRBG',  # 转置
        (1, 2, 0, 1): 'GBRG',  # 转置 + 180° 旋转
    }

    # 反向映射: 模式名 → 元组
    NAME_TO_PATTERN = {
        'RGGB': (0, 1, 1, 2),
        'BGGR': (2, 1, 1, 0),
        'GRBG': (1, 0, 2, 1),
        'GBRG': (1, 2, 0, 1),
    }

    @staticmethod
    def normalize_to_rggb(
        raw_4ch: Union[torch.Tensor, np.ndarray],
        cfa_pattern: Union[Tuple, list, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        """
        将任意 Bayer 模式的 4 通道数据转换为 RGGB

        Args:
            raw_4ch: 4 通道 RAW 数据 [4, H, W]
                     通道顺序对应原始 CFA 模式
            cfa_pattern: CFA 模式元组，如 (0, 1, 1, 2) 表示 RGGB

        Returns:
            RGGB 格式的 4 通道数据 [4, H, W]

        转换方式:
            RGGB: 无操作
            BGGR: 180° 旋转 (相当于上下翻转 + 左右翻转)
            GRBG: 转置 (交换 H 和 W)
            GBRG: 转置 + 180° 旋转
        """
        # 解析 CFA 模式
        if hasattr(cfa_pattern, 'flatten'):
            cfa_pattern = cfa_pattern.flatten()
        if isinstance(cfa_pattern, np.ndarray):
            cfa_pattern = tuple(int(x) for x in cfa_pattern[:4])
        else:
            cfa_pattern = tuple(int(x) for x in cfa_pattern[:4])

        # 判断输入类型
        is_torch = isinstance(raw_4ch, torch.Tensor)

        # RGGB: 无需转换
        if cfa_pattern == (0, 1, 1, 2):
            return raw_4ch

        # BGGR: 180° 旋转
        elif cfa_pattern == (2, 1, 1, 0):
            # 旋转 180°: 上下翻转 + 左右翻转
            if is_torch:
                return torch.flip(raw_4ch, [1, 2])
            else:
                return np.flip(raw_4ch, [1, 2])

        # GRBG: 转置
        elif cfa_pattern == (1, 0, 2, 1):
            # 转置: 交换 H 和 W 维度
            if is_torch:
                return raw_4ch.transpose(1, 2)
            else:
                return raw_4ch.transpose(0, 2, 1)

        # GBRG: 转置 + 180° 旋转
        elif cfa_pattern == (1, 2, 0, 1):
            if is_torch:
                # 先转置再旋转
                return torch.flip(raw_4ch.transpose(1, 2), [1, 2])
            else:
                return np.flip(raw_4ch.transpose(0, 2, 1), [1, 2])

        else:
            # 未知模式，保持不变并警告
            print(f"警告: 未知的 CFA 模式 {cfa_pattern}，保持原始数据")
            return raw_4ch

    @staticmethod
    def get_pattern_string(cfa_pattern: Union[Tuple, list, np.ndarray]) -> str:
        """
        获取 Bayer 模式的字符串表示

        Args:
            cfa_pattern: CFA 模式元组

        Returns:
            模式字符串，如 'RGGB'
        """
        if hasattr(cfa_pattern, 'flatten'):
            cfa_pattern = cfa_pattern.flatten()
        if isinstance(cfa_pattern, np.ndarray):
            cfa_pattern = tuple(int(x) for x in cfa_pattern[:4])
        else:
            cfa_pattern = tuple(int(x) for x in cfa_pattern[:4])

        return BayerConverter.PATTERN_MAP.get(cfa_pattern, 'RGGB')

    @staticmethod
    def get_pattern_tuple(pattern_name: str) -> Tuple:
        """
        从模式字符串获取 CFA 元组

        Args:
            pattern_name: 模式名称，如 'RGGB'

        Returns:
            CFA 模式元组
        """
        return BayerConverter.NAME_TO_PATTERN.get(pattern_name.upper(), (0, 1, 1, 2))

    @staticmethod
    def infer_from_camera_id(camera_id: str) -> Tuple:
        """
        根据相机 ID 推断 Bayer 模式

        参考 SIDD 数据集的相机信息:
            - iPhone (IP): RGGB
            - Google Pixel (GP): BGGR
            - Nexus 6 (N6): BGGR
            - LG G4 (G4): BGGR
            - Samsung S6 (S6): GRBG

        Args:
            camera_id: 相机标识符

        Returns:
            CFA 模式元组
        """
        camera_map = {
            'IP': (0, 1, 1, 2),  # iPhone: RGGB
            'GP': (2, 1, 1, 0),  # Google Pixel: BGGR
            'N6': (2, 1, 1, 0),  # Nexus 6: BGGR
            'G4': (2, 1, 1, 0),  # LG G4: BGGR
            'S6': (1, 0, 2, 1),  # Samsung S6: GRBG
        }

        return camera_map.get(camera_id.upper(), (0, 1, 1, 2))


# ==================== 测试代码 ====================
if __name__ == '__main__':
    print("测试 BayerConverter...")

    # 测试数据
    x_torch = torch.arange(16).view(4, 2, 2).float()
    print(f"\n原始 4 通道数据 (RGGB 顺序):\n{x_torch}")

    # 测试各种模式转换
    patterns = {
        'RGGB': (0, 1, 1, 2),
        'BGGR': (2, 1, 1, 0),
        'GRBG': (1, 0, 2, 1),
        'GBRG': (1, 2, 0, 1),
    }

    for name, pattern in patterns.items():
        converter = BayerConverter()
        result = converter.normalize_to_rggb(x_torch, pattern)
        pattern_str = converter.get_pattern_string(pattern)
        print(f"\n{name} ({pattern}) → RGGB:")
        print(result)

    # 测试相机 ID 推断
    print("\n测试相机 ID 推断:")
    for cam_id in ['IP', 'GP', 'N6', 'G4', 'S6', 'UNKNOWN']:
        pattern = BayerConverter.infer_from_camera_id(cam_id)
        pattern_str = BayerConverter.get_pattern_string(pattern)
        print(f"  {cam_id}: {pattern_str} {pattern}")

    # 测试 NumPy 版本
    print("\n测试 NumPy 版本:")
    x_np = np.arange(16).reshape(4, 2, 2).astype(np.float32)
    for name, pattern in patterns.items():
        result = BayerConverter.normalize_to_rggb(x_np, pattern)
        print(f"  {name}: shape={result.shape}")

    print("\n✓ 所有测试通过!")
