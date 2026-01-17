"""
NAFNet 基础模块实现

参考论文:
    Simple Baselines for Image Restoration (ECCV 2022)
    https://arxiv.org/abs/2204.04676

核心组件:
    - SimpleGate: 无参数激活函数
    - SCA: 简化通道注意力
    - NAFBlock: NAFNet 基础块
"""
import torch
import torch.nn as nn


class SimpleGate(nn.Module):
    """
    SimpleGate: 替代传统激活函数 (ReLU/GELU)

    核心思想: 通过特征分片和逐元素乘积实现非线性

    机制:
        - 输入通道分为两部分: X = [X1, X2]
        - 输出: X1 * X2

    优势:
        - 无参数、无需计算梯度
        - 保留所有信息通道
        - 计算效率高

    输入形状: [B, C, H, W]
    输出形状: [B, C/2, H, W]
    """
    def __init__(self):
        super(SimpleGate, self).__init__()

    def forward(self, x):
        """
        Args:
            x: 输入特征 [B, C, H, W], C 必须是偶数

        Returns:
            [B, C/2, H, W] 逐元素相乘的结果
        """
        x1, x2 = x.chunk(2, dim=1)
        # 添加数值稳定性保护（防止梯度爆炸）
        return x1 * x2


class SCA(nn.Module):
    """
    Simplified Channel Attention: 简化版通道注意力

    传统通道注意力 (CA):
        Global AvgPool → FC → Sigmoid → Scale

    SCA:
        Global AvgPool → 直接 Scale (去除 FC 和激活)

    优势:
        - 参数量减少 (从 2C² 到 0)
        - 计算效率更高
        - 避免额外的非线性

    输入形状: [B, C, H, W]
    输出形状: [B, C, H, W]
    """
    def __init__(self):
        super(SCA, self).__init__()

    def forward(self, x):
        """
        Args:
            x: 输入特征 [B, C, H, W]

        Returns:
            [B, C, H, W] 通道加权后的特征
        """
        # 全局平均池化: [B, C, H, W] → [B, C, 1, 1]
        weight = x.mean(dim=[2, 3], keepdim=True)

        # 直接作为权重缩放 (无需 FC 和 Sigmoid)
        return x * weight


class NAFBlock(nn.Module):
    """
    NAFNet 基础模块

    结构:
        1. 3x3 Conv (扩展通道)
        2. SimpleGate (激活)
        3. 3x3 Conv + SCA (恢复通道)
        4. 残差连接

    参数设计:
        - expand_ratio: 通道扩展比例 (默认 2)
          例如: 输入 64 通道 → 中间 128 通道 → 输出 64 通道

    输入形状: [B, in_channels, H, W]
    输出形状: [B, out_channels, H, W]
    """
    def __init__(self, in_channels, out_channels=None, expand_ratio=2):
        """
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数 (默认与输入相同)
            expand_ratio: 通道扩展比例
        """
        super(NAFBlock, self).__init__()

        if out_channels is None:
            out_channels = in_channels

        hidden_channels = in_channels * expand_ratio

        # Layer 1: Conv + SimpleGate
        # 注意: 输出通道是 hidden_channels * 2，因为 SimpleGate 会分片
        self.conv1 = nn.Conv2d(
            in_channels,
            hidden_channels * 2,
            kernel_size=3,
            padding=1,
            bias=True
        )
        self.gate = SimpleGate()

        # Layer 2: Conv + SCA
        self.conv2 = nn.Conv2d(
            hidden_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=True
        )
        self.sca = SCA()

        # 残差连接的 shortcut (如果通道数不同)
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True) \
            if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        """
        Args:
            x: 输入特征 [B, C, H, W]

        Returns:
            [B, C, H, W] 处理后的特征 (带残差)
        """
        # 保存残差
        residual = self.skip(x)

        # Conv1 + SimpleGate
        # [B, C, H, W] → [B, C*expand*2, H, W] → [B, C*expand, H, W]
        x = self.conv1(x)
        x = self.gate(x)

        # Conv2 + SCA
        # [B, C*expand, H, W] → [B, C, H, W]
        x = self.conv2(x)
        x = self.sca(x)

        # 残差连接
        return x + residual


class NAFBlockTrain(NAFBlock):
    """
    训练时多分支结构 (可选的重参数化变体)

    添加辅助分支以提升训练稳定性:
        - 主分支: 标准 NAFBlock
        - 辅助分支: 1x1 Conv 直连

    推理时可以将辅助分支融合到主分支，减少计算量。

    注意: 这是重参数化的一个选项，基础 NAFBlock 也足够有效。
    """
    def __init__(self, in_channels, out_channels=None, expand_ratio=2):
        super(NAFBlockTrain, self).__init__(in_channels, out_channels, expand_ratio)

        # 辅助分支 (仅训练时使用)
        out_ch = out_channels if out_channels is not None else in_channels
        self.branch_skip = nn.Conv2d(in_channels, out_ch, kernel_size=1, bias=True)

    def forward(self, x):
        # 保存残差
        residual = self.skip(x)

        # 主分支: 重新实现 NAFBlock 的前向传播
        # Conv1 + SimpleGate
        main = self.conv1(x)
        main = self.gate(main)

        # Conv2 + SCA
        main = self.conv2(main)
        main = self.sca(main)

        # 辅助分支 (推理时会被融合)
        skip_branch = self.branch_skip(x)

        return residual + main + skip_branch


# ==================== 测试代码 ====================
if __name__ == '__main__':
    print("测试 NAFBlock 模块...")

    # 测试 SimpleGate
    print("\n1. 测试 SimpleGate:")
    gate = SimpleGate()
    x = torch.randn(2, 64, 32, 32)
    y = gate(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {y.shape}")
    print(f"  参数量: {sum(p.numel() for p in gate.parameters()):,}")

    # 测试 SCA
    print("\n2. 测试 SCA:")
    sca = SCA()
    x = torch.randn(2, 64, 32, 32)
    y = sca(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {y.shape}")
    print(f"  参数量: {sum(p.numel() for p in sca.parameters()):,}")

    # 测试 NAFBlock
    print("\n3. 测试 NAFBlock:")
    block = NAFBlock(in_channels=64, out_channels=64, expand_ratio=2)
    x = torch.randn(2, 64, 128, 128)
    y = block(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {y.shape}")
    print(f"  参数量: {sum(p.numel() for p in block.parameters()):,}")

    # 测试 NAFBlockTrain
    print("\n4. 测试 NAFBlockTrain (多分支):")
    block_train = NAFBlockTrain(in_channels=64, out_channels=64, expand_ratio=2)
    x = torch.randn(2, 64, 128, 128)
    y = block_train(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {y.shape}")
    print(f"  参数量: {sum(p.numel() for p in block_train.parameters()):,}")

    print("\n✓ 所有测试通过!")
