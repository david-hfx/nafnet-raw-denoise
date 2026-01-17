"""
NAFNet 主网络架构实现

参考论文:
    Simple Baselines for Image Restoration (ECCV 2022)
    https://arxiv.org/abs/2204.04676

网络结构:
    Intro Conv → Encoder → Middle → Decoder → Ending Conv

    - Intro Conv: 特征提取 (4 → 64)
    - Encoder: 下采样路径 (多级 NAFBlock + 下采样)
    - Middle: 最底层处理 (多级 NAFBlock)
    - Decoder: 上采样路径 (多级 NAFBlock + 上采样 + 跳跃连接)
    - Ending Conv: 输出噪声残差 (64 → 4)
"""
import torch
import torch.nn as nn

try:
    from .nafblock import NAFBlock
except ImportError:
    from nafblock import NAFBlock


class NAFNet(nn.Module):
    """
    NAFNet RAW 降噪网络

    架构设计:
        1. 特征提取: 3x3 Conv
        2. 编码器: N 个 NAFBlock (下采样)
        3. 中间层: M 个 NAFBlock
        4. 解码器: N 个 NAFBlock (上采样 + 跳跃连接)
        5. 重建: 3x3 Conv (输出噪声残差)

    推荐配置 (与原论文类似):
        - width = 64 (特征通道数)
        - num_enc_blocks = [2, 2, 2, 2] (每级编码器块数)
        - num_mid_blocks = 4 (中间层块数)
        - num_dec_blocks = [2, 2, 2, 2] (每级解码器块数)

    对于更轻量的模型:
        - width = 32 或 48
        - 减少块数: [1, 1, 1] 或 [2, 2, 2]
    """
    def __init__(
        self,
        in_channels=4,
        out_channels=4,
        width=64,
        num_enc_blocks=None,
        num_mid_blocks=4,
        num_dec_blocks=None,
        expand_ratio=2
    ):
        """
        Args:
            in_channels: 输入通道数 (RAW Bayer = 4)
            out_channels: 输出通道数 (噪声残差 = 4)
            width: 基础特征通道数
            num_enc_blocks: 编码器每级块数列表，如 [2, 2, 2, 2]
            num_mid_blocks: 中间层块数
            num_dec_blocks: 解码器每级块数列表，如 [2, 2, 2, 2]
            expand_ratio: NAFBlock 通道扩展比例
        """
        super(NAFNet, self).__init__()

        # 默认配置: 4 级下采样/上采样
        if num_enc_blocks is None:
            num_enc_blocks = [2, 2, 2, 2]
        if num_dec_blocks is None:
            num_dec_blocks = [2, 2, 2, 2]

        # 确保编码器和解码器级数匹配
        assert len(num_enc_blocks) == len(num_dec_blocks), \
            f"编码器和解码器级数必须相同: {len(num_enc_blocks)} != {len(num_dec_blocks)}"

        self.num_levels = len(num_enc_blocks)
        self.width = width

        # ==================== 特征提取 ====================
        self.intro = nn.Conv2d(
            in_channels,
            width,
            kernel_size=3,
            padding=1,
            bias=True
        )

        # ==================== 编码器 ====================
        self.encoders = nn.ModuleList()
        self.downsample_convs = nn.ModuleList()
        channels = width

        for num_block in num_enc_blocks:
            # 编码器块
            encoder_blocks = nn.ModuleList([
                NAFBlock(channels, channels, expand_ratio)
                for _ in range(num_block)
            ])
            self.encoders.append(encoder_blocks)

            # 下采样 (stride=2 的 2x2 卷积)
            downsample = nn.Conv2d(
                channels,
                channels * 2,
                kernel_size=2,
                stride=2,
                bias=True
            )
            self.downsample_convs.append(downsample)
            channels *= 2

        # ==================== 中间层 ====================
        self.middle_blocks = nn.ModuleList([
            NAFBlock(channels, channels, expand_ratio)
            for _ in range(num_mid_blocks)
        ])

        # ==================== 解码器 ====================
        self.decoders = nn.ModuleList()
        self.upsample_convs = nn.ModuleList()

        for i, num_block in enumerate(num_dec_blocks):
            # 上采样 (kernel=2, stride=2 的转置卷积)
            upsample = nn.ConvTranspose2d(
                channels,
                channels // 2,
                kernel_size=2,
                stride=2,
                bias=True
            )
            self.upsample_convs.append(upsample)
            channels //= 2

            # 解码器块
            decoder_blocks = nn.ModuleList([
                NAFBlock(channels, channels, expand_ratio)
                for _ in range(num_block)
            ])
            self.decoders.append(decoder_blocks)

        # ==================== 重建层 ====================
        self.ending = nn.Conv2d(
            width,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=True
        )

    def forward(self, x):
        """
        前向传播

        Args:
            x: 噪声图像 [B, 4, H, W]

        Returns:
            噪声残差 [B, 4, H, W]
            最终降噪结果 = x - output
        """
        # 特征提取
        x = self.intro(x)

        # ==================== 编码器路径 ====================
        encoder_features = []
        for encoder, downsample in zip(self.encoders, self.downsample_convs):
            # 通过所有编码器块
            for block in encoder:
                x = block(x)

            # 保存跳跃连接特征
            encoder_features.append(x)

            # 下采样
            x = downsample(x)

        # ==================== 中间层 ====================
        for block in self.middle_blocks:
            x = block(x)

        # ==================== 解码器路径 ====================
        for decoder, upsample, skip in zip(
            self.decoders,
            self.upsample_convs,
            reversed(encoder_features)
        ):
            # 上采样
            x = upsample(x)

            # 跳跃连接 (相加)
            x = x + skip

            # 通过所有解码器块
            for block in decoder:
                x = block(x)

        # 输出噪声残差
        noise = self.ending(x)

        return noise


class NAFNetLite(NAFNet):
    """
    轻量级 NAFNet (用于快速实验或资源受限场景)

    配置:
        - width = 32
        - 编码器/解码器 = 3 级
        - 每级块数 = [1, 1, 1]
    """
    def __init__(self, in_channels=4, out_channels=4, expand_ratio=2):
        super(NAFNetLite, self).__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            width=32,
            num_enc_blocks=[1, 1, 1],
            num_mid_blocks=2,
            num_dec_blocks=[1, 1, 1],
            expand_ratio=expand_ratio
        )


# ==================== 工厂函数 ====================
def build_nafnet(config):
    """
    根据配置构建 NAFNet

    Args:
        config: 配置字典或对象，包含以下字段:
            - in_channels: 输入通道数
            - out_channels: 输出通道数
            - width: 特征通道数
            - num_enc_blocks: 编码器块数列表
            - num_mid_blocks: 中间层块数
            - num_dec_blocks: 解码器块数列表
            - expand_ratio: 扩展比例

    Returns:
        NAFNet 模型
    """
    return NAFNet(
        in_channels=config.get('in_channels', 4),
        out_channels=config.get('out_channels', 4),
        width=config.get('width', 64),
        num_enc_blocks=config.get('num_enc_blocks', [2, 2, 2, 2]),
        num_mid_blocks=config.get('num_mid_blocks', 4),
        num_dec_blocks=config.get('num_dec_blocks', [2, 2, 2, 2]),
        expand_ratio=config.get('expand_ratio', 2)
    )


# ==================== 测试代码 ====================
if __name__ == '__main__':
    print("测试 NAFNet 架构...")

    # 测试标准 NAFNet
    print("\n1. 测试标准 NAFNet (width=64, 4级):")
    model = NAFNet(
        in_channels=4,
        out_channels=4,
        width=64,
        num_enc_blocks=[2, 2, 2, 2],
        num_mid_blocks=4,
        num_dec_blocks=[2, 2, 2, 2]
    )
    x = torch.randn(2, 4, 256, 256)
    y = model(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {y.shape}")
    print(f"  参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 测试轻量级 NAFNet
    print("\n2. 测试轻量级 NAFNet (width=32, 3级):")
    model_lite = NAFNetLite(in_channels=4, out_channels=4)
    x = torch.randn(2, 4, 256, 256)
    y = model_lite(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {y.shape}")
    print(f"  参数量: {sum(p.numel() for p in model_lite.parameters()) / 1e6:.2f}M")

    # 测试不同分辨率
    print("\n3. 测试不同分辨率:")
    for h, w in [(128, 128), (256, 256), (512, 512)]:
        x = torch.randn(1, 4, h, w)
        y = model(x)
        print(f"  [{h}x{w}] → {y.shape}")

    # 测试残差降噪
    print("\n4. 测试降噪流程:")
    noisy = torch.randn(1, 4, 256, 256)
    pred_noise = model(noisy)
    denoised = noisy - pred_noise
    print(f"  噪声输入范围: [{noisy.min():.3f}, {noisy.max():.3f}]")
    print(f"  预测噪声范围: [{pred_noise.min():.3f}, {pred_noise.max():.3f}]")
    print(f"  降噪结果范围: [{denoised.min():.3f}, {denoised.max():.3f}]")

    print("\n✓ 所有测试通过!")
