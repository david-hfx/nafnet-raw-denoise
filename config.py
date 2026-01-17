"""
统一配置文件 - NAFNet RAW 图像降噪

包含所有训练、验证、推理的配置参数
"""
import os


# ============ 路径配置 ============
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')

# 数据路径
TRAIN_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'train', 'SIDD_Small_Raw_Only', 'Data')
TEST_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'test')
BENCHMARK_MAT = os.path.join(TEST_DATA_DIR, 'BenchmarkNoisyBlocksRaw.mat')


# ============ 模型配置 ============
class ModelConfig:
    """NAFNet 网络架构配置"""

    WIDTH = 64                # 特征通道数
    NUM_ENC_BLOCKS = [2, 2, 2, 2]  # 编码器每层块数
    NUM_MID_BLOCKS = 4        # 中间层块数
    NUM_DEC_BLOCKS = [2, 2, 2, 2]  # 解码器每层块数
    EXPAND_RATIO = 2          # 通道扩展比例
    IN_CHANNELS = 4           # 输入通道 (R, G1, G2, B)
    OUT_CHANNELS = 4          # 输出通道


# ============ 训练配置 ============
class TrainConfig:
    """训练超参数"""

    # 优化器
    LEARNING_RATE = 5e-4
    WEIGHT_DECAY = 1e-4
    BETAS = (0.9, 0.999)

    # 学习率调度
    SCHEDULER = 'CosineAnnealingLR'
    T_MAX = 100
    ETA_MIN = 1e-7

    # 训练设置
    NUM_EPOCHS = 100
    BATCH_SIZE = 8
    NUM_WORKERS = 4
    GRADIENT_CLIP = 0.5
    USE_AMP = False  # MPS 上禁用以避免 NaN

    # 保存和日志
    SAVE_FREQ = 10
    LOG_INTERVAL = 50
    VAL_FREQ = 1


# ============ 数据配置 ============
class DataConfig:
    """数据处理配置"""

    PATCH_SIZE = 128
    AUGMENTATION = True
    UNIFY_BAYER = True  # 统一 Bayer 模式为 RGGB


# ============ 损失配置 ============
class LossConfig:
    """损失函数配置"""

    LOSS_TYPE = 'L1'  # 'L1', 'Combined', 'FFT'
    L1_ALPHA = 1.0
    FFT_BETA = 0.0  # 禁用 FFT 损失以提升稳定性


# ============ 噪声配置 ============
class NoiseConfig:
    """Poisson-Gaussian 噪声模型"""

    POISSON_ALPHA = 0.1
    GAUSSIAN_SIGMA = 0.01


# ============ 验证配置 ============
class ValConfig:
    """验证配置"""

    CENTER_CROP = True
    VAL_CROP_SIZE = 1024


# ============ 预定义配置 ============
def get_config(mode='standard'):
    """获取预设配置"""
    configs = {
        'lite': {'width': 32, 'batch_size': 32, 'patch_size': 64},
        'standard': {'width': 64, 'batch_size': 8, 'patch_size': 128},
        'large': {'width': 80, 'batch_size': 4, 'patch_size': 256},
    }
    return configs.get(mode, configs['standard'])


# 创建目录
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


if __name__ == '__main__':
    print("NAFNet 配置")
    print(f"  特征宽度: {ModelConfig.WIDTH}")
    print(f"  学习率: {TrainConfig.LEARNING_RATE}")
    print(f"  批次大小: {TrainConfig.BATCH_SIZE}")
    print(f"  训练轮数: {TrainConfig.NUM_EPOCHS}")
