# NAFNet RAW 图像降噪

基于 NAFNet (Simple Baselines for Image Restoration) 的 RAW Bayer 图像降噪系统。

## 项目结构

```
denoise/
├── config.py              # 统一配置文件
├── train.py               # 训练脚本
├── validate.py            # 验证脚本 (生成对比图)
├── models/
│   ├── nafnet.py          # NAFNet 主网络
│   └── nafblock.py        # NAFBlock 基础模块
├── data/
│   └── sidd_raw_dataset.py # SIDD RAW 数据集加载器
└── utils/
    ├── bayer_utils.py     # Bayer 模式统一转换
    ├── losses.py          # 损失函数
    ├── noise_model.py     # Poisson-Gaussian 噪声模型
    └── visualization.py   # 可视化工具
```

## 快速开始

### 安装依赖

```bash
pip install torch torchvision numpy matplotlib h5py tqdm scipy
```

### 准备数据

下载 SIDD Small Raw Only 数据集并放置在项目根目录：
```
SIDD_Small_Raw_Only/Data/
```

### 训练模型

```bash
# 完整训练 (100 epochs)
python train.py --epochs 100

# 快速测试 (5 epochs)
python train.py --epochs 5 --batch_size 8
```

### 验证模型

```bash
# 生成验证对比图像
python validate.py
```

结果保存在 `outputs/val_results/`

## 配置说明

所有配置集中在 `config.py`：

| 配置类 | 说明 |
|--------|------|
| `ModelConfig` | 网络架构 (宽度、层数等) |
| `TrainConfig` | 训练超参数 (学习率、批次大小等) |
| `DataConfig` | 数据处理 (裁剪大小、增强等) |
| `LossConfig` | 损失函数类型和权重 |
| `NoiseConfig` | 噪声模型参数 |
| `ValConfig` | 验证配置 |

## 模型架构

- **SimpleGate**: 无参数激活函数，通过通道相乘实现
- **SCA**: 简化通道注意力
- **NAFBlock**: 核心模块，结合卷积、SimpleGate、SCA 和残差连接
- **NAFNet**: Encoder-Decoder 架构，带中间层

## 训练结果

使用标准配置训练 100 epochs 后：

- **验证 PSNR**: ~44.8 dB (平均)
- **最佳 PSNR**: 62.5 dB
- **参数量**: ~307M

## 技术特点

1. **Bayer 统一**: 将异构 Bayer 模式 (RGGB/BGGR/GRBG/GBRG) 统一为 RGGB
2. **4通道处理**: 保持 RAW 数据的原始结构
3. **残差学习**: 模型预测噪声而非干净图像
4. **Poisson-Gaussian 噪声**: 信号相关 + 信号无关混合噪声模型

## 文件说明

### 核心脚本

- **train.py**: 主训练脚本，支持恢复训练和日志记录
- **validate.py**: 验证脚本，生成可视化对比图

### 模型文件

- **nafnet.py**: NAFNet 完整网络定义
- **nafblock.py**: SimpleGate、SCA、NAFBlock 等基础组件

### 工具模块

- **bayer_utils.py**: Bayer 模式转换工具
- **losses.py**: L1、FFT、组合损失函数
- **noise_model.py**: Poisson-Gaussian 噪声合成
- **visualization.py**: PSNR 计算、图像显示

## 检查点

训练过程中保存的检查点：

- `checkpoints/best.pth` - 最佳模型
- `checkpoints/latest.pth` - 最新模型
- `checkpoints/final.pth` - 最终模型
