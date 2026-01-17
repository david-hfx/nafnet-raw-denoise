# NAFNet RAW 图像降噪

基于 [NAFNet](https://github.com/megvii-research/NAFNet) 架构的 RAW Bayer 图像降噪系统，使用 SIDD 数据集进行训练。

## ✨ 特性

- **4通道 RAW 处理**：直接在 Bayer 域降噪，保留最大信息量
- **Bayer 模式统一**：自动将 RGGB/BGGR/GRBG/GBRG 转换为 RGGB
- **残差学习**：模型预测噪声残差，提升训练稳定性
- **高质量 ISP**：内置白平衡、CCM、Gamma 校正的可视化流程

## 📁 项目结构

```
denoise/
├── config.py              # 统一配置文件
├── train.py               # 训练脚本
├── validate.py            # 验证脚本（训练集对比图）
├── validate_mat.py        # MAT 文件推理脚本
├── visualize_sample.py    # 单样本可视化
├── models/
│   ├── nafnet.py          # NAFNet 网络
│   └── nafblock.py        # NAFBlock 模块
├── data/
│   └── sidd_raw_dataset.py # SIDD RAW 数据加载器
└── utils/
    ├── bayer_utils.py     # Bayer 模式转换
    ├── losses.py          # 损失函数
    ├── noise_model.py     # 噪声模型
    └── visualization.py   # 可视化工具
```

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 准备数据

1. 下载 [SIDD Small Raw Only](https://www.eecs.yorku.ca/~kamel/sidd/) 数据集
2. 解压至 `data/train/SIDD_Small_Raw_Only/`

### 训练模型

```bash
# 完整训练（100 epochs）
python train.py --epochs 100

# 快速测试（5 epochs）
python train.py --epochs 5 --batch_size 8
```

### 验证与推理

```bash
# 训练集验证（生成对比图）
python validate.py

# MAT 文件推理
python validate_mat.py
```

结果保存在 `outputs/` 目录。

## ⚙️ 配置说明

所有配置集中在 `config.py`：

| 配置类 | 说明 |
|--------|------|
| `ModelConfig` | 网络架构（宽度、层数） |
| `TrainConfig` | 训练超参数（学习率、批次大小） |
| `DataConfig` | 数据处理（裁剪大小、增强） |
| `LossConfig` | 损失函数类型和权重 |

## 🏗️ 模型架构

| 组件 | 描述 |
|------|------|
| **SimpleGate** | 无参数激活函数（通道相乘） |
| **SCA** | 简化通道注意力 |
| **NAFBlock** | 核心模块（卷积 + SimpleGate + SCA + 残差） |
| **NAFNet** | Encoder-Decoder + 中间层 |

## 📊 训练结果

使用标准配置训练 100 epochs：

- **验证 PSNR**: ~44.8 dB
- **最佳 PSNR**: 62.5 dB
- **参数量**: ~307M

## 📂 检查点

训练过程中自动保存：

- `checkpoints/best.pth` - 最佳模型
- `checkpoints/latest.pth` - 最新模型
- `checkpoints/final.pth` - 最终模型

## 📜 许可证

MIT License
