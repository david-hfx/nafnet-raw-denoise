"""
NAFNet 训练脚本

功能:
    训练 NAFNet RAW 图像降噪模型

使用方法:
    # 标准训练
    python train.py --epochs 100

    # 快速验证 (5 epochs)
    python train.py --epochs 5 --batch_size 8
"""
import os
import sys
import argparse
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from models.nafnet import NAFNet
from data.sidd_raw_dataset import SIDDRawDataset
from utils.losses import CombinedLoss
import config


# ============ 设备设置 ============
def get_device():
    """自动选择设备"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用 CUDA: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("使用 MPS (Apple Silicon)")
    else:
        device = torch.device('cpu')
        print("使用 CPU")
    return device


# ============ 模型创建 ============
def build_model(device):
    """创建 NAFNet 模型"""
    model = NAFNet(
        in_channels=config.ModelConfig.IN_CHANNELS,
        out_channels=config.ModelConfig.OUT_CHANNELS,
        width=config.ModelConfig.WIDTH,
        num_enc_blocks=config.ModelConfig.NUM_ENC_BLOCKS,
        num_mid_blocks=config.ModelConfig.NUM_MID_BLOCKS,
        num_dec_blocks=config.ModelConfig.NUM_DEC_BLOCKS,
        expand_ratio=config.ModelConfig.EXPAND_RATIO
    ).to(device)

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数量: {total_params / 1e6:.2f}M (可训练: {trainable_params / 1e6:.2f}M)")

    return model


# ============ 损失函数创建 ============
def build_loss_fn():
    """创建损失函数"""
    if config.LossConfig.LOSS_TYPE == 'Combined':
        loss_fn = CombinedLoss(
            alpha=config.LossConfig.L1_ALPHA,
            beta=config.LossConfig.FFT_BETA
        )
    elif config.LossConfig.LOSS_TYPE == 'L1':
        loss_fn = CombinedLoss(
            alpha=config.LossConfig.L1_ALPHA,
            beta=0.0  # 禁用 FFT 损失
        )
    else:
        raise ValueError(f"不支持的损失类型: {config.LossConfig.LOSS_TYPE}")

    return loss_fn


# ============ 优化器和调度器 ============
def build_optimizer(model):
    """创建优化器"""
    if config.TrainConfig.OPTIMIZER == 'AdamW':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config.TrainConfig.LEARNING_RATE,
            weight_decay=config.TrainConfig.WEIGHT_DECAY,
            betas=config.TrainConfig.BETAS
        )
    elif config.TrainConfig.OPTIMIZER == 'Adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.TrainConfig.LEARNING_RATE,
            weight_decay=config.TrainConfig.WEIGHT_DECAY
        )
    else:
        raise ValueError(f"不支持的优化器: {config.TrainConfig.OPTIMIZER}")

    return optimizer


def build_scheduler(optimizer):
    """创建学习率调度器"""
    if config.TrainConfig.SCHEDULER == 'CosineAnnealingLR':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.TrainConfig.T_MAX,
            eta_min=config.TrainConfig.ETA_MIN
        )
    else:
        raise ValueError(f"不支持的调度器: {config.TrainConfig.SCHEDULER}")

    return scheduler


# ============ 数据加载 ============
def build_dataloaders(data_dir):
    """创建训练和验证数据加载器"""
    # 训练集
    train_dataset = SIDDRawDataset(
        root_dir=data_dir,
        subset='train',
        patch_size=config.DataConfig.PATCH_SIZE,
        augment=config.DataConfig.AUGMENTATION
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.TrainConfig.BATCH_SIZE,
        shuffle=True,
        num_workers=config.TrainConfig.NUM_WORKERS,
        pin_memory=config.TrainConfig.PIN_MEMORY,
        drop_last=config.TrainConfig.DROP_LAST
    )

    # 验证集
    val_dataset = SIDDRawDataset(
        root_dir=data_dir,
        subset='val',
        patch_size=config.DataConfig.PATCH_SIZE,
        augment=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,  # 验证使用 batch_size=1
        shuffle=False,
        num_workers=config.TrainConfig.NUM_WORKERS,
        pin_memory=config.TrainConfig.PIN_MEMORY
    )

    return train_loader, val_loader


# ============ PSNR 计算 ============
def calculate_psnr(pred, target, max_val=1.0):
    """计算 PSNR（添加数值稳定性保护）"""
    # Clamp 到合理范围
    pred = torch.clamp(pred, 0, max_val)
    target = torch.clamp(target, 0, max_val)

    mse = torch.mean((pred - target) ** 2)

    # 处理异常值
    if torch.isnan(mse) or torch.isinf(mse) or mse <= 1e-10:
        return 0.0  # 返回 0 而不是 NaN

    psnr = 20 * torch.log10(max_val / torch.sqrt(mse))

    # 再次检查
    if torch.isnan(psnr) or torch.isinf(psnr):
        return 0.0

    return psnr


# ============ 验证函数 ============
@torch.no_grad()
def validate(model, val_loader, device, epoch):
    """验证模型"""
    model.eval()
    total_psnr = 0.0
    total_loss = 0.0
    valid_count = 0

    loss_fn = build_loss_fn()

    pbar = tqdm(val_loader, desc=f"Epoch {epoch} 验证")

    for noisy, clean, meta in pbar:
        noisy = noisy.to(device)
        clean = clean.to(device)
        noise = noisy - clean

        # 检查输入数据有效性
        if torch.isnan(noisy).any() or torch.isinf(noisy).any():
            print(f"警告: 跳过包含 NaN/Inf 的样本")
            continue

        # 前向传播
        pred_noise = model(noisy)

        # 检查模型输出
        if torch.isnan(pred_noise).any() or torch.isinf(pred_noise).any():
            print(f"警告: 模型输出包含 NaN/Inf，跳过此样本")
            continue

        # 计算损失
        loss, l1_val, fft_val = loss_fn(pred_noise, noise)

        # 检查损失值
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"警告: 损失值为 NaN/Inf，跳过此样本")
            continue

        # 计算降噪结果
        denoised = noisy - pred_noise
        # clean 已经从 dataset 获取

        # Clamp 到合理范围
        denoised = torch.clamp(denoised, 0.0, 1.0)
        clean = torch.clamp(clean, 0.0, 1.0)

        # 计算 PSNR
        psnr = calculate_psnr(denoised, clean)

        # 只累加有效值
        if not torch.isnan(psnr) and not torch.isinf(psnr):
            total_psnr += psnr.item()
            total_loss += loss.item()
            valid_count += 1

        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'psnr': f'{psnr.item():.2f}'
        })

    # 使用有效样本数计算平均值
    if valid_count > 0:
        avg_psnr = total_psnr / valid_count
        avg_loss = total_loss / valid_count
    else:
        avg_psnr = 0.0
        avg_loss = 0.0
        print(f"警告: 所有验证样本都无效！")

    model.train()
    return avg_psnr, avg_loss


# ============ 训练函数 ============
def train_one_epoch(
    model,
    train_loader,
    optimizer,
    loss_fn,
    device,
    epoch,
    scaler=None
):
    """训练一个 epoch"""
    model.train()

    total_loss = 0.0
    total_l1 = 0.0
    total_fft = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} 训练")

    for batch_idx, (noisy, clean, meta) in enumerate(pbar):
        noisy = noisy.to(device)
        clean = clean.to(device)
        noise = noisy - clean

        optimizer.zero_grad()

        # 混合精度训练
        if scaler is not None:
            with autocast():
                pred_noise = model(noisy)
                loss, l1_val, fft_val = loss_fn(pred_noise, noise)

            scaler.scale(loss).backward()

            # 梯度裁剪
            if config.TrainConfig.GRADIENT_CLIP > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config.TrainConfig.GRADIENT_CLIP
                )

            scaler.step(optimizer)
            scaler.update()
        else:
            pred_noise = model(noisy)
            loss, l1_val, fft_val = loss_fn(pred_noise, noise)

            loss.backward()

            # 梯度裁剪
            if config.TrainConfig.GRADIENT_CLIP > 0:
                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config.TrainConfig.GRADIENT_CLIP
                )

            optimizer.step()

        # 统计
        total_loss += loss.item()
        total_l1 += l1_val.item()
        total_fft += fft_val.item()

        # 更新进度条
        if batch_idx % config.TrainConfig.LOG_INTERVAL == 0:
            avg_loss = total_loss / (batch_idx + 1)
            avg_l1 = total_l1 / (batch_idx + 1)
            avg_fft = total_fft / (batch_idx + 1)
            lr = optimizer.param_groups[0]['lr']

            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'l1': f'{avg_l1:.4f}',
                'fft': f'{avg_fft:.4f}',
                'lr': f'{lr:.6f}'
            })

    return total_loss / len(train_loader)


# ============ 保存检查点 ============
def save_checkpoint(model, optimizer, scheduler, epoch, best_psnr, save_path):
    """保存检查点"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_psnr': best_psnr,
    }, save_path)
    print(f"检查点已保存: {save_path}")


# ============ 主训练函数 ============
def main(args):
    """主训练函数"""
    # 打印配置
    config.print_config()

    # 设备
    device = get_device()

    # 创建模型
    model = build_model(device)

    # 创建损失函数
    loss_fn = build_loss_fn()

    # 创建优化器和调度器
    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer)

    # 混合精度训练
    scaler = GradScaler() if config.TrainConfig.USE_AMP else None

    # 数据加载
    if args.data_dir:
        train_loader, val_loader = build_dataloaders(args.data_dir)
    else:
        # 使用默认路径
        train_loader, val_loader = build_dataloaders(config.TRAIN_DATA_DIR)

    # 恢复训练
    start_epoch = 0
    best_psnr = 0.0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_psnr = checkpoint.get('best_psnr', 0.0)
        print(f"从 epoch {start_epoch} 恢复训练，最佳 PSNR: {best_psnr:.2f}")

    # 训练循环
    print(f"\n开始训练 ({config.TrainConfig.NUM_EPOCHS} epochs)...")
    print("-" * 60)

    for epoch in range(start_epoch, config.TrainConfig.NUM_EPOCHS):
        epoch_start = time.time()

        # 训练
        avg_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device,
            epoch, scaler
        )

        # 学习率调度
        scheduler.step()

        # 验证
        if (epoch + 1) % config.TrainConfig.VAL_FREQ == 0 and val_loader is not None:
            avg_psnr, val_loss = validate(model, val_loader, device, epoch + 1)

            # 保存最佳模型
            if avg_psnr > best_psnr:
                best_psnr = avg_psnr
                save_path = os.path.join(config.CHECKPOINT_DIR, 'best.pth')
                save_checkpoint(model, optimizer, scheduler, epoch, best_psnr, save_path)

            print(f"Epoch {epoch + 1}: 验证 PSNR = {avg_psnr:.2f} dB, 最佳 = {best_psnr:.2f} dB")

        # 定期保存
        if (epoch + 1) % config.TrainConfig.SAVE_FREQ == 0:
            save_path = os.path.join(config.CHECKPOINT_DIR, 'latest.pth')
            save_checkpoint(model, optimizer, scheduler, epoch, best_psnr, save_path)

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch + 1}/{config.TrainConfig.NUM_EPOCHS} 完成，耗时: {epoch_time:.1f}s")

    # 保存最终模型
    final_path = os.path.join(config.CHECKPOINT_DIR, 'final.pth')
    save_checkpoint(model, optimizer, scheduler, config.TrainConfig.NUM_EPOCHS - 1, best_psnr, final_path)

    print("\n训练完成!")
    print(f"最佳 PSNR: {best_psnr:.2f} dB")


# ============ 命令行参数 ============
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='NAFNet RAW 降噪训练')

    parser.add_argument('--data_dir', type=str, default=None,
                        help='SIDD 数据集目录')
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数 (覆盖配置文件)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='批次大小 (覆盖配置文件)')
    parser.add_argument('--lr', type=float, default=None,
                        help='学习率 (覆盖配置文件)')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的检查点路径')
    parser.add_argument('--device', type=str, default=None,
                        choices=['cuda', 'mps', 'cpu'],
                        help='强制使用指定设备')

    args = parser.parse_args()

    # 覆盖配置
    if args.epochs:
        config.TrainConfig.NUM_EPOCHS = args.epochs
    if args.batch_size:
        config.TrainConfig.BATCH_SIZE = args.batch_size
    if args.lr:
        config.TrainConfig.LEARNING_RATE = args.lr

    main(args)
