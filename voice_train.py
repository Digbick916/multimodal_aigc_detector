import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
from tqdm import tqdm
import yaml
import os
import warnings

warnings.filterwarnings('ignore')

from data_loader import TTSDataset
from model import LCNN
from utils import plot_confusion_matrix, plot_roc_curve, calculate_eer


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc=f'Epoch {epoch + 1} [Train]')
    for batch in pbar:
        features = batch['features'].unsqueeze(1).to(device)  # (batch, 1, n_lfcc, time)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })

    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    return avg_loss, accuracy


def validate_epoch(model, dataloader, criterion, device, epoch):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        pbar = tqdm(dataloader, desc=f'Epoch {epoch + 1} [Val]')
        for batch in pbar:
            features = batch['features'].unsqueeze(1).to(device)
            labels = batch['label'].to(device)

            outputs = model(features)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_probs.extend(probs[:, 1].cpu().numpy())  # TTS类的概率
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * np.mean(np.array(all_preds) == np.array(all_labels))

    # 计算EER（等错误率，语音检测关键指标）
    eer, threshold = calculate_eer(all_labels, all_probs)

    return avg_loss, accuracy, eer, threshold, np.array(all_probs), np.array(all_preds), np.array(all_labels)


def main():
    # 加载配置
    with open('voice_config.yaml', 'r',encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 设置设备
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建数据集
    full_dataset = TTSDataset(
        config['data']['real_dir'],
        config['data']['tts_dir'],
        config,
        max_duration=config['audio']['duration']
    )

    # 数据集划分
    train_ratio = config['training']['train_ratio']
    val_ratio = config['training']['val_ratio']
    test_ratio = config['training']['test_ratio']

    total_len = len(full_dataset)
    train_len = int(train_ratio * total_len)
    val_len = int(val_ratio * total_len)
    test_len = total_len - train_len - val_len

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_len, val_len, test_len],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}, 测试集: {len(test_dataset)}")

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # 创建模型
    model = LCNN(config).to(device)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay']
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # 训练循环
    best_val_eer = float('inf')
    best_model_state = None
    patience_counter = 0

    train_history = {'loss': [], 'acc': [], 'val_loss': [], 'val_acc': [], 'val_eer': []}

    for epoch in range(config['training']['epochs']):
        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, epoch)

        # 验证
        val_loss, val_acc, val_eer, _, val_probs, val_preds, val_labels = validate_epoch(
            model, val_loader, criterion, device, epoch
        )

        # 记录历史
        train_history['loss'].append(train_loss)
        train_history['acc'].append(train_acc)
        train_history['val_loss'].append(val_loss)
        train_history['val_acc'].append(val_acc)
        train_history['val_eer'].append(val_eer)

        print(f"Epoch {epoch + 1:03d}: "
              f"Train Loss={train_loss:.4f}, Acc={train_acc:.2f}% | "
              f"Val Loss={val_loss:.4f}, Acc={val_acc:.2f}%, EER={val_eer:.2%}")

        # 学习率调整
        scheduler.step(val_loss)

        # 早停和保存最佳模型
        if val_eer < best_val_eer:
            best_val_eer = val_eer
            best_model_state = model.state_dict().copy()
            patience_counter = 0

            # 保存最佳模型
            os.makedirs(config['save_dir'], exist_ok=True)
            save_path = os.path.join(config['save_dir'], config['model_name'])
            torch.save({
                'epoch': epoch,
                'model_state_dict': best_model_state,
                'optimizer_state_dict': optimizer.state_dict(),
                'val_eer': best_val_eer,
                'val_acc': val_acc,
                'config': config
            }, save_path)
            print(f"  保存最佳模型，EER={best_val_eer:.2%}")
        else:
            patience_counter += 1
            if patience_counter >= config['training']['patience']:
                print(f"早停触发，最佳EER={best_val_eer:.2%}")
                break

    # 加载最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # 最终测试
    print("\n" + "=" * 60)
    print("在测试集上评估...")
    test_loss, test_acc, test_eer, test_threshold, test_probs, test_preds, test_labels = validate_epoch(
        model, test_loader, criterion, device, -1
    )

    print(f"测试集结果:")
    print(f"  损失: {test_loss:.4f}")
    print(f"  准确率: {test_acc:.2f}%")
    print(f"  EER: {test_eer:.2%} (阈值={test_threshold:.4f})")

    # 可视化
    os.makedirs('results', exist_ok=True)
    plot_confusion_matrix(test_labels, test_preds, ['Real', 'TTS'],
                          save_path='results/confusion_matrix.png')
    plot_roc_curve(test_labels, test_probs, save_path='results/roc_curve.png')

    # 保存训练历史
    np.save('results/train_history.npy', train_history)

    return model, test_eer


if __name__ == '__main__':
    model, final_eer = main()