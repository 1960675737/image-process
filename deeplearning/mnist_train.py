import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
from mnist_model import create_model

# 配置中文字体支持
def setup_chinese_font():
    """设置中文字体"""
    # macOS 常见中文字体
    mac_fonts = ['Arial Unicode MS', 'PingFang SC', 'STHeiti', 'Heiti SC']
    # Windows 常见中文字体
    win_fonts = ['SimHei', 'Microsoft YaHei', 'SimSun']
    # Linux 常见中文字体
    linux_fonts = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei']
    
    all_fonts = mac_fonts + win_fonts + linux_fonts
    
    # 检查可用字体
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    
    # 找到第一个可用的中文字体
    for font in all_fonts:
        if font in available_fonts:
            plt.rcParams['font.sans-serif'] = [font]
            plt.rcParams['axes.unicode_minus'] = False
            print(f"使用字体: {font}")
            return
    
    # 如果没有找到，使用默认列表（matplotlib 会尝试）
    plt.rcParams['font.sans-serif'] = all_fonts + ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    print("使用默认字体列表（可能无法正确显示中文）")

setup_chinese_font()


def get_data_loaders(batch_size=64, data_dir='./data'):
    """
    加载 MNIST 数据集
    
    参数:
        batch_size (int): 批次大小
        data_dir (str): 数据保存目录
    
    返回:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
    """
    # 数据预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST 的均值和标准差
    ])
    
    # 加载训练集
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )
    
    # 划分训练集和验证集（使用 80% 训练，20% 验证）
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    
    return train_loader, val_loader


def train_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # 每100个batch打印一次
        if (batch_idx + 1) % 100 == 0:
            print(f'  Batch [{batch_idx+1}/{len(train_loader)}], '
                  f'Loss: {loss.item():.4f}, '
                  f'Acc: {100 * correct / total:.2f}%')
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """验证模型"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def train_model(model, train_loader, val_loader, num_epochs=10, 
                learning_rate=0.001, save_dir='./models'):
    """
    训练模型
    
    参数:
        model: 模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        num_epochs (int): 训练轮数
        learning_rate (float): 学习率
        save_dir (str): 模型保存目录
    
    返回:
        history: 训练历史记录
    """
    device = next(model.parameters()).device
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    
    print(f"\n开始训练，共 {num_epochs} 个 epoch")
    print(f"学习率: {learning_rate}")
    print(f"设备: {device}")
    print("-" * 50)
    
    for epoch in range(num_epochs):
        print(f'\nEpoch [{epoch+1}/{num_epochs}]')
        
        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # 更新学习率
        scheduler.step()
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # 打印结果
        print(f'Epoch [{epoch+1}/{num_epochs}] 完成:')
        print(f'  训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%')
        print(f'  验证 - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%')
        print(f'  当前学习率: {scheduler.get_last_lr()[0]:.6f}')
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = os.path.join(save_dir, 'mnist_best_model.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'history': history
            }, best_model_path)
            print(f'  ✓ 保存最佳模型 (验证准确率: {val_acc:.2f}%)')
    
    print("\n" + "=" * 50)
    print(f"训练完成！最佳验证准确率: {best_val_acc:.2f}%")
    print(f"模型已保存至: {os.path.join(save_dir, 'mnist_best_model.pth')}")
    
    return history


def plot_training_history(history, save_path='./training_history.png'):
    """绘制训练历史曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # 损失曲线
    axes[0].plot(epochs, history['train_loss'], 'b-', label='训练损失', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='验证损失', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('训练和验证损失曲线')
    axes[0].legend()
    axes[0].grid(True)
    
    # 准确率曲线
    axes[1].plot(epochs, history['train_acc'], 'b-', label='训练准确率', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-', label='验证准确率', linewidth=2)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('训练和验证准确率曲线')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"训练历史图表已保存至: {save_path}")


def get_device():
    """获取最佳可用设备（优先 MPS，然后 CUDA，最后 CPU）"""
    if torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')


if __name__ == "__main__":
    # 设置设备
    device = get_device()
    print(f"使用设备: {device}")
    if device.type == 'mps':
        print("使用 Apple Silicon GPU (MPS) 加速训练")
    
    # 加载数据
    print("\n加载数据集...")
    train_loader, val_loader = get_data_loaders(batch_size=64, data_dir='./data')
    
    # 创建模型
    print("\n创建模型...")
    model = create_model(num_classes=10, device=device)
    
    # 训练模型
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=10,
        learning_rate=0.001,
        save_dir='./models'
    )
    
    # 绘制训练历史
    plot_training_history(history, save_path='./training_history.png')
    print("\n训练流程完成！")

