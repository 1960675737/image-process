import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns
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
            return
    
    # 如果没有找到，使用默认列表（matplotlib 会尝试）
    plt.rcParams['font.sans-serif'] = all_fonts + ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

setup_chinese_font()


def get_test_loader(batch_size=64, data_dir='./data'):
    """
    加载 MNIST 测试集
    
    参数:
        batch_size (int): 批次大小
        data_dir (str): 数据保存目录
    
    返回:
        test_loader: 测试数据加载器
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    
    print(f"测试集大小: {len(test_dataset)}")
    
    return test_loader


def evaluate_model(model, test_loader, device):
    """
    评估模型在测试集上的性能
    
    参数:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 设备
    
    返回:
        test_acc: 测试准确率
        all_preds: 所有预测结果
        all_labels: 所有真实标签
    """
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    print("\n正在评估模型...")
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    test_acc = 100 * correct / total
    
    print(f"测试准确率: {test_acc:.2f}% ({correct}/{total})")
    
    return test_acc, np.array(all_preds), np.array(all_labels)


def visualize_predictions(model, test_loader, device, num_samples=16, save_path='./predictions.png'):
    """
    可视化预测结果
    
    参数:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 设备
        num_samples (int): 显示的样本数量
        save_path (str): 保存路径
    """
    model.eval()
    
    # 获取一批数据
    data_iter = iter(test_loader)
    images, labels = next(data_iter)
    images, labels = images.to(device), labels.to(device)
    
    # 预测
    with torch.no_grad():
        outputs = model(images[:num_samples])
        _, predicted = torch.max(outputs, 1)
        predicted = predicted.cpu().numpy()
    
    # 反归一化用于显示
    mean = 0.1307
    std = 0.3081
    images_vis = images[:num_samples].cpu()
    images_vis = images_vis * std + mean
    images_vis = torch.clamp(images_vis, 0, 1)
    
    labels_vis = labels[:num_samples].cpu().numpy()
    
    # 绘制
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    fig.suptitle('MNIST 测试集预测结果', fontsize=16, fontweight='bold')
    
    for i in range(num_samples):
        row = i // 4
        col = i % 4
        
        axes[row, col].imshow(images_vis[i].squeeze(), cmap='gray')
        
        # 正确预测显示绿色，错误预测显示红色
        color = 'green' if predicted[i] == labels_vis[i] else 'red'
        title = f'真实: {labels_vis[i]}, 预测: {predicted[i]}'
        axes[row, col].set_title(title, color=color, fontweight='bold')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"预测结果可视化已保存至: {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, save_path='./confusion_matrix.png'):
    """
    绘制混淆矩阵
    
    参数:
        y_true: 真实标签
        y_pred: 预测标签
        save_path (str): 保存路径
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    plt.title('混淆矩阵', fontsize=16, fontweight='bold')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"混淆矩阵已保存至: {save_path}")
    plt.close()
    
    # 计算每个类别的准确率
    print("\n各类别准确率:")
    class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    for i, acc in enumerate(class_acc):
        print(f"  数字 {i}: {acc:.2f}%")


def evaluate_with_visualization(model_path, device='cpu', num_samples=16):
    """
    完整的评估流程（包括可视化）
    
    参数:
        model_path (str): 模型路径
        device (str): 设备类型
        num_samples (int): 可视化样本数量
    """
    device = torch.device(device)
    
    # 加载模型
    print(f"加载模型: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    model = create_model(num_classes=10, device=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if 'val_acc' in checkpoint:
        print(f"模型训练时的验证准确率: {checkpoint['val_acc']:.2f}%")
    
    # 加载测试集
    print("\n加载测试集...")
    test_loader = get_test_loader(batch_size=64, data_dir='./data')
    
    # 评估模型
    test_acc, all_preds, all_labels = evaluate_model(model, test_loader, device)
    
    # 可视化预测结果
    print("\n生成预测结果可视化...")
    visualize_predictions(model, test_loader, device, num_samples=num_samples)
    
    # 绘制混淆矩阵
    print("\n生成混淆矩阵...")
    plot_confusion_matrix(all_labels, all_preds)
    
    return test_acc


def get_device():
    """获取最佳可用设备（优先 MPS，然后 CUDA，最后 CPU）"""
    if torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')


if __name__ == "__main__":
    import sys
    
    # 设置设备
    device = get_device()
    print(f"使用设备: {device}")
    if device.type == 'mps':
        print("使用 Apple Silicon GPU (MPS) 加速评估")
    
    # 模型路径
    model_path = './models/mnist_best_model.pth'
    
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    
    try:
        test_acc = evaluate_with_visualization(model_path, device=device)
        print("\n" + "=" * 50)
        print(f"评估完成！最终测试准确率: {test_acc:.2f}%")
    except FileNotFoundError:
        print(f"\n错误: 找不到模型文件 {model_path}")
        print("请先运行训练脚本生成模型。")

