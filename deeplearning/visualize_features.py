import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from torchvision import datasets, transforms
import numpy as np
from mnist_model import MNISTNet, get_device
import os

# 配置中文字体支持
def setup_chinese_font():
    """设置中文字体"""
    mac_fonts = ['Arial Unicode MS', 'PingFang SC', 'STHeiti', 'Heiti SC']
    win_fonts = ['SimHei', 'Microsoft YaHei', 'SimSun']
    linux_fonts = ['WenQuanYi Micro Hei', 'WenQuanYi Zen Hei']
    
    all_fonts = mac_fonts + win_fonts + linux_fonts
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    
    for font in all_fonts:
        if font in available_fonts:
            plt.rcParams['font.sans-serif'] = [font]
            plt.rcParams['axes.unicode_minus'] = False
            print(f"使用字体: {font}")
            return
    
    plt.rcParams['font.sans-serif'] = all_fonts + ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    print("使用默认字体列表")

setup_chinese_font()


class FeatureExtractor(nn.Module):
    """特征提取器 - 用于提取每个卷积层的输出"""
    
    def __init__(self, model):
        super(FeatureExtractor, self).__init__()
        self.model = model
        self.features = {}
        
    def forward(self, x):
        """前向传播并保存每层特征"""
        self.features = {}
        
        # 第一个卷积块
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = torch.relu(x)
        self.features['conv1'] = x.clone()
        x = self.model.pool1(x)
        self.features['pool1'] = x.clone()
        
        # 第二个卷积块
        x = self.model.conv2(x)
        x = self.model.bn2(x)
        x = torch.relu(x)
        self.features['conv2'] = x.clone()
        x = self.model.pool2(x)
        self.features['pool2'] = x.clone()
        
        # 第三个卷积块
        x = self.model.conv3(x)
        x = self.model.bn3(x)
        x = torch.relu(x)
        self.features['conv3'] = x.clone()
        x = self.model.pool3(x)
        self.features['pool3'] = x.clone()
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 全连接层
        x = self.model.fc1(x)
        x = torch.relu(x)
        x = self.model.dropout1(x)
        
        x = self.model.fc2(x)
        x = torch.relu(x)
        x = self.model.dropout2(x)
        
        x = self.model.fc3(x)
        
        return x


def visualize_feature_maps(image, features, prediction, true_label, save_path='feature_maps.png'):
    """
    可视化卷积层的特征图
    
    参数:
        image: 原始输入图像 (1, 28, 28)
        features: 各层特征字典
        prediction: 预测结果
        true_label: 真实标签
        save_path: 保存路径
    """
    # 创建大图
    fig = plt.figure(figsize=(20, 12))
    
    # 定义每层显示的特征图数量
    num_features_to_show = 8
    
    # 1. 显示原始图像
    ax = plt.subplot(4, num_features_to_show, 1)
    ax.imshow(image.squeeze(), cmap='gray')
    ax.set_title(f'原始图像\n真实: {true_label}, 预测: {prediction}', fontsize=12, fontweight='bold')
    ax.axis('off')
    
    # 层信息
    layer_info = [
        ('conv1', '第1层卷积 (32通道, 28×28)\n提取边缘和线条', 32, (28, 28)),
        ('conv2', '第2层卷积 (64通道, 14×14)\n提取笔画组合', 64, (14, 14)),
        ('conv3', '第3层卷积 (128通道, 7×7)\n提取整体结构', 128, (7, 7)),
    ]
    
    # 2-4. 显示各层特征图
    for row_idx, (layer_name, title, num_channels, size) in enumerate(layer_info, start=1):
        feature_map = features[layer_name].squeeze().cpu().detach().numpy()
        
        # 显示该层的前N个特征图
        for col_idx in range(num_features_to_show):
            ax = plt.subplot(4, num_features_to_show, row_idx * num_features_to_show + col_idx + 1)
            
            if col_idx < num_channels:
                # 显示特征图
                fm = feature_map[col_idx]
                im = ax.imshow(fm, cmap='viridis')
                ax.set_title(f'通道 {col_idx}', fontsize=9)
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            else:
                ax.axis('off')
            
            # 只在第一列显示层信息
            if col_idx == 0:
                ax.set_ylabel(title, fontsize=10, fontweight='bold')
            
            ax.set_xticks([])
            ax.set_yticks([])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"特征图已保存到: {save_path}")
    plt.close()


def visualize_feature_statistics(features, save_path='feature_statistics.png'):
    """
    可视化特征图的统计信息
    
    参数:
        features: 各层特征字典
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    layer_names = ['conv1', 'pool1', 'conv2', 'pool2', 'conv3', 'pool3']
    layer_titles = [
        '卷积层1 (32通道)',
        '池化层1',
        '卷积层2 (64通道)',
        '池化层2',
        '卷积层3 (128通道)',
        '池化层3'
    ]
    
    for idx, (layer_name, title) in enumerate(zip(layer_names, layer_titles)):
        ax = axes[idx // 3, idx % 3]
        
        feature_map = features[layer_name].squeeze().cpu().detach().numpy()
        
        # 计算统计信息
        means = feature_map.mean(axis=(1, 2))
        stds = feature_map.std(axis=(1, 2))
        maxs = feature_map.max(axis=(1, 2))
        mins = feature_map.min(axis=(1, 2))
        
        # 绘制统计图
        x = np.arange(len(means))
        ax.plot(x, means, label='均值', marker='o', markersize=3)
        ax.fill_between(x, means - stds, means + stds, alpha=0.3, label='标准差范围')
        ax.plot(x, maxs, '--', label='最大值', alpha=0.5)
        ax.plot(x, mins, '--', label='最小值', alpha=0.5)
        
        ax.set_title(f'{title}\n形状: {feature_map.shape}', fontweight='bold')
        ax.set_xlabel('通道索引')
        ax.set_ylabel('激活值')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"特征统计图已保存到: {save_path}")
    plt.close()


def visualize_all_channels(features, layer_name, save_path=None):
    """
    可视化某一层的所有通道特征图
    
    参数:
        features: 特征字典
        layer_name: 层名称 ('conv1', 'conv2', 'conv3')
        save_path: 保存路径
    """
    feature_map = features[layer_name].squeeze().cpu().detach().numpy()
    num_channels = feature_map.shape[0]
    
    # 计算网格大小
    grid_size = int(np.ceil(np.sqrt(num_channels)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(20, 20))
    fig.suptitle(f'{layer_name.upper()} - 所有 {num_channels} 个通道的特征图', 
                 fontsize=16, fontweight='bold')
    
    for idx in range(grid_size * grid_size):
        ax = axes[idx // grid_size, idx % grid_size]
        
        if idx < num_channels:
            fm = feature_map[idx]
            im = ax.imshow(fm, cmap='viridis')
            ax.set_title(f'通道 {idx}', fontsize=8)
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout()
    
    if save_path is None:
        save_path = f'{layer_name}_all_channels.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"{layer_name} 所有通道已保存到: {save_path}")
    plt.close()


def compare_multiple_samples(model, test_loader, device, num_samples=6, save_path='multiple_samples_features.png'):
    """
    比较多个样本的特征图
    
    参数:
        model: 模型
        test_loader: 测试数据加载器
        device: 设备
        num_samples: 样本数量
        save_path: 保存路径
    """
    extractor = FeatureExtractor(model)
    extractor.eval()
    
    # 获取样本
    samples = []
    with torch.no_grad():
        for images, labels in test_loader:
            for i in range(min(num_samples - len(samples), len(images))):
                samples.append((images[i:i+1].to(device), labels[i].item()))
                if len(samples) >= num_samples:
                    break
            if len(samples) >= num_samples:
                break
    
    # 创建大图
    fig = plt.figure(figsize=(24, num_samples * 3))
    
    for sample_idx, (image, true_label) in enumerate(samples):
        # 前向传播
        output = extractor(image)
        prediction = output.argmax(dim=1).item()
        features = extractor.features
        
        # 显示原始图像
        ax = plt.subplot(num_samples, 10, sample_idx * 10 + 1)
        ax.imshow(image.squeeze().cpu(), cmap='gray')
        ax.set_title(f'样本{sample_idx+1}\n真:{true_label}\n预:{prediction}', fontsize=9)
        ax.axis('off')
        
        # 显示每层的第一个特征图
        for layer_idx, layer_name in enumerate(['conv1', 'conv2', 'conv3']):
            feature_map = features[layer_name].squeeze().cpu().detach().numpy()
            
            # 显示前3个通道
            for channel in range(3):
                ax = plt.subplot(num_samples, 10, sample_idx * 10 + 2 + layer_idx * 3 + channel)
                ax.imshow(feature_map[channel], cmap='viridis')
                if sample_idx == 0:
                    ax.set_title(f'{layer_name}\n通道{channel}', fontsize=8)
                ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"多样本对比图已保存到: {save_path}")
    plt.close()


def main():
    """主函数"""
    print("=" * 60)
    print("MNIST 卷积特征可视化")
    print("=" * 60)
    
    # 获取设备
    device = get_device()
    print(f"\n使用设备: {device}")
    
    # 加载模型
    model_path = 'models/mnist_best_model.pth'
    if not os.path.exists(model_path):
        print(f"错误: 找不到模型文件 {model_path}")
        print("请先运行 mnist_main.py 训练模型")
        return
    
    print(f"\n加载模型: {model_path}")
    model = MNISTNet(num_classes=10)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # 检查是否是完整的checkpoint还是仅state_dict
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"从epoch {checkpoint.get('epoch', 'N/A')} 加载模型")
        print(f"验证准确率: {checkpoint.get('val_acc', 0)*100:.2f}%")
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    print("模型加载成功!")
    
    # 加载测试数据
    print("\n加载测试数据...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=False,
        transform=transform
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=True
    )
    
    # 创建特征提取器
    extractor = FeatureExtractor(model)
    extractor.eval()
    
    # 获取一个测试样本
    print("\n获取测试样本...")
    with torch.no_grad():
        for images, labels in test_loader:
            image = images.to(device)
            true_label = labels.item()
            
            # 前向传播
            output = extractor(image)
            prediction = output.argmax(dim=1).item()
            
            print(f"\n样本信息:")
            print(f"  真实标签: {true_label}")
            print(f"  预测结果: {prediction}")
            print(f"  预测概率: {torch.softmax(output, dim=1)[0][prediction].item():.4f}")
            
            # 打印特征图信息
            print("\n各层特征图形状:")
            for layer_name, feature in extractor.features.items():
                print(f"  {layer_name:8s}: {tuple(feature.shape)}")
            
            break
    
    # 1. 可视化单个样本的特征图
    print("\n生成可视化图像...")
    visualize_feature_maps(
        image.cpu(),
        extractor.features,
        prediction,
        true_label,
        save_path='feature_maps.png'
    )
    
    # 2. 可视化特征统计信息
    visualize_feature_statistics(
        extractor.features,
        save_path='feature_statistics.png'
    )
    
    # 3. 可视化每层的所有通道
    for layer_name in ['conv1', 'conv2', 'conv3']:
        visualize_all_channels(
            extractor.features,
            layer_name,
            save_path=f'{layer_name}_all_channels.png'
        )
    
    # 4. 比较多个样本
    print("\n生成多样本对比图...")
    compare_multiple_samples(
        model,
        test_loader,
        device,
        num_samples=6,
        save_path='multiple_samples_features.png'
    )
    
    print("\n" + "=" * 60)
    print("可视化完成! 生成的文件:")
    print("  1. feature_maps.png - 单个样本的特征图")
    print("  2. feature_statistics.png - 特征统计信息")
    print("  3. conv1_all_channels.png - 第1层所有32个通道")
    print("  4. conv2_all_channels.png - 第2层所有64个通道")
    print("  5. conv3_all_channels.png - 第3层所有128个通道")
    print("  6. multiple_samples_features.png - 多样本对比图")
    print("=" * 60)


if __name__ == "__main__":
    main()

