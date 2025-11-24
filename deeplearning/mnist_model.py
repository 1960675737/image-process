import torch
import torch.nn as nn
import torch.nn.functional as F


class MNISTNet(nn.Module):
    """MNIST 手写数字识别 CNN 模型"""
    
    def __init__(self, num_classes=10):
        """
        初始化模型
        
        参数:
            num_classes (int): 分类数量，默认10（0-9）
        """
        super(MNISTNet, self).__init__()
        
        # 第一个卷积块
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 第二个卷积块
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 第三个卷积块
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # 全连接层
        # 经过3次池化，28x28 -> 14x14 -> 7x7 -> 3x3
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        """前向传播"""
        # 第一个卷积块
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        
        # 第二个卷积块
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        
        # 第三个卷积块
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool3(x)
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 全连接层
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = F.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x
    
    def count_parameters(self):
        """统计模型参数数量"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params, trainable_params


def create_model(num_classes=10, device='cpu'):
    """
    创建并初始化模型
    
    参数:
        num_classes (int): 分类数量
        device (str): 设备类型（'cpu' 或 'cuda'）
    
    返回:
        model: 初始化后的模型
    """
    model = MNISTNet(num_classes=num_classes)
    model = model.to(device)
    
    total_params, trainable_params = model.count_parameters()
    print(f"模型已创建")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    
    return model


def get_device():
    """获取最佳可用设备（优先 MPS，然后 CUDA，最后 CPU）"""
    if torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')


if __name__ == "__main__":
    # 测试模型
    device = get_device()
    print(f"使用设备: {device}")
    if device.type == 'mps':
        print("使用 Apple Silicon GPU (MPS) 进行测试")
    
    model = create_model(num_classes=10, device=device)
    
    # 测试前向传播
    dummy_input = torch.randn(1, 1, 28, 28).to(device)
    output = model(dummy_input)
    print(f"\n输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    print(f"输出示例: {output[0]}")

