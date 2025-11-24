#!/usr/bin/env python3
"""
MNIST 手写数字识别主程序
支持训练和评估两种模式
"""

import argparse
import torch
from mnist_model import create_model
from mnist_train import get_data_loaders, train_model, plot_training_history
from mnist_eval import evaluate_with_visualization


def get_device(device_name='auto'):
    """
    获取可用的设备
    
    参数:
        device_name (str): 设备名称 ('auto', 'cpu', 'cuda', 'mps')
    
    返回:
        torch.device: 设备对象
    """
    if device_name == 'auto':
        # 优先使用 MPS (Apple Silicon GPU)
        if torch.backends.mps.is_available():
            return torch.device('mps')
        # 其次使用 CUDA (NVIDIA GPU)
        elif torch.cuda.is_available():
            return torch.device('cuda')
        # 最后使用 CPU
        else:
            return torch.device('cpu')
    else:
        return torch.device(device_name)



def main():
    parser = argparse.ArgumentParser(description='MNIST 手写数字识别')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'eval', 'both'],
                        help='运行模式: train(训练), eval(评估), both(训练+评估)')
    parser.add_argument('--epochs', type=int, default=10,
                        help='训练轮数 (默认: 10)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批次大小 (默认: 64)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='学习率 (默认: 0.001)')
    parser.add_argument('--model_path', type=str, default='./models/mnist_best_model.pth',
                        help='模型路径 (用于评估模式)')
    parser.add_argument('--data_dir', type=str, default='./data',
                        help='数据目录 (默认: ./data)')
    parser.add_argument('--save_dir', type=str, default='./models',
                        help='模型保存目录 (默认: ./models)')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cpu', 'cuda', 'mps'],
                        help='设备类型: auto(自动选择), cpu, cuda(NVIDIA GPU), mps(Apple Silicon GPU) (默认: auto)')
    
    args = parser.parse_args()
    
    # 设置设备
    device = get_device(args.device)
    
    # 显示设备信息
    if device.type == 'mps':
        print(f"MPS (Apple Silicon GPU) 可用: {torch.backends.mps.is_available()}")
    elif device.type == 'cuda':
        print(f"CUDA 设备: {torch.cuda.get_device_name(0)}")
        print(f"CUDA 版本: {torch.version.cuda}")
    
    print("=" * 60)
    print("MNIST 手写数字识别系统")
    print("=" * 60)
    print(f"运行模式: {args.mode}")
    print(f"使用设备: {device}")
    print(f"批次大小: {args.batch_size}")
    print("-" * 60)
    
    # 训练模式
    if args.mode in ['train', 'both']:
        print("\n[训练模式]")
        
        # 加载数据
        print("\n加载数据集...")
        train_loader, val_loader = get_data_loaders(
            batch_size=args.batch_size,
            data_dir=args.data_dir
        )
        
        # 创建模型
        print("\n创建模型...")
        model = create_model(num_classes=10, device=device)
        
        # 训练模型
        print(f"\n开始训练 ({args.epochs} 个 epoch)...")
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=args.epochs,
            learning_rate=args.learning_rate,
            save_dir=args.save_dir
        )
        
        # 绘制训练历史
        print("\n生成训练历史图表...")
        plot_training_history(history, save_path='./training_history.png')
        
        print("\n[训练完成]")
    
    # 评估模式
    if args.mode in ['eval', 'both']:
        print("\n[评估模式]")
        
        model_path = args.model_path
        if args.mode == 'both':
            # 如果刚训练完，使用刚保存的模型
            import os
            model_path = os.path.join(args.save_dir, 'mnist_best_model.pth')
        
        try:
            test_acc = evaluate_with_visualization(
                model_path=model_path,
                device=device,
                num_samples=16
            )
            
            print("\n" + "=" * 60)
            print(f"[评估完成] 最终测试准确率: {test_acc:.2f}%")
            print("=" * 60)
        except FileNotFoundError:
            print(f"\n错误: 找不到模型文件 {model_path}")
            print("请先运行训练模式生成模型，或使用 --model_path 指定模型路径。")
            return
    
    print("\n程序执行完成！")


if __name__ == "__main__":
    main()

