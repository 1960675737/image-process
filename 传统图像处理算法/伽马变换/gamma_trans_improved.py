from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def gamma_trans(img, gamma, eps=1e-6):
    """改进的伽马变换函数，保持纹理细节"""
    # 归一化到[0,1]范围
    img_norm = img.astype(np.float64) / 255.0
    
    # 应用伽马变换
    img_gamma = np.power(img_norm + eps, gamma)
    
    # 重新缩放到[0,255]范围
    return img_gamma * 255.0

def adaptive_gamma_trans(img, gamma, preserve_highlights=True):
    """自适应伽马变换，更好地保持纹理"""
    # 归一化
    img_norm = img.astype(np.float64) / 255.0
    
    if preserve_highlights:
        # 对高光区域使用较小的伽马值，对阴影区域使用较大的伽马值
        # 创建自适应伽马映射
        adaptive_gamma = np.where(img_norm > 0.7, gamma * 0.8, gamma * 1.2)
        img_gamma = np.power(img_norm, adaptive_gamma)
    else:
        img_gamma = np.power(img_norm, gamma)
    
    return img_gamma * 255.0

def histogram_equalization_gamma(img, gamma=1.0):
    """结合直方图均衡化的伽马变换"""
    # 归一化
    img_norm = img.astype(np.float64) / 255.0
    
    # 直方图均衡化
    img_eq = np.zeros_like(img_norm)
    for i in range(img_norm.shape[2] if len(img_norm.shape) == 3 else 1):
        if len(img_norm.shape) == 3:
            channel = img_norm[:, :, i]
        else:
            channel = img_norm
            
        # 计算累积分布函数
        hist, bins = np.histogram(channel.flatten(), 256, [0, 1])
        cdf = hist.cumsum()
        cdf_normalized = cdf / cdf[-1]
        
        # 应用均衡化
        if len(img_norm.shape) == 3:
            img_eq[:, :, i] = cdf_normalized[channel * 255].astype(np.float64) / 255.0
        else:
            img_eq = cdf_normalized[channel * 255].astype(np.float64) / 255.0
    
    # 应用伽马变换
    img_gamma = np.power(img_eq, gamma)
    
    return img_gamma * 255.0

if __name__ == "__main__":
    # 读取原图
    img = Image.open("../data/supermoon.jpeg")
    img_array = np.array(img, dtype=np.float64)
    
    print("原图信息：")
    print(f"图像尺寸: {img_array.shape}")
    print(f"像素值范围: {img_array.min():.2f} - {img_array.max():.2f}")
    
    # 创建对比图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('伽马变换纹理保持效果对比', fontsize=16, fontweight='bold')
    
    # 原图
    axes[0, 0].imshow(img_array.astype(np.uint8))
    axes[0, 0].set_title('Original Image\n原图', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # 不同方法处理
    methods = [
        ("Standard Gamma (γ=1.5)\n标准伽马变换", lambda x: gamma_trans(x, 1.5)),
        ("Adaptive Gamma (γ=1.2)\n自适应伽马变换", lambda x: adaptive_gamma_trans(x, 1.2)),
        ("Histogram + Gamma (γ=1.3)\n直方图均衡+伽马", lambda x: histogram_equalization_gamma(x, 1.3)),
        ("Standard Gamma (γ=0.8)\n标准伽马变换(增亮)", lambda x: gamma_trans(x, 0.8)),
        ("Adaptive Gamma (γ=0.9)\n自适应伽马变换(增亮)", lambda x: adaptive_gamma_trans(x, 0.9))
    ]
    
    positions = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    
    for i, ((title, method), pos) in enumerate(zip(methods, positions)):
        # 应用变换
        img_processed = method(img_array)
        img_processed = np.clip(img_processed, 0, 255).astype(np.uint8)
        
        # 显示结果
        axes[pos[0], pos[1]].imshow(img_processed)
        axes[pos[0], pos[1]].set_title(title, fontsize=11, fontweight='bold')
        axes[pos[0], pos[1]].axis('off')
        
        # 保存推荐的结果
        if i == 1:  # 自适应伽马变换
            img_result = Image.fromarray(img_processed)
            img_result.save("gamma_trans_texture_preserved.jpeg")
            print(f"\n推荐结果已保存: gamma_trans_texture_preserved.jpeg")
    
    plt.tight_layout()
    plt.savefig("gamma_texture_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # 计算并显示统计信息
    print("\n处理结果统计：")
    for i, (title, method) in enumerate(methods):
        img_processed = method(img_array)
        img_processed = np.clip(img_processed, 0, 255).astype(np.uint8)
        
        # 计算对比度（标准差）
        contrast = np.std(img_processed)
        brightness = np.mean(img_processed)
        
        print(f"{title.split('(')[0].strip()}:")
        print(f"  对比度 (标准差): {contrast:.2f}")
        print(f"  平均亮度: {brightness:.2f}")
        print()
    
    print("所有结果已保存完成！")
