from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

def gamma_trans(img, gamma, eps=1e-6):
    """伽马变换函数"""
    # 归一化到[0,1]范围
    img_norm = img.astype(np.float64) / 255.0
    # 应用伽马变换
    img_gamma = np.power(img_norm + eps, gamma)
    # 重新缩放到[0,255]范围
    return img_gamma * 255.0

def enhance_gamma_trans(img, gamma, contrast=1.0, brightness=0):
    """增强的伽马变换，包含对比度和亮度调整"""
    # 归一化
    img_norm = img.astype(np.float64) / 255.0
    
    # 伽马变换
    img_gamma = np.power(img_norm, gamma)
    
    # 对比度调整
    img_gamma = img_gamma * contrast
    
    # 亮度调整
    img_gamma = img_gamma + brightness
    
    # 限制到[0,1]范围
    img_gamma = np.clip(img_gamma, 0, 1)
    
    return img_gamma * 255.0

if __name__ == "__main__":
    # 读取原图
    img = Image.open("../data/supermoon.jpeg")
    img_array = np.array(img, dtype=np.float64)
    
    # 创建子图显示不同伽马值的效果
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('不同伽马变换效果对比', fontsize=16)
    
    # 原图
    axes[0, 0].imshow(img_array.astype(np.uint8))
    axes[0, 0].set_title('原图')
    axes[0, 0].axis('off')
    
    # 伽马值列表
    gamma_values = [0.5, 1.0, 1.5, 2.0, 2.5]
    positions = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    
    for i, (gamma, pos) in enumerate(zip(gamma_values, positions)):
        # 应用伽马变换
        img_gamma = gamma_trans(img_array, gamma)
        img_gamma = np.clip(img_gamma, 0, 255).astype(np.uint8)
        
        # 显示结果
        axes[pos[0], pos[1]].imshow(img_gamma)
        axes[pos[0], pos[1]].set_title(f'γ = {gamma}')
        axes[pos[0], pos[1]].axis('off')
        
        # 保存效果最好的图像（γ=1.5通常效果较好）
        if gamma == 1.5:
            img_result = Image.fromarray(img_gamma)
            img_result.save("gamma_trans_enhanced.jpeg")
    
    plt.tight_layout()
    plt.savefig("gamma_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # 额外保存一个增强版本
    img_enhanced = enhance_gamma_trans(img_array, gamma=1.2, contrast=1.1, brightness=0.05)
    img_enhanced = np.clip(img_enhanced, 0, 255).astype(np.uint8)
    img_enhanced_pil = Image.fromarray(img_enhanced)
    img_enhanced_pil.save("gamma_trans_enhanced_v2.jpeg")
    
    print("伽马变换完成！生成了以下文件：")
    print("- gamma_comparison.png: 不同伽马值对比图")
    print("- gamma_trans_enhanced.jpeg: 推荐效果图像 (γ=1.5)")
    print("- gamma_trans_enhanced_v2.jpeg: 增强版本图像")