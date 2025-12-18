"""
CLIP Filter for CascadeVLM
Step 1: Candidate Selection using CLIP
"""

import torch
import clip
from PIL import Image
import numpy as np
from typing import List, Dict


class CLIPFilter:
    """
    CLIP 粗筛模块
    用于从所有类别中筛选出 Top-K 候选
    """
    
    def __init__(self, model_path: str, class_names: List[str], device: str = "cuda"):
        """
        初始化 CLIP Filter
        
        Args:
            model_path: CLIP 模型路径
            class_names: 所有类别名称列表
            device: 设备 (cuda/cpu)
        """
        self.device = device
        self.class_names = class_names
        
        print(f"Loading CLIP model from {model_path}...")
        
        # 使用 clip 库直接加载（不用 transformers）
        # 这样可以避免权重不匹配的问题
        try:
            # 尝试从本地路径加载
            import os
            if os.path.exists(model_path):
                # 使用 clip 库的 load 函数，指定模型名称
                # clip-vit-base-patch32 对应 ViT-B/32
                self.model, self.preprocess = clip.load("ViT-B/32", device=device, download_root=os.path.dirname(model_path))
            else:
                # 如果本地不存在，从网络下载
                self.model, self.preprocess = clip.load("ViT-B/32", device=device)
        except Exception as e:
            print(f"Warning: Failed to load from local path: {e}")
            print("Loading ViT-B/32 from OpenAI...")
            self.model, self.preprocess = clip.load("ViT-B/32", device=device)
        
        print("CLIP model loaded successfully!")
        
        # 预计算文本特征
        print("Pre-computing text embeddings...")
        self.text_features = self._encode_text(class_names)
        print(f"Text embeddings computed for {len(class_names)} classes")
    
    def _encode_text(self, texts: List[str]) -> torch.Tensor:
        """
        编码文本为特征向量
        
        Args:
            texts: 文本列表
            
        Returns:
            [num_texts, dim] 的特征张量
        """
        with torch.no_grad():
            # 将文本转换为 token
            text_tokens = clip.tokenize(texts).to(self.device)
            
            # 编码
            text_features = self.model.encode_text(text_tokens)
            
            # 归一化
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features
    
    def get_top_k_candidates(self, image_path: str, k: int = 5) -> Dict:
        """
        获取 Top-K 候选类别
        
        Args:
            image_path: 图像路径
            k: 候选数量
            
        Returns:
            {
                'probs': 所有类别的概率,
                'top_k_indices': Top-K 索引,
                'top_k_classes': Top-K 类别名,
                'top_k_probs': Top-K 概率,
                'top_1_class': Top-1 类别名
            }
        """
        # 加载并预处理图像
        image = Image.open(image_path).convert('RGB')
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        
        # 编码图像
        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            # 计算相似度
            similarity = (100.0 * image_features @ self.text_features.T).softmax(dim=-1)
            probs = similarity[0].cpu().numpy()
        
        # 获取 Top-K
        top_k_indices = np.argsort(probs)[-k:][::-1]
        top_k_probs = probs[top_k_indices]
        top_k_classes = [self.class_names[i] for i in top_k_indices]
        
        return {
            'probs': probs,
            'top_k_indices': top_k_indices,
            'top_k_classes': top_k_classes,
            'top_k_probs': top_k_probs,
            'top_1_class': top_k_classes[0]
        }


def test_clip_filter():
    """测试 CLIP Filter"""
    import sys
    sys.path.insert(0, '/data/yjx/MLLM/Try_again')
    from data.dog120 import DogDataset
    
    print("=" * 70)
    print("Testing CLIP Filter")
    print("=" * 70)
    
    # 加载数据集
    dataset = DogDataset(root='/data/yjx/MLLM/Try_again/datasets/dogs_120', train=False, transform=None)
    class_names = dataset.classes
    
    # 初始化 CLIP Filter
    clip_filter = CLIPFilter(
        model_path="/home/Dataset/Models/Clip/clip-vit-base-patch32",
        class_names=class_names
    )
    
    # 测试图像
    test_img, label, img_path = dataset[0]
    print(f"\nTest image: {img_path}")
    print(f"True label: {class_names[label]}")
    
    # 获取 Top-5
    result = clip_filter.get_top_k_candidates(img_path, k=5)
    
    print(f"\nTop-5 predictions:")
    for i, (cls, prob) in enumerate(zip(result['top_k_classes'], result['top_k_probs'])):
        print(f"  {i+1}. {cls}: {prob:.4f}")
    
    print(f"\nTop-1 class: {result['top_1_class']}")
    print(f"Correct: {result['top_1_class'] == class_names[label]}")


if __name__ == "__main__":
    test_clip_filter()
