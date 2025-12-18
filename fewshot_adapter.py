"""
Few-shot Adapter for CascadeVLM
利用 Try_again 方法构建的 knowledge_base 作为 Few-shot 样本
"""

import os
import json
import random
from typing import Dict, List
from pathlib import Path


class FewshotAdapter:
    """
    适配器：将 Try_again 的 knowledge_base 转换为 CascadeVLM 的 Few-shot 样本
    """
    
    def __init__(
        self, 
        knowledge_base_dir: str = "/data/yjx/MLLM/Try_again/experiments/dog120/knowledge_base",
        dataset_root: str = "/data/yjx/MLLM/Try_again/datasets/dogs_120"
    ):
        """
        初始化适配器
        
        Args:
            knowledge_base_dir: knowledge_base 目录路径
            dataset_root: 数据集根目录
        """
        self.knowledge_base_dir = knowledge_base_dir
        self.dataset_root = dataset_root
        self.images_dir = os.path.join(dataset_root, "Images")
        
        # 加载 category descriptions（包含类别信息）
        desc_file = os.path.join(knowledge_base_dir, "category_descriptions.json")
        with open(desc_file, 'r') as f:
            data = json.load(f)
            # 提取类别字典（第一个元素）
            self.category_desc = data[0] if isinstance(data, list) else data
        
        # 构建类别名到目录的映射
        self._build_class_to_dir_mapping()
        
        print(f"Loaded {len(self.category_desc)} categories from knowledge base")
        print(f"Found {len(self.class_to_dir)} class directories")
    
    def _build_class_to_dir_mapping(self):
        """构建类别名称到目录的映射"""
        self.class_to_dir = {}
        
        # 获取所有目录
        all_dirs = os.listdir(self.images_dir)
        
        for dir_name in all_dirs:
            # 目录格式: n02085620-Chihuahua 或 n02085782-Japanese_spaniel
            if '-' in dir_name:
                # 提取类别部分
                class_part = dir_name.split('-', 1)[1]
                
                # 转换为标准格式（空格分隔，首字母大写）
                # 例如: Japanese_spaniel -> Japanese Spaniel
                class_name_space = class_part.replace('_', ' ')
                class_name_title = ' '.join(word.capitalize() for word in class_name_space.split())
                
                # 同时保存多种格式的映射
                self.class_to_dir[class_name_title] = dir_name
                self.class_to_dir[class_part] = dir_name
                self.class_to_dir[class_part.replace('_', ' ')] = dir_name
    
    def get_class_images(self, class_name: str, num_samples: int = 5) -> List[str]:
        """
        为给定类别获取训练图像路径
        
        Args:
            class_name: 类别名称（如 "Chihuahua" 或 "Japanese Spaniel"）
            num_samples: 需要的样本数量
            
        Returns:
            图像路径列表
        """
        # 查找对应的目录
        dir_name = self.class_to_dir.get(class_name)
        
        if not dir_name:
            # 尝试其他匹配方式
            for key, value in self.class_to_dir.items():
                if class_name.lower() in key.lower() or key.lower() in class_name.lower():
                    dir_name = value
                    break
        
        if not dir_name:
            print(f"Warning: No directory found for class '{class_name}'")
            return []
        
        class_dir = os.path.join(self.images_dir, dir_name)
        
        # 获取该类别的所有图像
        images = [os.path.join(class_dir, f) 
                  for f in os.listdir(class_dir) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # 随机采样
        if len(images) == 0:
            print(f"Warning: No images found in {class_dir}")
            return []
        
        sampled = random.sample(images, min(num_samples, len(images)))
        return sampled
    
    def build_fewshot_examples(
        self, 
        candidates: List[str], 
        samples_per_class: int = 3
    ) -> Dict[str, List[str]]:
        """
        为候选类别构建 Few-shot 样本
        
        Args:
            candidates: 候选类别列表（来自 CLIP Top-K）
            samples_per_class: 每个类别的样本数
            
        Returns:
            {class_name: [image_paths]}
        """
        fewshot_examples = {}
        
        for class_name in candidates:
            # 从 knowledge base 中获取该类别的训练图像
            images = self.get_class_images(class_name, samples_per_class)
            fewshot_examples[class_name] = images
            
            if len(images) > 0:
                print(f"  {class_name}: {len(images)} images")
            else:
                print(f"  {class_name}: No images found")
        
        return fewshot_examples
    
    def get_category_description(self, class_name: str) -> str:
        """
        获取类别的描述（来自 knowledge base）
        
        Args:
            class_name: 类别名称
            
        Returns:
            描述文本
        """
        # 尝试不同格式的类别名
        desc = self.category_desc.get(class_name)
        if not desc:
            # 尝试带连字符的版本
            desc = self.category_desc.get(class_name.replace(' ', '-'))
        return desc or ""


def test_adapter():
    """测试适配器"""
    print("=" * 70)
    print("Testing FewshotAdapter")
    print("=" * 70)
    
    # 初始化适配器
    adapter = FewshotAdapter()
    
    # 测试候选类别（使用标准的类别名）
    test_candidates = ["Chihuahua", "Japanese Spaniel", "Maltese Dog", "Pekinese"]
    
    print(f"\nBuilding few-shot examples for: {test_candidates}")
    print("-" * 70)
    
    examples = adapter.build_fewshot_examples(test_candidates, samples_per_class=3)
    
    print("\n" + "=" * 70)
    print("Results:")
    print("=" * 70)
    for class_name, images in examples.items():
        print(f"\n{class_name} ({len(images)} images):")
        for img in images[:2]:  # 只显示前2张
            print(f"  - {os.path.basename(img)}")
        if len(images) > 2:
            print(f"  ... and {len(images)-2} more")
    
    # 测试获取描述
    print("\n" + "=" * 70)
    print("Category Description Example:")
    print("=" * 70)
    desc = adapter.get_category_description("Chihuahua")
    if desc:
        print(f"\nChihuahua:\n{desc[:300]}...")
    else:
        print("No description found")


if __name__ == "__main__":
    test_adapter()
