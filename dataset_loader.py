"""
Dataset Loader for CascadeVLM
统一加载不同的细粒度分类数据集
"""

import os
import sys
from typing import List, Tuple, Dict, Optional
from pathlib import Path
from collections import defaultdict

# Add Try_again to path
sys.path.insert(0, '/data/yjx/MLLM/Try_again')

from data.dog120 import DogDataset
from data.pet37 import PetDataset
from data.flower102 import FlowerDataset


class DatasetLoader:
    """
    统一的数据集加载器
    支持 Few-shot 所需的训练数据索引
    支持从指定文件夹加载图片
    """
    
    SUPPORTED_DATASETS = {
        'dogs120': {
            'class': DogDataset,
            'root': '/data/yjx/MLLM/Try_again/datasets/dogs_120',
            'num_classes': 120
        },
        'pet37': {
            'class': PetDataset,
            'root': '/data/yjx/MLLM/Try_again/datasets/pet37',
            'num_classes': 37
        },
        'flowers102': {
            'class': FlowerDataset,
            'root': '/data/yjx/MLLM/Try_again/datasets/flowers_102',
            'num_classes': 102
        }
    }
    
    def __init__(self, dataset_name: str, test_folder: Optional[str] = None):
        """
        初始化数据集加载器
        
        Args:
            dataset_name: 数据集名称 (dogs120, pet37, flowers102等)
            test_folder: 可选，指定测试图片文件夹路径
        """
        if dataset_name not in self.SUPPORTED_DATASETS:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        self.dataset_name = dataset_name
        self.config = self.SUPPORTED_DATASETS[dataset_name]
        self.test_folder = test_folder
        
        # 加载训练集和测试集
        dataset_class = self.config['class']
        root = self.config['root']
        
        self.train_dataset = dataset_class(root=root, train=True, transform=None)
        
        # 如果指定了 test_folder，则不加载测试集
        if test_folder is None:
            self.test_dataset = dataset_class(root=root, train=False, transform=None)
        else:
            self.test_dataset = None
        
        self.classes = self.train_dataset.classes
        self.num_classes = len(self.classes)
        
        # 构建训练数据索引：class_name -> [image_paths]
        print("Building training data index for Few-shot...")
        self.training_data_index = self._build_training_index()
        
        print(f"Loaded {dataset_name}")
        print(f"  Train samples: {len(self.train_dataset)}")
        if self.test_dataset:
            print(f"  Test samples: {len(self.test_dataset)}")
        else:
            print(f"  Test folder: {test_folder}")
        print(f"  Classes: {self.num_classes}")
        print(f"  Training index: {sum(len(v) for v in self.training_data_index.values())} images indexed")
    
    def _build_training_index(self) -> Dict[str, List[str]]:
        """
        构建训练数据索引
        
        Returns:
            {class_name: [image_path1, image_path2, ...]}
        """
        index = defaultdict(list)
        
        for i in range(len(self.train_dataset)):
            img, label, img_path = self.train_dataset[i]
            class_name = self.classes[label]
            index[class_name].append(img_path)
        
        return dict(index)
    
    def _parse_class_name(self, folder_name: str) -> str:
        """
        从文件夹名解析类别名
        
        支持格式:
        - n02085620-Chihuahua -> Chihuahua
        - 000.Chihuaha -> Chihuaha
        - 001.Japanese_Spaniel -> Japanese Spaniel
        
        Args:
            folder_name: 文件夹名
            
        Returns:
            标准化的类别名
        """
        # 格式1: 000.Chihuaha
        if '.' in folder_name and folder_name.split('.')[0].isdigit():
            class_name_raw = folder_name.split('.', 1)[1]
        # 格式2: n02085620-Chihuahua
        elif '-' in folder_name:
            class_name_raw = folder_name.split('-', 1)[1]
        else:
            class_name_raw = folder_name
        
        # 转换下划线为空格
        class_name = class_name_raw.replace('_', ' ')
        
        return class_name
    
    def _load_images_from_folder(self, folder_path: str) -> List[Tuple[str, int, str]]:
        """
        从指定文件夹加载所有图片
        
        Args:
            folder_path: 文件夹路径
            
        Returns:
            List of (image_path, label_idx, class_name)
        """
        samples = []
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        # 遍历所有子文件夹
        for class_dir in sorted(os.listdir(folder_path)):
            class_path = os.path.join(folder_path, class_dir)
            
            if not os.path.isdir(class_path):
                continue
            
            # 解析类别名
            class_name = self._parse_class_name(class_dir)
            
            # 查找对应的类别索引（直接匹配）
            label_idx = -1
            for idx, cls in enumerate(self.classes):
                if cls.lower() == class_name.lower() or cls.replace(' ', '_').lower() == class_name.replace(' ', '_').lower():
                    label_idx = idx
                    class_name = cls  # 使用标准类别名
                    break
            
            if label_idx == -1:
                print(f"Warning: Class '{class_name}' (from folder '{class_dir}') not found in dataset classes, skipping")
                continue
            
            # 加载该类别下的所有图片
            for img_file in sorted(os.listdir(class_path)):
                if Path(img_file).suffix.lower() in image_extensions:
                    img_path = os.path.join(class_path, img_file)
                    samples.append((img_path, label_idx, class_name))
        
        return samples
    
    def get_test_samples(self, max_samples: int = None) -> List[Tuple[str, int, str]]:
        """
        获取测试样本
        
        Args:
            max_samples: 最大样本数（None表示全部）
            
        Returns:
            List of (image_path, label_idx, class_name)
        """
        # 如果指定了 test_folder，从文件夹加载
        if self.test_folder:
            samples = self._load_images_from_folder(self.test_folder)
            print(f"Loaded {len(samples)} images from {self.test_folder}")
        else:
            # 否则从测试集加载
            samples = []
            num_samples = len(self.test_dataset) if max_samples is None else min(max_samples, len(self.test_dataset))
            
            for i in range(num_samples):
                img, label, img_path = self.test_dataset[i]
                class_name = self.classes[label]
                samples.append((img_path, label, class_name))
        
        # 限制样本数
        if max_samples is not None:
            samples = samples[:max_samples]
        
        return samples
    
    def get_support_images(self, class_names: List[str], num_per_class: int = 1) -> Dict[str, List[str]]:
        """
        为给定类别获取支持集图像（用于 Few-shot Prompt）
        
        Args:
            class_names: 候选类别名称列表（来自 CLIP Top-K）
            num_per_class: 每个类别抽取的示例数量
            
        Returns:
            {class_name: [image_paths]}
        """
        import random
        
        support_set = {}
        for class_name in class_names:
            if class_name in self.training_data_index:
                available_images = self.training_data_index[class_name]
                # 随机抽取 num_per_class 张图
                sampled = random.sample(available_images, min(num_per_class, len(available_images)))
                support_set[class_name] = sampled
            else:
                print(f"Warning: No training images for class '{class_name}'")
                support_set[class_name] = []
        
        return support_set


def test_loader():
    """测试数据加载器"""
    print("=" * 70)
    print("Testing DatasetLoader")
    print("=" * 70)
    
    # 测试1: 从标准测试集加载
    print("\n1. Loading from standard test set:")
    print("-" * 70)
    loader1 = DatasetLoader('dogs120')
    test_samples1 = loader1.get_test_samples(max_samples=3)
    print(f"Loaded {len(test_samples1)} samples")
    for img_path, label, class_name in test_samples1[:2]:
        print(f"  {class_name}: {os.path.basename(img_path)}")
    
    # 测试2: 从指定文件夹加载
    print("\n2. Loading from custom folder:")
    print("-" * 70)
    test_folder = "/data/yjx/MLLM/Try_again/datasets/dogs_120/images_discovery_all_1"
    loader2 = DatasetLoader('dogs120', test_folder=test_folder)
    test_samples2 = loader2.get_test_samples(max_samples=10)
    print(f"Loaded {len(test_samples2)} samples from folder")
    for img_path, label, class_name in test_samples2[:5]:
        print(f"  {class_name}: {os.path.basename(img_path)}")


if __name__ == "__main__":
    test_loader()
