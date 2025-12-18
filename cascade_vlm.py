"""
CascadeVLM Main Pipeline
集成 4-step 级联推理流程
"""

from clip_filter import CLIPFilter
from entropy_gatekeeper import EntropyGatekeeper
from qwen_vl_bot import QwenVLBot
from typing import Dict, List, Optional


class CascadeVLM:
    """
    CascadeVLM 主流程
    
    4-Step Pipeline:
    1. CLIP Filter: 候选类别筛选（使用完整概率分布）
    2. Entropy Gatekeeper: 熵阈值判断（使用完整概率分布）
    3. Prompt Construction: 构建 Zero-shot 或 Few-shot Prompt
    4. LVLM Inference: 最终分类
    """
    
    def __init__(
        self,
        clip_model_path: str,
        qwen_model_path: str,
        class_names: List[str],
        top_k: int = 5,
        tau: float = 0.5,
        mode: str = "zero_shot",
        dataset_type: str = "dog",
        training_data_index: Optional[Dict[str, List[str]]] = None
    ):
        """
        初始化 CascadeVLM
        
        Args:
            clip_model_path: CLIP 模型路径
            qwen_model_path: Qwen-VL 模型路径
            class_names: 所有类别名称列表
            top_k: CLIP 筛选的候选数量
            tau: 熵阈值
            mode: "zero_shot" 或 "few_shot"
            dataset_type: 数据集类型 (dog/flower/pet)
            training_data_index: 训练数据索引 {class_name: [image_paths]}
        """
        print("=" * 60)
        print("Initializing CascadeVLM...")
        print(f"Dataset: {dataset_type}")
        print(f"Top-K: {top_k}")
        print(f"Tau: {tau}")
        print(f"Mode: {mode}")
        print("=" * 60)
        
        self.class_names = class_names
        self.top_k = top_k
        self.tau = tau
        self.mode = mode
        self.dataset_type = dataset_type
        self.training_data_index = training_data_index
        
        # Step 1: CLIP Filter
        self.clip_filter = CLIPFilter(clip_model_path, class_names)
        
        # Step 2: Entropy Gatekeeper
        self.gatekeeper = EntropyGatekeeper(tau)
        
        # Step 3&4: Qwen-VL Bot (延迟加载)
        self.qwen_bot = QwenVLBot(qwen_model_path)
        
        # Few-shot 模式检查
        if self.mode == "few_shot" and self.training_data_index is None:
            raise ValueError("Few-shot mode requires training_data_index")
        
        print("CascadeVLM initialized successfully!")
    
    def predict(self, image_path: str) -> Dict:
        """
        对单张图像进行预测
        
        Args:
            image_path: 图像路径
            
        Returns:
            {
                'prediction': 预测类别,
                'used_lvlm': 是否使用 LVLM,
                'entropy': 熵值,
                'top_k_candidates': Top-K 候选列表,
                'top_k_probs': Top-K 概率
            }
        """
        # ============================================================
        # Step 1: CLIP Filter (候选类别筛选)
        # ============================================================
        clip_result = self.clip_filter.get_top_k_candidates(image_path, self.top_k)
        
        top_k_classes = clip_result['top_k_classes']
        top_k_probs = clip_result['top_k_probs']
        top_1_class = clip_result['top_1_class']
        all_probs = clip_result['probs']  # 完整的概率分布（所有类别）
        
        # ============================================================
        # Step 2: Entropy Gatekeeper (熵阈值判断)
        # 重要：使用完整的概率分布计算熵，而不是只用 Top-K
        # ============================================================
        entropy = self.gatekeeper.compute_entropy(all_probs)
        should_use_lvlm = self.gatekeeper.should_cascade(all_probs)
        
        # 如果熵低于阈值，直接返回 CLIP Top-1
        if not should_use_lvlm:
            return {
                'prediction': top_1_class,
                'used_lvlm': False,
                'entropy': entropy,
                'top_k_candidates': top_k_classes,
                'top_k_probs': top_k_probs.tolist()
            }
        
        # ============================================================
        # Step 3&4: LVLM Inference (动态构建 Prompt + 推理)
        # ============================================================
        
        # Few-shot 模式：获取支持集
        support_set = None
        if self.mode == "few_shot":
            # 从训练数据索引中获取 Top-K 候选类别的示例图
            support_set = {}
            for class_name in top_k_classes:
                if class_name in self.training_data_index:
                    # 随机抽取1张图作为示例
                    import random
                    available_imgs = self.training_data_index[class_name]
                    support_set[class_name] = [random.choice(available_imgs)]
                else:
                    support_set[class_name] = []
        
        # 调用 LVLM 推理
        lvlm_prediction = self.qwen_bot.inference(
            test_image_path=image_path,
            candidate_classes=top_k_classes,
            mode=self.mode,
            support_set=support_set,
            dataset_type=self.dataset_type
        )
        
        return {
            'prediction': lvlm_prediction,
            'used_lvlm': True,
            'entropy': entropy,
            'top_k_candidates': top_k_classes,
            'top_k_probs': top_k_probs.tolist()
        }


def test_cascade():
    """测试 CascadeVLM 主流程"""
    import sys
    sys.path.insert(0, '/data/yjx/MLLM/Try_again')
    from data.dog120 import DogDataset
    
    
    # 加载数据集
    dataset = DogDataset(root='/data/yjx/MLLM/Try_again/datasets/dogs_120', train=False, transform=None)
    class_names = dataset.classes
    
    # 构建训练数据索引（模拟）
    print("\nBuilding training data index...")
    train_dataset = DogDataset(root='/data/yjx/MLLM/Try_again/datasets/dogs_120', train=True, transform=None)
    training_data_index = {}
    for i in range(len(train_dataset)):
        _, label, img_path = train_dataset[i]
        class_name = class_names[label]
        if class_name not in training_data_index:
            training_data_index[class_name] = []
        training_data_index[class_name].append(img_path)
    print(f"Training index built: {len(training_data_index)} classes")
    
    # 测试 Zero-shot
    
    cascade_zero = CascadeVLM(
        clip_model_path="/home/Dataset/Models/Clip/clip-vit-base-patch32",
        qwen_model_path="/data/yjx/MLLM/models/Qwen2.5-VL-7B-Instruct",
        class_names=class_names,
        top_k=5,
        tau=0.3,  # 低阈值，容易触发 LVLM
        mode="zero_shot",
        dataset_type="dog"
    )
    
    # 测试图像
    test_img, label, img_path = dataset[0]
    print(f"\nTest image: {img_path}")
    print(f"True label: {class_names[label]}")
    
    result = cascade_zero.predict(img_path)
    print(f"\nResult:")
    print(f"  Prediction: {result['prediction']}")
    print(f"  Used LVLM: {result['used_lvlm']}")
    print(f"  Entropy: {result['entropy']:.4f}")
    print(f"  Top-5 candidates: {result['top_k_candidates']}")
    
    # 测试 Few-shot
    print("\n" + "=" * 70)
    print("Test 2: Few-shot Mode (tau=0.3)")
    print("=" * 70)
    
    cascade_few = CascadeVLM(
        clip_model_path="/home/Dataset/Models/Clip/clip-vit-base-patch32",
        qwen_model_path="/data/yjx/MLLM/models/Qwen2.5-VL-7B-Instruct",
        class_names=class_names,
        top_k=5,
        tau=0.3,
        mode="few_shot",
        dataset_type="dog",
        training_data_index=training_data_index
    )
    
    result_few = cascade_few.predict(img_path)
    print(f"\nResult:")
    print(f"  Prediction: {result_few['prediction']}")
    print(f"  Used LVLM: {result_few['used_lvlm']}")
    print(f"  Entropy: {result_few['entropy']:.4f}")
    print(f"  Top-5 candidates: {result_few['top_k_candidates']}")


if __name__ == "__main__":
    test_cascade()
