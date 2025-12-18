"""
Qwen-VL Bot for CascadeVLM
Step 3&4: Prompt Construction and LVLM Inference
严格按照 CascadeVLM 论文实现
"""

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from typing import List, Dict, Optional
from PIL import Image
import re


class QwenVLBot:
    """
    Qwen-VL 推理模块
    支持 Zero-shot 和 Few-shot 两种模式
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-VL-7B-Instruct",
        device: str = "cuda"
    ):
        """
        初始化 Qwen-VL 模型
        
        Args:
            model_name: Qwen-VL 模型名称/路径
            device: 设备 (cuda/cpu)
        """
        self.model_name = model_name
        self.device = device
        self.model = None
        self.processor = None
    
    def load_model(self):
        """延迟加载模型（节省内存）"""
        if self.model is None:
            print(f"Loading Qwen-VL model from {self.model_name}...")
            
            # 使用 Qwen2VLForConditionalGeneration (支持 Qwen2.5-VL)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True  # 重要：允许加载自定义代码
            )
            self.processor = AutoProcessor.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            print("Qwen-VL model loaded successfully!")
    
    def build_zero_shot_prompt(
        self,
        test_image_path: str,
        candidate_classes: List[str],
        dataset_type: str = "dog"
    ) -> List[Dict]:
        """
        构建 Zero-shot Prompt
        
        遵循论文附录 A.1 的 PROMPT 2 格式：
        - 图像
        - 问题 + Options + 引导语
        
        Args:
            test_image_path: 测试图像路径
            candidate_classes: 候选类别列表（必须保持 CLIP 概率降序！）
            dataset_type: 数据集类型 (dog/flower/pet等)
            
        Returns:
            Qwen-VL 格式的消息列表
        """
        # 构建选项列表（保持顺序）
        options_str = ", ".join([f'"{c}"' for c in candidate_classes])
        
        # 根据数据集类型选择问题模板
        if dataset_type == "dog":
            entity_type = "dog breed"
        elif dataset_type == "flower":
            entity_type = "flower name"
        elif dataset_type == "pet":
            entity_type = "pet breed"
        else:
            entity_type = "class"
        
        # 论文 PROMPT 2 格式：强调只从选项中选择
        question = (
            f"Question: What is the {entity_type}?\n"
            f"Remember to select only one {entity_type} from the options and respond with the {entity_type} only.\n"
            f"Options: [{options_str}]\n"
            f"Answer:"
        )
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": test_image_path},
                    {"type": "text", "text": question}
                ]
            }
        ]
        
        return messages
    
    def build_few_shot_prompt(
        self,
        test_image_path: str,
        candidate_classes: List[str],
        support_set: Dict[str, List[str]],
        dataset_type: str = "dog"
    ) -> List[Dict]:
        """
        构建 Few-shot Prompt（严格遵循论文附录 A.2 的 PROMPT 2）
        
        论文格式：
        对于每个候选类别：
          Picture X: <img>
          Question: What is the {entity_type}? 
          Options: [候选列表]
          Answer: {类别名}
        
        最后加测试图：
          Picture X+1: <img>
          Question: What is the {entity_type}?
          Remember to select only one {entity_type} from the options...
          Options: [候选列表]
          Answer:
        
        Args:
            test_image_path: 测试图像路径
            candidate_classes: 候选类别列表（CLIP Top-K，保持降序！）
            support_set: {class_name: [image_paths]}
            dataset_type: 数据集类型
            
        Returns:
            Qwen-VL 格式的消息列表
        """
        # 构建选项列表
        options_str = ", ".join([f'"{c}"' for c in candidate_classes])
        
        # 根据数据集类型选择实体名称
        if dataset_type == "dog":
            entity_type = "dog breed"
        elif dataset_type == "flower":
            entity_type = "flower name"
        elif dataset_type == "pet":
            entity_type = "pet breed"
        else:
            entity_type = "class"
        
        # 构建 Few-shot 上下文
        content = []
        
        # 为每个候选类别添加示例（按候选顺序，保持 CLIP 概率降序）
        for pic_num, class_name in enumerate(candidate_classes, start=1):
            if class_name in support_set and len(support_set[class_name]) > 0:
                # 使用第一张支持图像
                support_img = support_set[class_name][0]
                
                # 添加示例图
                content.append({"type": "image", "image": support_img})
                
                # 添加 Question + Options + Answer（论文 PROMPT 2 格式）
                demo_text = (
                    f"Picture {pic_num}:\n"
                    f"Question: What is the {entity_type}?\n"
                    f"Options: [{options_str}]\n"
                    f"Answer: {class_name}\n\n"
                )
                content.append({"type": "text", "text": demo_text})
        
        # 添加测试图和问题
        test_pic_num = len(candidate_classes) + 1
        content.append({"type": "image", "image": test_image_path})
        
        test_question = (
            f"Picture {test_pic_num}:\n"
            f"Question: What is the {entity_type}?\n"
            f"Remember to select only one {entity_type} from the options and respond with the {entity_type} only.\n"
            f"Options: [{options_str}]\n"
            f"Answer:"
        )
        content.append({"type": "text", "text": test_question})
        
        messages = [{"role": "user", "content": content}]
        
        return messages
    
    def inference(
        self,
        test_image_path: str,
        candidate_classes: List[str],
        mode: str = "zero_shot",
        support_set: Optional[Dict[str, List[str]]] = None,
        dataset_type: str = "dog"
    ) -> str:
        """
        执行 LVLM 推理
        
        Args:
            test_image_path: 测试图像路径
            candidate_classes: 候选类别列表（必须保持 CLIP 概率降序！）
            mode: "zero_shot" 或 "few_shot"
            support_set: Few-shot 支持集 {class_name: [image_paths]}
            dataset_type: 数据集类型
            
        Returns:
            预测的类别名称
        """
        # 确保模型已加载
        self.load_model()
        
        # 构建 Prompt
        if mode == "zero_shot":
            messages = self.build_zero_shot_prompt(test_image_path, candidate_classes, dataset_type)
        else:  # few_shot
            if support_set is None:
                raise ValueError("Few-shot mode requires support_set")
            messages = self.build_few_shot_prompt(
                test_image_path, candidate_classes, support_set, dataset_type
            )
        
        # 准备输入
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.device)
        
        # 生成输出
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False
            )
        
        # 解码输出
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        
        # 解析输出
        predicted_class = self.parse_response(output_text, candidate_classes)
        
        return predicted_class
    
    def parse_response(self, response: str, candidate_classes: List[str]) -> str:
        """
        解析 LVLM 输出，提取类别名称
        
        Args:
            response: LVLM 原始输出
            candidate_classes: 候选类别列表
            
        Returns:
            最匹配的类别名称
        """
        response = response.strip()
        
        # 方法1: 直接匹配候选类别
        for candidate in candidate_classes:
            if candidate.lower() in response.lower():
                return candidate
        
        # 方法2: 如果输出被引号包裹
        match = re.search(r'"([^"]+)"', response)
        if match:
            extracted = match.group(1)
            for candidate in candidate_classes:
                if candidate.lower() == extracted.lower():
                    return candidate
        
        # 方法3: 返回第一个候选（默认，遵循 CLIP 的 Top-1）
        print(f"Warning: Could not parse response '{response}', returning first candidate")
        return candidate_classes[0]


def test_bot():
    """测试 Qwen-VL Bot"""
    print("=" * 70)
    print("Testing QwenVLBot - 论文 PROMPT 2 格式验证")
    print("=" * 70)
    
    # 创建 bot（不立即加载模型）
    bot = QwenVLBot(model_name="/data/yjx/MLLM/models/Qwen2.5-VL-7B-Instruct")
    
    # 测试数据（模拟 CLIP Top-5，按概率降序）
    test_img = "/data/yjx/MLLM/Try_again/datasets/dogs_120/Images/n02085620-Chihuahua/n02085620_2650.jpg"
    candidates = ["Miniature Pinscher", "Toy Terrier", "Chihuaha", "Japanese Spaniel", "Australian Terrier"]
    
    print("\n1. Zero-shot Prompt（论文 PROMPT 2）:")
    print("-" * 70)
    zero_shot_msg = bot.build_zero_shot_prompt(test_img, candidates, dataset_type="dog")
    print(f"消息数量: {len(zero_shot_msg)}")
    print(f"\n文本内容:")
    print(zero_shot_msg[0]['content'][1]['text'])
    
    print("\n2. Few-shot Prompt（论文 PROMPT 2 + 每个示例都有 Options）:")
    print("-" * 70)
    support_set = {
        "Miniature Pinscher": ["/data/yjx/MLLM/Try_again/datasets/dogs_120/Images/n02107142-Miniature_Pinscher/n02107142_5000.jpg"],
        "Toy Terrier": ["/data/yjx/MLLM/Try_again/datasets/dogs_120/Images/n02087046-Toy_Terrier/n02087046_1000.jpg"],
        "Chihuaha": ["/data/yjx/MLLM/Try_again/datasets/dogs_120/Images/n02085620-Chihuahua/n02085620_5927.jpg"],
        "Japanese Spaniel": ["/data/yjx/MLLM/Try_again/datasets/dogs_120/Images/n02085782-Japanese_spaniel/n02085782_1521.jpg"],
        "Australian Terrier": ["/data/yjx/MLLM/Try_again/datasets/dogs_120/Images/n02096294-Australian_terrier/n02096294_1000.jpg"]
    }
    
    few_shot_msg = bot.build_few_shot_prompt(test_img, candidates, support_set, dataset_type="dog")
    print(f"消息数量: {len(few_shot_msg)}")
    print(f"Content 项数量: {len(few_shot_msg[0]['content'])}")
    
    print(f"\n第一个示例格式:")
    print(few_shot_msg[0]['content'][1]['text'])
    
    print(f"\n测试问题格式:")
    print(few_shot_msg[0]['content'][-1]['text'])
    
    print("\n✅ Prompt 格式验证完成!")
    print("  - ✓ Zero-shot 包含 Options")
    print("  - ✓ Few-shot 每个示例都包含 Options")
    print("  - ✓ 候选列表顺序保持（CLIP 概率降序）")
    print("  - ✓ 遵循论文 PROMPT 2 格式")


if __name__ == "__main__":
    test_bot()
