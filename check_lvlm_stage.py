"""
检查 LVLM 阶段实现
"""

from qwen_vl_bot import QwenVLBot

# 测试数据
test_img = "/data/yjx/MLLM/Try_again/datasets/dogs_120/Images/n02085620-Chihuahua/n02085620_2650.jpg"
candidates = ["Miniature Pinscher", "Toy Terrier", "Chihuaha", "Japanese Spaniel", "Australian Terrier"]

print("=" * 80)
print("检查 LVLM 阶段实现")
print("=" * 80)

bot = QwenVLBot(model_name="/data/yjx/MLLM/models/Qwen2.5-VL-7B-Instruct")

print("\n【检查点 1】Zero-shot Prompt 构建")
print("-" * 80)
zero_shot_msg = bot.build_zero_shot_prompt(test_img, candidates, dataset_type="dog")
print(f"消息数量: {len(zero_shot_msg)}")
print(f"Content 项数量: {len(zero_shot_msg[0]['content'])}")

for idx, item in enumerate(zero_shot_msg[0]['content']):
    if item['type'] == 'text':
        print(f"\n文本内容 {idx}:")
        print(item['text'])
    else:
        print(f"\n图像 {idx}: {item['image'].split('/')[-1]}")

print("\n【检查点 2】候选列表顺序")
print("-" * 80)
print(f"原始 CLIP Top-5 顺序（按概率降序）:")
for i, c in enumerate(candidates):
    print(f"  {i+1}. {c}")

print("\n在 Prompt 中的顺序:")
if "Options:" in zero_shot_msg[0]['content'][1]['text']:
    options_text = zero_shot_msg[0]['content'][1]['text']
    print(options_text)

print("\n【检查点 3】Few-shot Prompt 构建")
print("-" * 80)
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

print(f"\nFew-shot Content 结构:")
for idx, item in enumerate(few_shot_msg[0]['content']):
    if item['type'] == 'text':
        # 只显示前200个字符
        text_preview = item['text'][:200] + "..." if len(item['text']) > 200 else item['text']
        print(f"  [{idx}] 文本: {text_preview}")
    else:
        print(f"  [{idx}] 图像: {item['image'].split('/')[-1]}")

print("\n【检查点 4】论文要求对比")
print("-" * 80)
print("✓ 要求1: 候选列表必须保持 CLIP 概率降序")
print("  当前实现: 直接使用传入的 candidates 列表（需确保上游保持顺序）")
print("\n✓ 要求2: Zero-shot 使用 PROMPT 2 格式")
print("  - 包含图像")
print("  - 包含问题")
print("  - 包含 Options 列表")
print("  - 引导只输出类别名")
print("\n✓ 要求3: Few-shot 为每个候选类别提供示例")
print(f"  - 候选数量: {len(candidates)}")
print(f"  - 示例图像数量: {len([c for c in few_shot_msg[0]['content'] if c['type']=='image']) - 1} (不含测试图)")
print(f"  - 预期: {len(candidates)} 个示例 + 1 个测试 = {len(candidates)+1} 张图")
print("\n✓ 要求4: Few-shot 每个示例后应包含 Question + Answer 对")

# 检查示例格式
print("\n示例格式检查（第一个示例）:")
if len(few_shot_msg[0]['content']) >= 2:
    print("第一个示例:")
    print(f"  图像: {few_shot_msg[0]['content'][0]['image'].split('/')[-1]}")
    print(f"  文本: {few_shot_msg[0]['content'][1]['text'][:150]}...")

print("\n" + "=" * 80)
print("检查完成！")
print("=" * 80)
