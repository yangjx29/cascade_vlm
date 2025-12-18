"""
Evaluation Script for CascadeVLM
评估 CascadeVLM 在不同 tau 阈值下的性能
"""

import argparse
import json
import os
from datetime import datetime
from tqdm import tqdm
from cascade_vlm import CascadeVLM
from dataset_loader import DatasetLoader
from config import CLIP_MODEL_PATH, QWEN_MODEL_PATH


def evaluate(
    dataset_name: str,
    tau: float,
    mode: str = "zero_shot",
    max_samples: int = None,
    test_folder: str = None
):
    """
    评估 CascadeVLM
    
    Args:
        dataset_name: 数据集名称
        tau: 熵阈值
        mode: "zero_shot" 或 "few_shot"
        max_samples: 最大测试样本数
        test_folder: 可选，自定义测试图片文件夹路径
    """
    print("=" * 80)
    print(f"Evaluating CascadeVLM on {dataset_name}")
    print(f"Tau: {tau}, Mode: {mode}, Max samples: {max_samples}")
    if test_folder:
        print(f"Test folder: {test_folder}")
    print("=" * 80)
    
    # 加载数据集
    loader = DatasetLoader(dataset_name, test_folder=test_folder)
    
    # 获取测试样本
    test_samples = loader.get_test_samples(max_samples=max_samples)
    
    # 初始化 CascadeVLM
    cascade = CascadeVLM(
        clip_model_path=CLIP_MODEL_PATH,
        qwen_model_path=QWEN_MODEL_PATH,
        class_names=loader.classes,
        top_k=5,
        tau=tau,
        mode=mode,
        dataset_type=dataset_name.replace('120', '').replace('37', '').replace('102', ''),  # dogs120 -> dog
        training_data_index=loader.training_data_index  # 传入训练数据索引
    )
    
    # 评估
    print(f"\nEvaluating on {len(test_samples)} samples...")
    results = []
    
    # 统计变量
    clip_correct = 0  # CLIP 直接预测正确的数量
    lvlm_correct = 0  # LVLM 预测正确的数量
    total_lvlm_calls = 0  # LVLM 调用次数
    
    # 新增：CLIP Top-1 的总体准确率（无论是否使用 LVLM）
    clip_top1_correct = 0
    
    # 熵值统计
    entropy_values = []
    
    for img_path, label_idx, true_class in tqdm(test_samples, desc="Processing"):
        try:
            result = cascade.predict(img_path)
            
            # 记录熵值
            entropy_values.append(result['entropy'])
            
            # 统计 CLIP Top-1 准确率
            clip_top1_class = result['top_k_candidates'][0]
            if clip_top1_class == true_class:
                clip_top1_correct += 1
            
            # 统计最终预测准确率
            is_correct = (result['prediction'] == true_class)
            
            if result['used_lvlm']:
                total_lvlm_calls += 1
                if is_correct:
                    lvlm_correct += 1
            else:
                if is_correct:
                    clip_correct += 1
            
            results.append({
                'image': os.path.basename(img_path),
                'true_class': true_class,
                'clip_top1': clip_top1_class,
                'clip_top1_correct': (clip_top1_class == true_class),
                'prediction': result['prediction'],
                'correct': is_correct,
                'used_lvlm': result['used_lvlm'],
                'entropy': result['entropy'],
                'top_k_candidates': result['top_k_candidates'],
                'top_k_probs': result.get('top_k_probs', [])
            })
        
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'image': os.path.basename(img_path),
                'true_class': true_class,
                'error': str(e)
            })
    
    # 计算指标
    total_samples = len([r for r in results if 'error' not in r])
    total_correct = clip_correct + lvlm_correct
    accuracy = total_correct / total_samples if total_samples > 0 else 0
    
    clip_only_decisions = total_samples - total_lvlm_calls
    lvlm_rate = total_lvlm_calls / total_samples if total_samples > 0 else 0
    
    # CLIP Top-1 准确率
    clip_top1_accuracy = clip_top1_correct / total_samples if total_samples > 0 else 0
    
    # 熵值统计
    import numpy as np
    entropy_mean = np.mean(entropy_values) if entropy_values else 0
    entropy_std = np.std(entropy_values) if entropy_values else 0
    entropy_min = np.min(entropy_values) if entropy_values else 0
    entropy_max = np.max(entropy_values) if entropy_values else 0
    
    # 打印结果
    print("\n" + "=" * 80)
    print("Evaluation Results")
    print("=" * 80)
    print(f"Total samples: {total_samples}")
    print(f"\n--- CLIP Performance ---")
    print(f"CLIP Top-1 Accuracy: {100*clip_top1_accuracy:.2f}% ({clip_top1_correct}/{total_samples})")
    print(f"CLIP-only decisions: {clip_only_decisions} ({100*(1-lvlm_rate):.2f}%)")
    print(f"  - CLIP-only correct: {clip_correct}")
    print(f"\n--- LVLM Performance ---")
    print(f"LVLM calls: {total_lvlm_calls} ({100*lvlm_rate:.2f}%)")
    print(f"  - LVLM correct: {lvlm_correct}")
    if total_lvlm_calls > 0:
        print(f"  - LVLM accuracy (when used): {100*lvlm_correct/total_lvlm_calls:.2f}%")
    print(f"\n--- Overall Performance ---")
    print(f"Overall Accuracy: {100*accuracy:.2f}% ({total_correct}/{total_samples})")
    print(f"\n--- Entropy Statistics ---")
    print(f"Entropy threshold (tau): {tau}")
    # print(f"Entropy mean: {entropy_mean:.4f}")
    # print(f"Entropy std: {entropy_std:.4f}")
    # print(f"Entropy range: [{entropy_min:.4f}, {entropy_max:.4f}]")
    print("=" * 80)
    
    # 保存结果
    os.makedirs(f"results/{dataset_name}", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = f"results/{dataset_name}/cascade_tau{tau}_{mode}_{timestamp}.json"
    
    with open(result_file, 'w') as f:
        json.dump({
            'config': {
                'dataset': dataset_name,
                'tau': tau,
                'mode': mode,
                'max_samples': max_samples,
                'test_folder': test_folder
            },
            'metrics': {
                'total_samples': total_samples,
                'overall_accuracy': accuracy,
                'clip_top1_accuracy': clip_top1_accuracy,
                'clip_top1_correct': clip_top1_correct,
                'clip_only_decisions': clip_only_decisions,
                'clip_only_correct': clip_correct,
                'lvlm_calls': total_lvlm_calls,
                'lvlm_rate': lvlm_rate,
                'lvlm_correct': lvlm_correct,
                'lvlm_accuracy_when_used': lvlm_correct/total_lvlm_calls if total_lvlm_calls > 0 else 0,
                'entropy_stats': {
                    'mean': float(entropy_mean),
                    'std': float(entropy_std),
                    'min': float(entropy_min),
                    'max': float(entropy_max)
                }
            },
            'results': results
        }, f, indent=2)
    
    print(f"\nResults saved to {result_file}")
    
    return accuracy, lvlm_rate, clip_top1_accuracy


def sweep_tau(
    dataset_name: str,
    tau_values: list = [0.1, 0.3, 0.5, 0.7, 0.9],
    mode: str = "zero_shot",
    max_samples: int = None,
    test_folder: str = None
):
    """
    扫描不同 tau 值的性能
    
    Args:
        dataset_name: 数据集名称
        tau_values: tau 值列表
        mode: "zero_shot" 或 "few_shot"
        max_samples: 最大测试样本数
        test_folder: 可选，自定义测试图片文件夹
    """
    print("=" * 80)
    print(f"Tau Sweeping on {dataset_name} ({mode} mode)")
    print(f"Tau values: {tau_values}")
    print("=" * 80)
    
    sweep_results = []
    
    for tau in tau_values:
        print(f"\n{'='*80}\nEvaluating tau={tau}\n{'='*80}")
        acc, lvlm_rate, clip_acc = evaluate(dataset_name, tau, mode, max_samples, test_folder)
        sweep_results.append({
            'tau': tau,
            'overall_accuracy': acc,
            'clip_top1_accuracy': clip_acc,
            'lvlm_rate': lvlm_rate
        })
    
    # 打印汇总
    print("\n" + "=" * 80)
    print("Tau Sweep Summary")
    print("=" * 80)
    print(f"{'Tau':<10} {'Overall Acc':<15} {'CLIP Top-1 Acc':<18} {'LVLM Rate':<15}")
    print("-" * 80)
    for r in sweep_results:
        print(f"{r['tau']:<10.2f} {100*r['overall_accuracy']:<15.2f}% {100*r['clip_top1_accuracy']:<18.2f}% {100*r['lvlm_rate']:<15.2f}%")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CascadeVLM")
    parser.add_argument("--dataset", type=str, default="dogs120", 
                        help="Dataset name (dogs120/pet37/flowers102)")
    parser.add_argument("--tau", type=float, default=0.5,
                        help="Entropy threshold")
    parser.add_argument("--mode", type=str, default="zero_shot",
                        choices=["zero_shot", "few_shot"],
                        help="Evaluation mode")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of test samples")
    parser.add_argument("--test_folder", type=str, default=None,
                        help="Custom test folder path (e.g., /path/to/images_discovery_all_1)")
    parser.add_argument("--sweep", action="store_true",
                        help="Sweep over multiple tau values")
    
    args = parser.parse_args()
    
    if args.sweep:
        sweep_tau(
            dataset_name=args.dataset,
            mode=args.mode,
            max_samples=args.max_samples,
            test_folder=args.test_folder
        )
    else:
        evaluate(
            dataset_name=args.dataset,
            tau=args.tau,
            mode=args.mode,
            max_samples=args.max_samples,
            test_folder=args.test_folder
        )
