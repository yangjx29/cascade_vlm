"""
Step 2: Entropy Gatekeeper - 熵计算与阈值判断
根据 CascadeVLM 论文实现熵阈值判断
"""

import numpy as np


class EntropyGatekeeper:
    """
    Entropy-based gatekeeper for cascade decision
    
    核心功能：
    1. 计算概率分布的信息熵 H(x)
    2. 与阈值 tau 比较，决定是否调用 LVLM
    """
    
    def __init__(self, tau: float = 0.5):
        """
        初始化 Gatekeeper
        
        Args:
            tau: 熵阈值
                - H(x) <= tau: CLIP 很确定，直接返回 Top-1
                - H(x) > tau: CLIP 不确定，级联到 LVLM
        """
        self.tau = tau
    
    def compute_entropy(self, probs: np.ndarray) -> float:
        """
        计算概率分布的信息熵
        
        公式: H(x) = -Σ P(c|x) * log(P(c|x))
        
        Args:
            probs: 概率分布数组 (可以是完整的或 Top-K 的)
            
        Returns:
            entropy: 熵值
        """
        # 避免 log(0)
        probs = probs + 1e-10
        # 归一化（确保和为1）
        probs = probs / np.sum(probs)
        # 计算熵
        entropy = -np.sum(probs * np.log(probs))
        return float(entropy)
    
    def should_cascade(self, probs: np.ndarray) -> bool:
        """
        判断是否需要级联到 LVLM
        
        Args:
            probs: 概率分布
            
        Returns:
            bool: True 表示需要调用 LVLM, False 表示直接返回 CLIP Top-1
        """
        entropy = self.compute_entropy(probs)
        # 熵值高于阈值时，调用 LVLM
        return entropy > self.tau
    
    def set_threshold(self, tau: float):
        """更新阈值"""
        self.tau = tau


def test_gatekeeper():
    """测试熵计算和阈值判断"""
    print("=" * 70)
    print("Testing Entropy Gatekeeper")
    print("=" * 70)
    
    gatekeeper = EntropyGatekeeper(tau=0.5)
    
    # 测试1: 高置信度（低熵）
    print("\nTest 1: High Confidence (Peaky Distribution)")
    print("-" * 70)
    high_conf_probs = np.array([0.9, 0.05, 0.03, 0.01, 0.01])
    entropy1 = gatekeeper.compute_entropy(high_conf_probs)
    cascade1 = gatekeeper.should_cascade(high_conf_probs)
    print(f"Probs: {high_conf_probs}")
    print(f"Entropy: {entropy1:.4f}")
    print(f"Tau: {gatekeeper.tau}")
    print(f"Should cascade: {cascade1} (Expected: False)")
    
    # 测试2: 低置信度（高熵）
    print("\nTest 2: Low Confidence (Flat Distribution)")
    print("-" * 70)
    low_conf_probs = np.array([0.25, 0.24, 0.23, 0.15, 0.13])
    entropy2 = gatekeeper.compute_entropy(low_conf_probs)
    cascade2 = gatekeeper.should_cascade(low_conf_probs)
    print(f"Probs: {low_conf_probs}")
    print(f"Entropy: {entropy2:.4f}")
    print(f"Tau: {gatekeeper.tau}")
    print(f"Should cascade: {cascade2} (Expected: True)")
    
    # 测试3: 边界情况
    print("\nTest 3: Boundary Case (Entropy ≈ Tau)")
    print("-" * 70)
    # 构造熵值接近 0.5 的分布
    boundary_probs = np.array([0.60, 0.20, 0.10, 0.06, 0.04])
    entropy3 = gatekeeper.compute_entropy(boundary_probs)
    cascade3 = gatekeeper.should_cascade(boundary_probs)
    print(f"Probs: {boundary_probs}")
    print(f"Entropy: {entropy3:.4f}")
    print(f"Tau: {gatekeeper.tau}")
    print(f"Should cascade: {cascade3}")
    
    print("\n" + "=" * 70)
    print("✅ Gatekeeper test completed!")


if __name__ == "__main__":
    test_gatekeeper()
