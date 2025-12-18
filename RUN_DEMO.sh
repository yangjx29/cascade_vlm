#!/bin/bash

echo "=========================================="
echo "CascadeVLM 快速测试脚本"
echo "=========================================="

# 设置参数
DATASET="dogs120"
MAX_SAMPLES=4

echo ""
echo "测试配置:"
echo "  数据集: $DATASET"
echo "  样本数: $MAX_SAMPLES"
echo ""

# 测试 1: Zero-shot (tau=0.5)
echo "测试 1: Zero-shot 模式"
CUDA_VISIBLE_DEVICES=2 python evaluate.py \
    --dataset dogs120 \
    --tau 1 \
    --mode zero_shot \
    --test_folder /data/yjx/MLLM/Try_again/datasets/dogs_120/images_discovery_all_1

echo ""
echo "测试 2: Few-shot 模式"

CUDA_VISIBLE_DEVICES=2 python evaluate.py \
    --dataset dogs120 \
    --tau 1 \
    --mode few_shot \
    --test_folder /data/yjx/MLLM/Try_again/datasets/dogs_120/images_discovery_all_1

