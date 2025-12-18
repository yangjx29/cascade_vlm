"""
CascadeVLM Configuration
配置文件：包含模型路径、数据集路径等配置
"""

# 模型路径配置
CLIP_MODEL_PATH = "/home/Dataset/Models/Clip/clip-vit-base-patch32"
QWEN_MODEL_PATH = "/data/yjx/MLLM/models/Qwen2.5-VL-7B-Instruct"
QWEN_MODEL_TAG = "Qwen2.5-VL-7B"

# 数据集路径配置（使用 Try_again/datasets 下的真实路径）
DATASET_PATHS = {
    "dogs120": "/data/yjx/MLLM/Try_again/datasets/dogs_120",
    "pet37": "/data/yjx/MLLM/Try_again/datasets/pet_37",
    "flowers102": "/data/yjx/MLLM/Try_again/datasets/flowers_102",
    "cars": "/home/miu/GoldsGym/global_datasets/car_196",  # 如果有的话
    "cub200": "/home/miu/GoldsGym/global_datasets/CUB_200_2011/CUB_200_2011",  # 如果有的话
    "aircraft": "/home/miu/GoldsGym/global_datasets/fgvc-aircraft-2013b",  # 如果有的话
}

# CascadeVLM 超参数
CASCADE_CONFIG = {
    "dogs120": {
        "top_k": 5,  # 狗的品种较多，使用 Top-5
        "tau_range": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25],  # 熵阈值范围
        "prompt_template": "dog",
    },
    "pet37": {
        "top_k": 3,  # 宠物类别较少，使用 Top-3
        "tau_range": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25],
        "prompt_template": "pet",
    },
    "flowers102": {
        "top_k": 3,  # 论文推荐 Top-3
        "tau_range": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25],  # 熵阈值范围
        "prompt_template": "flower",
    },
    "cars": {
        "top_k": 10,  # 论文推荐 Top-10
        "tau_range": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25],
        "prompt_template": "car",
    },
    "aircraft": {
        "top_k": 10,  # 论文推荐 Top-10
        "tau_range": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25],
        "prompt_template": "aircraft",
    },
    "cub200": {
        "top_k": 5,
        "tau_range": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25],
        "prompt_template": "bird",
    },
}

# Prompt 模板（论文 Appendix A 中的 PROMPT 2）
PROMPT_TEMPLATES = {
    "dog": {
        "clip_template": "This is a picture of {}, a type of dog",
        "zero_shot": """Picture 1: <img>{image_placeholder}</img>
Question: What is the dog breed?
Remember select only one dog breed from the options and response with the dog breed only.
Options: {options}""",
        "few_shot": """{examples}
Picture: <img>{test_image}</img>
Question: Choose the most suitable dog breed corresponding to the image content from the option list.
Options: {options}
Answer:""",
    },
    "pet": {
        "clip_template": "This is a picture of {}, a type of pet",
        "zero_shot": """Picture 1: <img>{image_placeholder}</img>
Question: What is the pet breed?
Remember select only one pet breed from the options and response with the pet breed only.
Options: {options}""",
        "few_shot": """{examples}
Picture: <img>{test_image}</img>
Question: Choose the most suitable pet breed corresponding to the image content from the option list.
Options: {options}
Answer:""",
    },
    "flower": {
        "clip_template": "This is a picture of {}, a type of flower",
        "zero_shot": """Picture 1: <img>{image_placeholder}</img>
Question: What is the flower name?
Remember select only one flower name from the options and response with the flower name only.
Options: {options}""",
        "few_shot": """{examples}
Picture: <img>{test_image}</img>
Question: Choose the most suitable flower name corresponding to the image content from the option list.
Options: {options}
Answer:""",
    },
    "car": {
        "clip_template": "This is a picture of {}, a type of car",
        "zero_shot": """Picture 1: <img>{image_placeholder}</img>
Question: What is the car model?
Remember select only one car model from the options and response with the car model only.
Options: {options}""",
        "few_shot": """{examples}
Picture: <img>{test_image}</img>
Question: Choose the most suitable car model corresponding to the image content from the option list.
Options: {options}
Answer:""",
    },
    "aircraft": {
        "clip_template": "This is a picture of {}, a type of aircraft",
        "zero_shot": """Picture 1: <img>{image_placeholder}</img>
Question: What is the aircraft model?
Remember select only one aircraft model from the options and response with the aircraft model only.
Options: {options}""",
        "few_shot": """{examples}
Picture: <img>{test_image}</img>
Question: Choose the most suitable aircraft model corresponding to the image content from the option list.
Options: {options}
Answer:""",
    },
    "bird": {
        "clip_template": "This is a picture of {}, a type of bird",
        "zero_shot": """Picture 1: <img>{image_placeholder}</img>
Question: What is the bird species?
Remember select only one bird species from the options and response with the bird species only.
Options: {options}""",
        "few_shot": """{examples}
Picture: <img>{test_image}</img>
Question: Choose the most suitable bird species corresponding to the image content from the option list.
Options: {options}
Answer:""",
    },
}

# 设备配置
DEVICE = "cuda"
