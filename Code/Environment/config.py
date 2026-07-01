# config.py
import torch

class Config:
    # 环境配置
    ENV_LEVEL = 1  # 训练关卡
    MAX_STEPS = 500  # 每回合最大步数
    TOTAL_TIMESTEPS = 100000  # 总训练步数

    # PPO 超参数
    GAMMA = 0.992  # 折扣因子
    GAE_LAMBDA = 0.95  # GAE 参数
    CLIP_RATIO = 0.2  # PPO clip 范围
    ENTROPY_COEF = 0.1  # 熵系数（鼓励探索）
    ENTROPY_DECAY = 0.99995  # 熵系数衰减率
    MIN_ENTROPY_COEF = 0.001  # 最小熵系数

    # 网络配置
    HIDDEN_DIM = 256  # 隐藏层维度
    OBS_DIM = 88  # 观测维度 (88,)
    ACTION_DIM = 4  # 动作数量

    # 训练配置
    LR = 2e-4  # 学习率
    BATCH_SIZE = 128  # 小批量大小
    EPOCHS = 10  # 每次更新迭代次数
    UPDATE_STEPS = 500  # 每次更新收集的步数
    MAX_GRAD_NORM = 0.5  # 梯度裁剪

    # 探索策略
    EXPLORATION_DECAY = 0.999  # 随机探索衰减率
    MIN_EXPLORATION = 0.2  # 最小随机概率

    # 设备
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 保存配置
    SAVE_INTERVAL = 10000  # 模型保存间隔
    MODEL_PATH = "models/ppo_cliff.pth"