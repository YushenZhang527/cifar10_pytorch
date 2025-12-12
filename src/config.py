# src/config.py
import torch

class Config:
    # 路径配置
    DATA_PATH = './data'
    SAVE_DIR = './results'
    MODEL_NAME = 'resnet_cifar10.pth'
    
    # 硬件配置
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 2
    
    # 训练参数
    BATCH_SIZE = 128
    EPOCHS = 20
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    
    # 数据集参数
    NUM_CLASSES = 10
    IMAGE_SIZE = 32  # CIFAR-10 默认尺寸