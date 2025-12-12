# src/data.py
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from .config import Config

def get_dataloaders(augment=True):
    """
    构建数据加载器
    :param augment: Boolean, 是否使用数据增强
    """
    # 归一化
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))

    if augment:
        # 开启数据增强：随机裁剪 + 翻转
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        # 关闭数据增强：仅转为 Tensor + 归一化
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])

    # 测试集不需要数据增强
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        normalize,
    ])

    # 加载数据集
    train_dataset = datasets.CIFAR10(
        root=Config.DATA_PATH, 
        train=True, 
        download=True, 
        transform=train_transform
    )
    
    test_dataset = datasets.CIFAR10(
        root=Config.DATA_PATH, 
        train=False, 
        download=True, 
        transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=Config.NUM_WORKERS
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=Config.NUM_WORKERS
    )

    return train_loader, test_loader, train_dataset.classes