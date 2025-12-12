# CIFAR-10 Image Classification with ResNet-18

## 📖 项目简介

本项目是《人工智能中的数据科学理论与实践》课程考核任务三的实现代码。

项目旨在构建一个基于 **PyTorch** 框架的深度学习模型（**ResNet-18**），对 **CIFAR-10** 真实数据集进行图像分类。核心目标是通过对比实验，分析**数据科学方法（特别是数据增强技术）**对模型性能（准确率、泛化能力）的具体影响。

### 主要特性
*   **模型架构**：使用经典的 ResNet-18 残差网络。
*   **对比实验**：自动运行两组实验（无数据增强 vs 有数据增强）。
*   **数据增强**：实现了随机裁剪（Random Crop）和随机水平翻转（Random Horizontal Flip）。
*   **可视化展示**：
    *   训练过程中的 Loss 和 Accuracy 曲线对比图。
    *   混淆矩阵（Confusion Matrix）热力图。
    *   详细分类报告（Precision, Recall, F1-Score）热力图。

## 📂 目录结构

```text
project_root/
│
├── main.py              # 主程序入口，负责调度实验流程
├── requirements.txt     # 项目依赖库列表
├── src/                 # 源代码目录
│   ├── __init__.py
│   ├── config.py        # 超参数与路径配置
│   ├── data.py          # 数据加载、预处理与增强
│   ├── model.py         # ResNet-18 模型定义
│   └── utils.py         # 绘图与评估指标计算工具
└── results/             # (自动生成) 存放模型权重、图表和CSV报告
```

## ⚙️ 环境配置与安装

本项目建议使用 Conda 进行环境管理。请按照以下步骤配置环境：

### 1. 创建虚拟环境
创建一个名为 `cifar10` 的环境，并指定 Python 版本为 3.9：
```bash
conda create -n cifar10 python=3.9
```

### 2. 激活环境
激活刚刚创建的虚拟环境：
```bash
conda activate cifar10
```

### 3. 安装依赖
确保目录下有 `requirements.txt` 文件，运行以下命令安装所需库：
```bash
pip install -r requirements.txt
```

## 🚀 运行项目

环境配置完成后，直接运行主程序即可启动实验：

```bash
python main.py
```

### 运行流程
程序启动后将自动执行以下步骤：
1.  **下载数据**：自动检测并下载 CIFAR-10 数据集（如已下载则跳过）。
2.  **实验一（Baseline）**：在**不使用**数据增强的情况下训练 ResNet-18（20 Epochs）。
3.  **实验二（Augmented）**：在**使用**数据增强（裁剪+翻转）的情况下训练 ResNet-18（20 Epochs）。
4.  **评估与绘图**：训练结束后，自动在测试集上评估最佳模型，并生成对比图表。

## 📊 实验结果

运行结束后，所有结果将保存在 `results/` 文件夹中，包含：

*   **comparison_result.png**: 训练集与验证集的 Loss/Accuracy 对比曲线。
*   **With_Augmentation_confusion_matrix.png**: 最佳模型的混淆矩阵热力图。
*   **With_Augmentation_report_heatmap.png**: 各类别的详细指标（F1-Score等）可视化。
*   **With_Augmentation_report.csv**: 详细指标的原始数据文件。
*   **\*.pth**: 训练好的模型权重文件。

---
**注意**：训练过程可能需要一定时间，具体取决于您的 GPU 性能。在 RTX 4060 上，整个流程大约需要 10 分钟。