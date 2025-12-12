# main.py
import torch
import torch.nn as nn
import torch.optim as optim
import os
import copy
from tqdm import tqdm

from src.config import Config
from src.data import get_dataloaders
from src.model import ResNet18
from src.utils import plot_comparison, evaluate_and_save

def run_epoch(model, loader, criterion, optimizer, device, is_train=True, epoch_idx=0):
    if is_train:
        model.train()
        desc_str = f"Epoch {epoch_idx+1}/{Config.EPOCHS} [Train]"
    else:
        model.eval()
        desc_str = f"Epoch {epoch_idx+1}/{Config.EPOCHS} [Eval ]"
        
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(loader, desc=desc_str, leave=False, unit="batch", mininterval=0.5, ascii=True)
    
    with torch.set_grad_enabled(is_train):
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            if is_train:
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if not is_train:
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
            current_loss = running_loss / (pbar.n + 1)
            current_acc = correct / total
            
            pbar.set_postfix({'loss': f'{current_loss:.4f}', 'acc': f'{current_acc:.4f}'})

    epoch_loss = running_loss / len(loader)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc, all_labels, all_preds

def run_experiment(augment_flag, experiment_name):
    print(f">>> Running: {experiment_name}...")
    
    train_loader, test_loader, class_names = get_dataloaders(augment=augment_flag)
    model = ResNet18(num_classes=Config.NUM_CLASSES).to(Config.DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(Config.EPOCHS):
        t_loss, t_acc, _, _ = run_epoch(model, train_loader, criterion, optimizer, Config.DEVICE, is_train=True, epoch_idx=epoch)
        v_loss, v_acc, _, _ = run_epoch(model, test_loader, criterion, optimizer, Config.DEVICE, is_train=False, epoch_idx=epoch)
        
        scheduler.step()
        
        history['train_loss'].append(t_loss)
        history['train_acc'].append(t_acc)
        history['val_loss'].append(v_loss)
        history['val_acc'].append(v_acc)
        
        if v_acc > best_acc:
            best_acc = v_acc
            best_model_wts = copy.deepcopy(model.state_dict())

    # 保存模型
    save_path = os.path.join(Config.SAVE_DIR, f"{Config.MODEL_NAME.replace('.pth', '')}_{experiment_name}.pth")
    torch.save(best_model_wts, save_path)
    
    # 最终评估
    model.load_state_dict(best_model_wts)
    _, _, y_true, y_pred = run_epoch(model, test_loader, criterion, optimizer, Config.DEVICE, is_train=False, epoch_idx=Config.EPOCHS-1)
    
    evaluate_and_save(y_true, y_pred, class_names, Config.SAVE_DIR, prefix=experiment_name)
    
    return history

def main():
    if not os.path.exists(Config.SAVE_DIR):
        os.makedirs(Config.SAVE_DIR)
        
    print(f"Device: {Config.DEVICE}")
    print("Starting experiments. Please wait...")
    
    # 实验 1
    history_no_aug = run_experiment(augment_flag=False, experiment_name="No_Augmentation")
    
    # 实验 2
    history_with_aug = run_experiment(augment_flag=True, experiment_name="With_Augmentation")
    
    # 生成对比图
    print("Generating charts...")
    plot_path = os.path.join(Config.SAVE_DIR, "comparison_result.png")
    plot_comparison(history_no_aug, history_with_aug, plot_path)
    
    print(f"\nAll Done! Results saved in '{Config.SAVE_DIR}'")

if __name__ == '__main__':
    main()