# -*- coding: utf-8 -*-
"""
蔬菜害虫识别 —— MobileNetV2 迁移学习训练脚本
================================================
数据：pest_dataset/{train,val,test}/9 类（8 类蔬菜害虫 + 1 类非害虫，每类一个文件夹）
输出：
  - pest_model.pt       训练好的模型
  - class_names.json    类别名（英文文件夹名）
  - 终端打印：测试准确率、混淆矩阵、每类 precision/recall

用法：在命令行运行  .venv/Scripts/python.exe train.py
"""
import os
import sys
import json
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==================== 配置（想调参数就改这里）====================
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR      = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "pest_dataset")   # 数据集路径（命令行第1参数）
BATCH_SIZE    = 32        # 每批图片数
IMG_SIZE      = 224       # 输入图片尺寸（MobileNetV2 标准）
LR_HEAD       = 0.001     # 阶段1：分类头学习率
LR_FT         = 0.0001    # 阶段2：微调学习率（更小，避免破坏预训练权重）
EPOCHS_HEAD   = 8         # 阶段1 训练轮数（只训分类头）
EPOCHS_FT     = 5         # 阶段2 训练轮数（微调全模型）
# 类别数自动检测（见下方模型定义处的 len(class_names)）
SAVE_PATH     = sys.argv[2] if len(sys.argv) > 2 else os.path.join(BASE, "pest_model.pt")
# ================================================================

# 固定随机种子，保证结果可复现（答辩时能复现同样结果）
torch.manual_seed(42)

# 自动选择设备：有 GPU 用 GPU，没有就用 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
if device.type == "cuda":
    print(f"显卡: {torch.cuda.get_device_name(0)}")

# ==================== 数据增强与加载 ====================
# 训练集：做数据增强（翻转、旋转、亮度微调），让模型更"见多识广"
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # ImageNet 标准
])
# 验证/测试集：只做缩放+裁剪，不做增强（保证公平评估）
eval_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_transforms)
val_ds   = datasets.ImageFolder(os.path.join(DATA_DIR, "val"),   transform=eval_transforms)
test_ds  = datasets.ImageFolder(os.path.join(DATA_DIR, "test"),  transform=eval_transforms)

class_names = train_ds.classes   # 自动按文件夹名排序
print(f"\n类别（{len(class_names)} 个）: {class_names}")

# ==================== 类别平衡（加权采样）====================
# 蚜虫有 4000+ 张、菜粉蝶只有 400+ 张，直接训练模型会"偏爱"蚜虫。
# 用 WeightedRandomSampler：每类被抽到的概率按图片数取反，少数类会被多抽，达到平衡。
train_targets = [label for _, label in train_ds.samples]
class_counts  = Counter(train_targets)
print("\n训练集每类图片数:")
for i, name in enumerate(class_names):
    print(f"  {name:22} {class_counts[i]:>6} 张")
weights = [1.0 / class_counts[t] for t in train_targets]
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

# num_workers=0 是为了 Windows 下不报多进程错误（简单安全）；数据量不大够用了
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ==================== 模型（MobileNetV2 迁移学习）====================
# 用 ImageNet 预训练权重，把最后一层换成 9 类（8 类蔬菜害虫 + 1 类非害虫）分类层
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
model = model.to(device)

# 阶段1：冻结骨干（features），只训练分类头（classifier）
for param in model.features.parameters():
    param.requires_grad = False

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=LR_HEAD)

# ==================== 训练 / 评估函数 ====================
def train_one_epoch(loader, model, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total

@torch.no_grad()
def evaluate(loader, model):
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return correct / total

# ==================== 阶段1：只训练分类头 ====================
print("\n=== 阶段1：训练分类头（骨干冻结）===")
for epoch in range(EPOCHS_HEAD):
    loss, acc = train_one_epoch(train_loader, model, criterion, optimizer)
    val_acc = evaluate(val_loader, model)
    print(f"Epoch {epoch+1:>2}/{EPOCHS_HEAD} | loss {loss:.4f} | 训练acc {acc:.4f} | 验证acc {val_acc:.4f}")

# ==================== 阶段2：微调全模型 ====================
print("\n=== 阶段2：微调全模型（更小学习率）===")
for param in model.features.parameters():
    param.requires_grad = True
optimizer = optim.Adam(model.parameters(), lr=LR_FT)

for epoch in range(EPOCHS_FT):
    loss, acc = train_one_epoch(train_loader, model, criterion, optimizer)
    val_acc = evaluate(val_loader, model)
    print(f"Epoch {epoch+1:>2}/{EPOCHS_FT} | loss {loss:.4f} | 训练acc {acc:.4f} | 验证acc {val_acc:.4f}")

# ==================== 最终测试集评估 ====================
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        all_preds.extend(outputs.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())

test_acc = accuracy_score(all_labels, all_preds)
print(f"\n================ 测试集准确率: {test_acc:.4f} ================")

# 混淆矩阵（行=真实类别，列=预测类别）
cm = confusion_matrix(all_labels, all_preds)
print("\n混淆矩阵（行=真实, 列=预测）:")
header = "          " + "".join(f"{name[:7]:>9}" for name in class_names)
print(header)
for i, row in enumerate(cm):
    print(f"{class_names[i][:7]:>9} " + "".join(f"{v:>9}" for v in row))

# 每类 precision / recall / f1
print("\n每类报告:")
print(classification_report(all_labels, all_preds, target_names=class_names, digits=3))

# ==================== 保存模型 ====================
torch.save({"model_state": model.state_dict(), "class_names": class_names}, SAVE_PATH)
print(f"\n模型已保存: {SAVE_PATH}")

with open(os.path.join(BASE, "class_names.json"), "w", encoding="utf-8") as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)
print("类别名已保存: class_names.json")
print("\n训练完成！")
