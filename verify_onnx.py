# -*- coding: utf-8 -*-
"""
验证导出的 ONNX 模型（pest_model.onnx）能正常工作
====================================================
用 onnxruntime 加载 .onnx，在测试集上随机抽 100 张图跑一遍，
打印识别准确率 + 前 5 个例子，确认转换没出错、结果和训练时一致。

用法：.venv/Scripts/python.exe verify_onnx.py
依赖：pip install onnxruntime
"""
import os
import json
import random
import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

BASE = os.path.dirname(os.path.abspath(__file__))
ONNX_PATH    = os.path.join(BASE, "pest_model.onnx")
DATA_DIR     = os.path.join(BASE, "pest_dataset")
CLASS_NAMES  = json.load(open(os.path.join(BASE, "class_names.json"), encoding="utf-8"))

# 预处理（必须和训练时完全一致）
tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# 加载 ONNX 模型（先用 CPU，验证够用）
sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name
print(f"ONNX 输入形状: {sess.get_inputs()[0].shape}")
print(f"输出形状: {sess.get_outputs()[0].shape}")

# 收集所有测试图片路径 + 真实标签
test_dir = os.path.join(DATA_DIR, "test")
all_images = []
for cls in os.listdir(test_dir):
    cls_dir = os.path.join(test_dir, cls)
    for f in os.listdir(cls_dir):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            all_images.append((os.path.join(cls_dir, f), cls))

random.seed(42)
random.shuffle(all_images)
sample = all_images[:100]   # 随机抽 100 张

correct = 0
print(f"\n用 {len(sample)} 张随机测试图验证...\n")
for idx, (img_path, true_label) in enumerate(sample):
    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0).numpy()               # 加 batch 维，转 numpy
    logits = sess.run(None, {input_name: x})[0][0] # 推理得到 logits
    probs = np.exp(logits) / np.exp(logits).sum()  # softmax 转成概率
    pred_idx = int(probs.argmax())
    pred_label = CLASS_NAMES[pred_idx]
    if pred_label == true_label:
        correct += 1
    if idx < 5:   # 只打印前 5 个例子
        mark = "✓" if pred_label == true_label else "✗"
        print(f"  {mark} 真实 {true_label:20} -> 预测 {pred_label:20} 置信度 {probs[pred_idx]:.3f}")

print(f"\n✅ ONNX 模型验证完成：100 张图正确 {correct} 张，准确率 {correct/len(sample):.3f}")
print("（这个数字应该和训练时的测试准确率 0.797 差不多，说明转换成功）")
