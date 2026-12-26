# -*- coding: utf-8 -*-
"""
把训练好的 PyTorch 模型（pest_model.pt）导出成 ONNX 格式（pest_model.onnx）
====================================================================
为什么：PyTorch 的 .pt 格式只有 PyTorch 能读；浏览器里的推理引擎
        onnxruntime-web 只认 .onnx 通用格式。这一步就是"翻译"。

用法：.venv/Scripts/python.exe export_onnx.py
依赖：需要先装 onnx 包（pip install onnx）
"""
import os
import torch
from torchvision import models

BASE = os.path.dirname(os.path.abspath(__file__))
SAVE_PATH = os.path.join(BASE, "pest_model.pt")
ONNX_PATH = os.path.join(BASE, "pest_model.onnx")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========== 第 1 步：加载训练好的模型 ==========
# 重建和训练时一样的 MobileNetV2 结构，再加载我们训练好的权重
ckpt = torch.load(SAVE_PATH, map_location=device)
class_names = ckpt["class_names"]
print("类别:", class_names)

model = models.mobilenet_v2(weights=None)                                  # 空模型（不加载预训练）
model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(class_names))  # 换成对应类别数的分类层
model.load_state_dict(ckpt["model_state"])                                 # 加载训练好的权重
model = model.to(device).eval()                                            # 切到推理模式

# ========== 第 2 步：准备一个"假输入"，告诉 ONNX 输入长什么样 ==========
# 输入形状 = (1, 3, 224, 224)：1 张图、RGB 3 通道、224×224 像素
dummy_input = torch.randn(1, 3, 224, 224).to(device)

# ========== 第 3 步：导出 ONNX ==========
torch.onnx.export(
    model,                      # 要导出的模型
    dummy_input,                # 示例输入（决定输入形状）
    ONNX_PATH,                  # 输出文件路径
    input_names=["input"],      # 输入张量名字（网页里推理时要用）
    output_names=["output"],    # 输出张量名字
    opset_version=17,           # ONNX 操作集版本（17 兼容性好）
    dynamic_axes=None,          # 固定 batch=1（推理一次一张图，最简单）
)

print(f"\n✅ ONNX 模型已导出: {ONNX_PATH}")
print("下一步：用 onnxruntime 验证这个 .onnx 能正常出结果，再放进网页 App")
