# 虫害识别（蔬菜 / 水稻 / 水果害虫识别）

一个面向田间场景的害虫识别 App：拍一张照片，即可识别害虫种类，并给出分级防治建议（🟢不用药 / 🟡低毒药 / 🔴需谨慎）。

## 功能特点

- 🖼️ **图片识别**：用 MobileNetV2 迁移学习训练，模型导出成 ONNX，在浏览器本地推理（onnxruntime-web），不联网也能识别。
- 🌾 **三类作物**：蔬菜、水稻、水果，各自一个专用模型。
- 🤖 **AI 防治建议**：接入通义千问（Qwen）大模型，识别后自动生成详细的防治方案。
- 📱 **跨平台**：网页版开箱即用；另可打包成安卓 App（Capacitor）。

## 技术栈

- **训练**：PyTorch + MobileNetV2（迁移学习）
- **推理**：ONNX Runtime Web（WebAssembly，浏览器端运行）
- **后端**：Python 标准库 http.server，代理大模型 API
- **移动端**：Capacitor（安卓）

## 目录结构

```
青科赛/
├── train.py             # 训练脚本（PyTorch）
├── export_onnx.py       # 把 .pt 模型导出成 .onnx
├── verify_onnx.py       # 校验 ONNX 模型
├── server.py            # 本地服务：托管网页 + 代理通义千问 API
├── 启动网页版.bat        # 一键启动（双击即可）
├── app/                 # 网页版本体（HTML/JS/CSS + ONNX 模型 + wasm 运行时）
│   ├── index.html
│   ├── app.js
│   ├── labels.js        # 类别中文名 + 分级防治建议
│   └── model/           # 各作物的 .onnx 模型
├── *.pt / *.onnx        # 训练好的模型文件
└── capacitor/           # 安卓打包配置（构建产物不入库）
```

> 训练图片数据集（`pest_dataset/`、`pest_fruit/`、`pest_rice/`）体积约 2 GB，**保留在本地、不上传 GitHub**，详见下方「数据集说明」。

## 快速开始（网页版）

1. 确保电脑装了 Python（脚本里用的是 `.venv` 虚拟环境）。
2. 双击 `启动网页版.bat`，会自动启动本地服务并打开浏览器。
3. 在网页里上传 / 拍摄一张害虫照片，即可识别。

> 也可以手动运行：`python server.py`，然后浏览器打开 http://localhost:8000

## 训练自己的模型

```bash
# 用虚拟环境里的 Python 运行
.venv/Scripts/python.exe train.py <数据集路径> <保存路径>
```

数据集需按以下结构组织（每类害虫一个文件夹）：

```
数据集/
├── train/    # 训练集
├── val/      # 验证集
└── test/     # 测试集
    └── 类别名/
        └── 图片.jpg
```

训练完成后会输出：模型 `.pt` 文件、类别名 `class_names.json`、测试准确率、混淆矩阵等。

## 关于通义千问 API 密钥

代码里**不内置 API 密钥**。首次使用时，请在网页右上角的「设置」里填入你自己的通义千问（阿里云 DashScope）API Key，会保存在浏览器本地（localStorage）。

后端 `server.py` 也支持从环境变量读取：`DASHSCOPE_API_KEY`。

## 数据集说明

训练用图片数据集未随代码上传（体积过大）。如需复现训练，请自行采集或整理害虫图片，按上述目录结构放入本地，再运行 `train.py`。

## 开源协议

供学习与参赛交流使用。
