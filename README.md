# PestEye 慧眼识虫 — Identify the pest before spraying

[English](#english) · [中文](#中文)

## English

### The problem

When farmers cannot tell which pest is damaging a crop, the safest-looking
option is often to spray more, spray earlier, or spray a broad-spectrum
pesticide "just in case". That extra spraying costs money, leaves residues,
pollutes soil and water, and kills beneficial insects such as bees — even
when the pest was harmless, or when no spraying was needed at all.

### What PestEye does

PestEye helps a farmer identify the pest first, then decide how much
intervention is actually needed:

1. Take or upload a photo of the pest.
2. The app identifies it on-device (offline, in the browser) and shows a
   graded recommendation: 🟢 no spraying needed / 🟡 low-toxicity option /
   🔴 spray only with caution.
3. An optional cloud vision model cross-checks difficult cases and explains
   the control options in plain language.

The goal is simple: **spray less, spray only when needed, and spray the
right thing.**

### How it is built (briefly)

- Three crop-specific models (vegetables: 9 classes incl. a non-pest class,
  rice: 15 classes, fruit trees: 33 classes), transfer-learned from
  torchvision's MobileNetV2 and exported to ONNX for offline in-browser
  inference with onnxruntime-web.
- Training data derived from the IP102 insect pest dataset (see
  Acknowledgements). Reported test accuracy is roughly 82% (vegetables),
  60% (rice) and 80% (fruit trees) — useful for a first identification, not
  a replacement for expert advice.
- Optional cloud cross-check and plain-language advice via Alibaba Cloud
  Qwen (DashScope). No API key is included in this repository; bring your own.
- Web app (works offline after first load) plus an Android package via
  Capacitor. The app UI is currently in Chinese.

### Quick start

```bash
python server.py
# then open http://localhost:8000
```

On Windows you can also double-click `启动网页版.bat`.
To use the optional Qwen features, enter your own DashScope API key in the
app's settings, or set the `DASHSCOPE_API_KEY` environment variable.

### Training your own model

```bash
python train.py <dataset_dir> <save_path>
```

Dataset layout: `dataset/{train,val,test}/<class_name>/*.jpg`.
The training images themselves are not included in this repository
(~2 GB, kept locally).

### Acknowledgements & licences

- **MobileNetV2 weights**: torchvision `MobileNet_V2_Weights.IMAGENET1K_V1`,
  from the torchvision project, BSD-3-Clause licence. Only the classifier
  head and fine-tuning are ours; the pretrained backbone is not.
- **Training data**: derived from IP102, a large-scale benchmark dataset for
  insect pest recognition. The dataset is not redistributed here; please
  obtain it from its original source and follow its terms.
- **Qwen / DashScope**: cloud vision and language models by Alibaba Cloud,
  accessed with the user's own API key.
- **Test images** in `测试图片/` are for demonstration; their original
  sources were not recorded, so please do not reuse them commercially.
- This project's own code is released under the MIT licence (see `LICENSE`),
  except where third-party components above apply.

---

## 中文

### 要解决的问题

农民认不准害虫时，最"保险"的做法往往是多打药、早打药，或者干脆上
广谱杀虫剂"预防一下"。多打的药要花钱、有残留、污染土壤和水，还会
误杀蜜蜂等益虫——而很多时候，那只虫子根本无害，或者压根不用打药。

### 慧眼识虫做什么

先认准虫子，再决定要不要打、打多少：

1. 拍一张或上传一张害虫照片；
2. App 在本地（浏览器内、离线）识别，并给出分级建议：
   🟢 不用药 / 🟡 低毒药 / 🔴 需谨慎；
3. 可选的云端视觉模型对疑难情况交叉验证，并用大白话讲清防治办法。

目标很简单：**少打药、该打才打、打对药。**

### 怎么做成的（简要）

- 三个作物专用模型（蔬菜 9 类含非害虫类、水稻 15 类、果树 33 类），
  由 torchvision 的 MobileNetV2 迁移学习而来，导出为 ONNX，在浏览器里
  用 onnxruntime-web 离线推理。
- 训练数据源自 IP102 害虫数据集（见致谢）。测试准确率约蔬菜 82%、
  水稻 60%、果树 80%——够做初步识别，不能替代专家意见。
- 可选的云端交叉验证和通俗防治建议由阿里云通义千问（DashScope）提供。
  本仓库不含任何 API 密钥，请自备。
- 网页版（首次加载后可离线）+ Capacitor 打包的安卓版。App 界面为中文。

### 快速开始

```bash
python server.py
# 然后浏览器打开 http://localhost:8000
```

Windows 上也可双击 `启动网页版.bat`。要用通义千问功能，在网页设置里
填自己的 DashScope API Key，或设置环境变量 `DASHSCOPE_API_KEY`。

### 训练自己的模型

```bash
python train.py <数据集路径> <保存路径>
```

数据集结构：`数据集/{train,val,test}/<类别名>/*.jpg`。
训练图片本身未随仓库上传（约 2 GB，保留在本地）。

### 致谢与许可

- **MobileNetV2 权重**：torchvision 的
  `MobileNet_V2_Weights.IMAGENET1K_V1`，来自 torchvision 项目，
  BSD-3-Clause 许可。我们只做了分类头和微调，预训练骨干不是我们的。
- **训练数据**：源自 IP102 大规模害虫识别基准数据集。本仓库不重新分发
  该数据集，请从原始来源获取并遵守其条款。
- **通义千问 / DashScope**：阿里云的云端视觉与语言模型，用使用者自己的
  API Key 调用。
- `测试图片/` 中的图片仅供演示，原始来源未记录，请勿商用复用。
- 本项目自有代码以 MIT 许可发布（见 `LICENSE`），上述第三方组件除外。
