# -*- coding: utf-8 -*-
"""
从 IP102 中抽取 8 类蔬菜害虫，整理成"每类一个文件夹"的干净训练集。
输入：archive/classification/{train,val,test}/<编号>/
输出：pest_dataset/{train,val,test}/<英文类名>/
"""
import os
import shutil

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "archive", "classification")
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pest_dataset")

# 0-based 类别编号 -> (英文文件夹名, 中文名)
CLASSES = {
    "24": ("aphids", "蚜虫"),
    "56": ("pieris_canidia", "菜粉蝶"),
    "38": ("cabbage_army_worm", "甘蓝夜蛾"),
    "71": ("whitefly", "白粉虱"),
    "37": ("flea_beetle", "跳甲"),
    "86": ("prodenia_litura", "斜纹夜蛾"),
    "21": ("red_spider", "红蜘蛛"),
    "39": ("beet_army_worm", "甜菜夜蛾"),
}

if os.path.exists(DST):
    print("目标目录已存在，为避免重复请先删除后重跑：", DST)
    raise SystemExit(1)

os.makedirs(DST, exist_ok=True)

total = 0
for split in ["train", "val", "test"]:
    for idx, (en, cn) in CLASSES.items():
        src_dir = os.path.join(SRC, split, idx)
        dst_dir = os.path.join(DST, split, en)
        if not os.path.isdir(src_dir):
            print("!! 缺失源目录:", src_dir)
            continue
        shutil.copytree(src_dir, dst_dir)
        n = len(os.listdir(dst_dir))
        total += n
        print(f"{split:5} | {en:22} | {cn} | {n} 张")

# 生成标签映射文件（供 App 显示中文名用）
with open(os.path.join(DST, "labels.txt"), "w", encoding="utf-8") as f:
    f.write("folder\tenglish\tchinese\n")
    for idx, (en, cn) in CLASSES.items():
        f.write(f"{en}\t{en}\t{cn}\n")

print("\n完成！共抽取", total, "张图片")
print("输出目录:", DST)
