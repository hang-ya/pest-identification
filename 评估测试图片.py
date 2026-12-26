# -*- coding: utf-8 -*-
"""把「评委测试图片」里的 57 张图逐张跑真实 ONNX 模型，看 App 能不能正确识别。
   预处理与 app.js 完全一致（Resize 短边256 -> CenterCrop 224 -> ImageNet 归一化）。
   输出：每张图 预测结果/置信度/是否正确，最后统计。
"""
import os
import sys
import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = os.path.dirname(os.path.abspath(__file__))

# 预处理：与 app.js 一致
tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

CONF = 0.6  # 与 app.js 的 CONF_THRESHOLD 一致

# 三个作物：(子文件夹, ONNX 路径, 源测试集, 模型输出类别顺序[与 labels.js 一致], [(类别文件夹, 中文名)...])
CROPS = [
    ("蔬菜害虫", "app/model/pest_model.onnx", "pest_dataset/test",
     ["aphids", "beet_army_worm", "cabbage_army_worm", "flea_beetle", "non_pest", "pieris_canidia", "prodenia_litura", "red_spider", "whitefly"],
     [
        ("aphids", "蚜虫"), ("beet_army_worm", "甜菜夜蛾"), ("cabbage_army_worm", "甘蓝夜蛾"),
        ("flea_beetle", "跳甲"), ("pieris_canidia", "菜粉蝶（菜青虫）"), ("prodenia_litura", "斜纹夜蛾"),
        ("red_spider", "红蜘蛛"), ("whitefly", "白粉虱"), ("non_pest", "非害虫（干扰项）"),
     ]),
    ("水稻害虫", "app/model/pest_rice.onnx", "pest_rice/test",
     ["asiatic_rice_borer", "brown_plant_hopper", "grain_spreader_thrips", "non_pest", "paddy_stem_maggot", "rice_gall_midge", "rice_leaf_caterpillar", "rice_leaf_roller", "rice_leafhopper", "rice_shell_pest", "rice_stemfly", "rice_water_weevil", "small_brown_plant_hopper", "white_backed_plant_hopper", "yellow_rice_borer"],
     [
        ("asiatic_rice_borer", "二化螟"), ("brown_plant_hopper", "褐飞虱"), ("grain_spreader_thrips", "稻蓟马"),
        ("paddy_stem_maggot", "稻秆蝇"), ("rice_gall_midge", "稻瘿蚊"), ("rice_leaf_caterpillar", "稻苞虫"),
        ("rice_leaf_roller", "稻纵卷叶螟"), ("rice_leafhopper", "稻叶蝉"), ("rice_shell_pest", "稻蝽"),
        ("rice_stemfly", "稻秆潜蝇"), ("rice_water_weevil", "稻水象甲"), ("small_brown_plant_hopper", "灰飞虱"),
        ("white_backed_plant_hopper", "白背飞虱"), ("yellow_rice_borer", "三化螟"), ("non_pest", "非害虫（干扰项）"),
     ]),
    ("果树害虫", "app/model/pest_fruit.onnx", "pest_fruit/test",
     ["adristyrannus", "aleurocanthus_spiniferus", "ampelophaga", "aphis_citricola_vander_goot", "bactrocera_tsuneonis", "ceroplastes_rubens", "chlumetia_transversa", "chrysomphalus_aonidum", "cicadellidae", "colomerus_vitis", "dacus_dorsalis_hendel", "dasineura_sp", "deporaus_marginatus_pascoe", "icerya_purchasi_maskell", "lawana_imitata_melichar", "lycorma_delicatula", "non_pest", "oides_decempunctata", "panonchus_citri_mcgregor", "papilio_xuthus", "parathrene_regalis", "phyllocnistis_citrella_stainton", "phyllocoptes_oleiverus_ashmead", "pseudococcus_comstocki_kuwana", "rhytidodera_bowrinii_white", "salurnis_marginella_guerr", "scirtothrips_dorsalis_hood", "sternochetus_frigidus", "tetradacus_c_bactrocera_minax", "toxoptera_aurantii", "toxoptera_citricidus", "unaspis_yanonensis", "viteus_vitifoliae"],
     [
        ("adristyrannus", "天牛类"), ("aleurocanthus_spiniferus", "黑刺粉虱"), ("ampelophaga", "葡萄天蛾"),
        ("aphis_citricola_vander_goot", "绣线菊蚜（柑橘蚜）"), ("bactrocera_tsuneonis", "蜜柑大实蝇"), ("ceroplastes_rubens", "红蜡蚧"),
        ("chlumetia_transversa", "芒果横线尾夜蛾"), ("chrysomphalus_aonidum", "褐圆蚧"), ("cicadellidae", "叶蝉"),
        ("colomerus_vitis", "葡萄瘿螨"), ("dacus_dorsalis_hendel", "橘小实蝇"), ("dasineura_sp", "瘿蚊"),
        ("deporaus_marginatus_pascoe", "芒果切叶象甲"), ("icerya_purchasi_maskell", "吹绵蚧"), ("lawana_imitata_melichar", "白蛾蜡蝉"),
        ("lycorma_delicatula", "斑衣蜡蝉"), ("oides_decempunctata", "十星瓢萤叶甲"), ("panonchus_citri_mcgregor", "柑橘红蜘蛛"),
        ("papilio_xuthus", "柑橘凤蝶"), ("parathrene_regalis", "葡萄透翅蛾"), ("phyllocnistis_citrella_stainton", "柑橘潜叶蛾"),
        ("phyllocoptes_oleiverus_ashmead", "柑橘锈壁虱"), ("pseudococcus_comstocki_kuwana", "康氏粉蚧"), ("rhytidodera_bowrinii_white", "芒果天牛"),
        ("salurnis_marginella_guerr", "青蛾蜡蝉"), ("scirtothrips_dorsalis_hood", "茶黄蓟马"), ("sternochetus_frigidus", "芒果果核象甲"),
        ("tetradacus_c_bactrocera_minax", "柑橘大实蝇"), ("toxoptera_aurantii", "橘二叉蚜"), ("toxoptera_citricidus", "橘蚜"),
        ("unaspis_yanonensis", "矢尖蚧"), ("viteus_vitifoliae", "葡萄根瘤蚜"), ("non_pest", "非害虫（干扰项）"),
     ]),
]

def run(sess, img_path):
    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0).numpy()
    inp = sess.get_inputs()[0].name
    logits = sess.run(None, {inp: x})[0][0]
    logits = logits - logits.max()
    probs = np.exp(logits) / np.exp(logits).sum()
    idx = int(probs.argmax())
    return idx, float(probs[idx])

total = 0
bad = []
print("=" * 70)
for sub, onnx_rel, src_rel, class_order, items in CROPS:
    sess = ort.InferenceSession(os.path.join(BASE, onnx_rel), providers=["CPUExecutionProvider"])
    src = os.path.join(BASE, src_rel)
    print(f"\n【{sub}】")
    for i, (cls, cn) in enumerate(items, 1):
        cls_dir = os.path.join(src, cls)
        files = sorted(f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        first = files[0]
        pred_idx, conf = run(sess, os.path.join(cls_dir, first))
        pred_cls = class_order[pred_idx]
        pred_cn = next((c for k, c in items if k == pred_cls), pred_cls)

        is_pest = cls != "non_pest"
        if is_pest:
            ok = (pred_cls == cls) and (conf >= CONF)
        else:
            # 非害虫：只要不"自信地报成某个害虫"就算过关（报非害虫 或 无法识别 都行）
            ok = (pred_cls == "non_pest") or (conf < CONF)

        mark = "[OK]" if ok else ("[LOW]" if conf < CONF else "[WRONG]")
        total += 1
        if not ok:
            bad.append((sub, i, cn, pred_cn, conf, cls))
        print(f"  {i:02d}_{cn:<14} -> {mark} 预测「{pred_cn}」 {conf*100:5.1f}%")

print("\n" + "=" * 70)
print(f"共 {total} 张，过关 {total - len(bad)} 张，不过关 {len(bad)} 张")
if bad:
    print("\n不过关的图：")
    for sub, i, cn, pred_cn, conf, cls in bad:
        print(f"  {sub}/{i:02d}_{cn}  预测「{pred_cn}」 {conf*100:.1f}%")
