# -*- coding: utf-8 -*-
"""最终校验：直接对「评委测试图片」里实际交付的文件逐张跑模型。
   用与制作脚本一致的 items 顺序（非害虫在末尾），文件名 {i:02d}_{中文}.jpg 对应 items[i-1]。
"""
import os, sys
import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "评委测试图片")
CONF = 0.6

tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# (子文件夹, ONNX, 模型输出类别顺序, [(类别文件夹, 中文名)...非害虫在末尾])
CROPS = [
    ("蔬菜害虫", "app/model/pest_model.onnx",
     ["aphids","beet_army_worm","cabbage_army_worm","flea_beetle","non_pest","pieris_canidia","prodenia_litura","red_spider","whitefly"],
     [("aphids","蚜虫"),("beet_army_worm","甜菜夜蛾"),("cabbage_army_worm","甘蓝夜蛾"),("flea_beetle","跳甲"),
      ("pieris_canidia","菜粉蝶（菜青虫）"),("prodenia_litura","斜纹夜蛾"),("red_spider","红蜘蛛"),("whitefly","白粉虱"),
      ("non_pest","非害虫（干扰项）")]),
    ("水稻害虫", "app/model/pest_rice.onnx",
     ["asiatic_rice_borer","brown_plant_hopper","grain_spreader_thrips","non_pest","paddy_stem_maggot","rice_gall_midge","rice_leaf_caterpillar","rice_leaf_roller","rice_leafhopper","rice_shell_pest","rice_stemfly","rice_water_weevil","small_brown_plant_hopper","white_backed_plant_hopper","yellow_rice_borer"],
     [("asiatic_rice_borer","二化螟"),("brown_plant_hopper","褐飞虱"),("grain_spreader_thrips","稻蓟马"),("paddy_stem_maggot","稻秆蝇"),
      ("rice_gall_midge","稻瘿蚊"),("rice_leaf_caterpillar","稻苞虫"),("rice_leaf_roller","稻纵卷叶螟"),("rice_leafhopper","稻叶蝉"),
      ("rice_shell_pest","稻蝽"),("rice_stemfly","稻秆潜蝇"),("rice_water_weevil","稻水象甲"),("small_brown_plant_hopper","灰飞虱"),
      ("white_backed_plant_hopper","白背飞虱"),("yellow_rice_borer","三化螟"),("non_pest","非害虫（干扰项）")]),
    ("果树害虫", "app/model/pest_fruit.onnx",
     ["adristyrannus","aleurocanthus_spiniferus","ampelophaga","aphis_citricola_vander_goot","bactrocera_tsuneonis","ceroplastes_rubens","chlumetia_transversa","chrysomphalus_aonidum","cicadellidae","colomerus_vitis","dacus_dorsalis_hendel","dasineura_sp","deporaus_marginatus_pascoe","icerya_purchasi_maskell","lawana_imitata_melichar","lycorma_delicatula","non_pest","oides_decempunctata","panonchus_citri_mcgregor","papilio_xuthus","parathrene_regalis","phyllocnistis_citrella_stainton","phyllocoptes_oleiverus_ashmead","pseudococcus_comstocki_kuwana","rhytidodera_bowrinii_white","salurnis_marginella_guerr","scirtothrips_dorsalis_hood","sternochetus_frigidus","tetradacus_c_bactrocera_minax","toxoptera_aurantii","toxoptera_citricidus","unaspis_yanonensis","viteus_vitifoliae"],
     [("adristyrannus","天牛类"),("aleurocanthus_spiniferus","黑刺粉虱"),("ampelophaga","葡萄天蛾"),("aphis_citricola_vander_goot","绣线菊蚜（柑橘蚜）"),
      ("bactrocera_tsuneonis","蜜柑大实蝇"),("ceroplastes_rubens","红蜡蚧"),("chlumetia_transversa","芒果横线尾夜蛾"),("chrysomphalus_aonidum","褐圆蚧"),
      ("cicadellidae","叶蝉"),("colomerus_vitis","葡萄瘿螨"),("dacus_dorsalis_hendel","橘小实蝇"),("dasineura_sp","瘿蚊"),
      ("deporaus_marginatus_pascoe","芒果切叶象甲"),("icerya_purchasi_maskell","吹绵蚧"),("lawana_imitata_melichar","白蛾蜡蝉"),("lycorma_delicatula","斑衣蜡蝉"),
      ("oides_decempunctata","十星瓢萤叶甲"),("panonchus_citri_mcgregor","柑橘红蜘蛛"),("papilio_xuthus","柑橘凤蝶"),("parathrene_regalis","葡萄透翅蛾"),
      ("phyllocnistis_citrella_stainton","柑橘潜叶蛾"),("phyllocoptes_oleiverus_ashmead","柑橘锈壁虱"),("pseudococcus_comstocki_kuwana","康氏粉蚧"),("rhytidodera_bowrinii_white","芒果天牛"),
      ("salurnis_marginella_guerr","青蛾蜡蝉"),("scirtothrips_dorsalis_hood","茶黄蓟马"),("sternochetus_frigidus","芒果果核象甲"),("tetradacus_c_bactrocera_minax","柑橘大实蝇"),
      ("toxoptera_aurantii","橘二叉蚜"),("toxoptera_citricidus","橘蚜"),("unaspis_yanonensis","矢尖蚧"),("viteus_vitifoliae","葡萄根瘤蚜"),
      ("non_pest","非害虫（干扰项）")]),
]

total = ok = 0
bad = []
for sub, onnx_rel, class_order, items in CROPS:
    sess = ort.InferenceSession(os.path.join(BASE, onnx_rel), providers=["CPUExecutionProvider"])
    folder = os.path.join(OUT, sub)
    for i, (cls, cn) in enumerate(items, 1):
        fname = f"{i:02d}_{cn}.jpg"
        path = os.path.join(folder, fname)
        if not os.path.exists(path):
            bad.append((sub, fname, "文件不存在", 0.0))
            total += 1
            continue
        img = Image.open(path).convert("RGB")
        x = tf(img).unsqueeze(0).numpy()
        logits = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
        logits = logits - logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
        pred_idx = int(probs.argmax())
        conf = float(probs[pred_idx])
        pred_cls = class_order[pred_idx]
        is_pest = cls != "non_pest"
        good = (pred_cls == cls and conf >= CONF) if is_pest else (pred_cls == "non_pest" or conf < CONF)
        total += 1
        if good:
            ok += 1
        else:
            bad.append((sub, fname, pred_cls, conf))
            print(f"  ❌ {sub}/{fname} -> {pred_cls} {conf*100:.1f}%")

print("=" * 60)
print(f"最终校验：{total} 张，过关 {ok} 张，不过关 {len(bad)} 张")
if bad:
    for s, f, p, c in bad:
        print(f"  {s}/{f} -> {p} {c*100:.1f}%")
else:
    print("✅ 全部通过，评委测试图片已就绪")
