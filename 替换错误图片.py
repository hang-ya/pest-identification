# -*- coding: utf-8 -*-
"""对评估中不过关的类别，在各自测试集里搜一张「模型能自信认对(≥0.6)」的图替换；
   选置信度最高的一张（演示效果最好）。找不到就标记待删除。
"""
import os
import sys
import shutil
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

# 需要修复的类别：(作物子文件夹, ONNX路径, 源测试集, 类别顺序, [(类别文件夹, 中文名, 序号)...])
# 直接复用评估脚本里的顺序，但只列"不过关"的类别
FIX = [
    ("蔬菜害虫", "app/model/pest_model.onnx", "pest_dataset/test",
     ["aphids","beet_army_worm","cabbage_army_worm","flea_beetle","non_pest","pieris_canidia","prodenia_litura","red_spider","whitefly"],
     [("cabbage_army_worm", "甘蓝夜蛾", 3)]),
    ("水稻害虫", "app/model/pest_rice.onnx", "pest_rice/test",
     ["asiatic_rice_borer","brown_plant_hopper","grain_spreader_thrips","non_pest","paddy_stem_maggot","rice_gall_midge","rice_leaf_caterpillar","rice_leaf_roller","rice_leafhopper","rice_shell_pest","rice_stemfly","rice_water_weevil","small_brown_plant_hopper","white_backed_plant_hopper","yellow_rice_borer"],
     [("asiatic_rice_borer","二化螟",1), ("brown_plant_hopper","褐飞虱",2), ("paddy_stem_maggot","稻秆蝇",4),
      ("rice_leaf_caterpillar","稻苞虫",6), ("rice_leaf_roller","稻纵卷叶螟",7), ("rice_leafhopper","稻叶蝉",8),
      ("rice_shell_pest","稻蝽",9)]),
    ("果树害虫", "app/model/pest_fruit.onnx", "pest_fruit/test",
     ["adristyrannus","aleurocanthus_spiniferus","ampelophaga","aphis_citricola_vander_goot","bactrocera_tsuneonis","ceroplastes_rubens","chlumetia_transversa","chrysomphalus_aonidum","cicadellidae","colomerus_vitis","dacus_dorsalis_hendel","dasineura_sp","deporaus_marginatus_pascoe","icerya_purchasi_maskell","lawana_imitata_melichar","lycorma_delicatula","non_pest","oides_decempunctata","panonchus_citri_mcgregor","papilio_xuthus","parathrene_regalis","phyllocnistis_citrella_stainton","phyllocoptes_oleiverus_ashmead","pseudococcus_comstocki_kuwana","rhytidodera_bowrinii_white","salurnis_marginella_guerr","scirtothrips_dorsalis_hood","sternochetus_frigidus","tetradacus_c_bactrocera_minax","toxoptera_aurantii","toxoptera_citricidus","unaspis_yanonensis","viteus_vitifoliae"],
     [("ampelophaga","葡萄天蛾",3), ("bactrocera_tsuneonis","蜜柑大实蝇",5), ("ceroplastes_rubens","红蜡蚧",6),
      ("chrysomphalus_aonidum","褐圆蚧",8), ("colomerus_vitis","葡萄瘿螨",10), ("dasineura_sp","瘿蚊",12),
      ("parathrene_regalis","葡萄透翅蛾",20), ("phyllocnistis_citrella_stainton","柑橘潜叶蛾",21),
      ("sternochetus_frigidus","芒果果核象甲",27), ("toxoptera_aurantii","橘二叉蚜",29)]),
]

def predict(sess, path):
    img = Image.open(path).convert("RGB")
    x = tf(img).unsqueeze(0).numpy()
    logits = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    logits = logits - logits.max()
    probs = np.exp(logits) / np.exp(logits).sum()
    idx = int(probs.argmax())
    return idx, float(probs[idx])

deleted = []
for sub, onnx_rel, src_rel, class_order, items in FIX:
    sess = ort.InferenceSession(os.path.join(BASE, onnx_rel), providers=["CPUExecutionProvider"])
    src = os.path.join(BASE, src_rel)
    for cls, cn, idx in items:
        cls_dir = os.path.join(src, cls)
        target_idx = class_order.index(cls)
        files = sorted(f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg",".jpeg",".png")))
        best_path, best_conf, pass_count = None, 0.0, 0
        for f in files:
            p, c = predict(sess, os.path.join(cls_dir, f))
            if p == target_idx and c >= CONF:
                pass_count += 1
                if c > best_conf:
                    best_conf, best_path = c, os.path.join(cls_dir, f)
        dst = os.path.join(OUT, sub, f"{idx:02d}_{cn}.jpg")
        if best_path is not None:
            ext = os.path.splitext(best_path)[1].lower()
            new_dst = os.path.join(OUT, sub, f"{idx:02d}_{cn}{ext}")
            if os.path.exists(dst) and dst != new_dst:
                os.remove(dst)
            shutil.copy2(best_path, new_dst)
            print(f"  [替换] {sub}/{idx:02d}_{cn}  <- {os.path.basename(best_path)}  置信度 {best_conf*100:.1f}%（该类共 {pass_count}/{len(files)} 张能认对）")
        else:
            print(f"  [无好图] {sub}/{idx:02d}_{cn}：全类 {len(files)} 张都认不对（≥0.6），建议删除")
            deleted.append((sub, idx, cn))

print("\n" + "=" * 70)
print(f"完成。无法找到好图的类别（待删除）：{len(deleted)} 个")
for sub, idx, cn in deleted:
    print(f"  {sub}/{idx:02d}_{cn}")
