# -*- coding: utf-8 -*-
"""把每个害虫类别的测试集里挑一张代表图，复制到「评委测试图片」并改成中文名。
   中文名严格对齐 app/labels.js（App 实际输出的名字），保证测试名单与 App 结果一致。
"""
import os
import shutil

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "评委测试图片")

# 三个作物：(目标子文件夹名, 源测试集目录, [(类别文件夹, 中文名), ...])
CROPS = [
    ("蔬菜害虫", os.path.join(BASE, "pest_dataset", "test"), [
        ("aphids", "蚜虫"),
        ("beet_army_worm", "甜菜夜蛾"),
        ("cabbage_army_worm", "甘蓝夜蛾"),
        ("flea_beetle", "跳甲"),
        ("pieris_canidia", "菜粉蝶（菜青虫）"),
        ("prodenia_litura", "斜纹夜蛾"),
        ("red_spider", "红蜘蛛"),
        ("whitefly", "白粉虱"),
        ("non_pest", "非害虫（干扰项）"),
    ]),
    ("水稻害虫", os.path.join(BASE, "pest_rice", "test"), [
        ("asiatic_rice_borer", "二化螟"),
        ("brown_plant_hopper", "褐飞虱"),
        ("grain_spreader_thrips", "稻蓟马"),
        ("paddy_stem_maggot", "稻秆蝇"),
        ("rice_gall_midge", "稻瘿蚊"),
        ("rice_leaf_caterpillar", "稻苞虫"),
        ("rice_leaf_roller", "稻纵卷叶螟"),
        ("rice_leafhopper", "稻叶蝉"),
        ("rice_shell_pest", "稻蝽"),
        ("rice_stemfly", "稻秆潜蝇"),
        ("rice_water_weevil", "稻水象甲"),
        ("small_brown_plant_hopper", "灰飞虱"),
        ("white_backed_plant_hopper", "白背飞虱"),
        ("yellow_rice_borer", "三化螟"),
        ("non_pest", "非害虫（干扰项）"),
    ]),
    ("果树害虫", os.path.join(BASE, "pest_fruit", "test"), [
        ("adristyrannus", "天牛类"),
        ("aleurocanthus_spiniferus", "黑刺粉虱"),
        ("ampelophaga", "葡萄天蛾"),
        ("aphis_citricola_vander_goot", "绣线菊蚜（柑橘蚜）"),
        ("bactrocera_tsuneonis", "蜜柑大实蝇"),
        ("ceroplastes_rubens", "红蜡蚧"),
        ("chlumetia_transversa", "芒果横线尾夜蛾"),
        ("chrysomphalus_aonidum", "褐圆蚧"),
        ("cicadellidae", "叶蝉"),
        ("colomerus_vitis", "葡萄瘿螨"),
        ("dacus_dorsalis_hendel", "橘小实蝇"),
        ("dasineura_sp", "瘿蚊"),
        ("deporaus_marginatus_pascoe", "芒果切叶象甲"),
        ("icerya_purchasi_maskell", "吹绵蚧"),
        ("lawana_imitata_melichar", "白蛾蜡蝉"),
        ("lycorma_delicatula", "斑衣蜡蝉"),
        ("oides_decempunctata", "十星瓢萤叶甲"),
        ("panonchus_citri_mcgregor", "柑橘红蜘蛛"),
        ("papilio_xuthus", "柑橘凤蝶"),
        ("parathrene_regalis", "葡萄透翅蛾"),
        ("phyllocnistis_citrella_stainton", "柑橘潜叶蛾"),
        ("phyllocoptes_oleiverus_ashmead", "柑橘锈壁虱"),
        ("pseudococcus_comstocki_kuwana", "康氏粉蚧"),
        ("rhytidodera_bowrinii_white", "芒果天牛"),
        ("salurnis_marginella_guerr", "青蛾蜡蝉"),
        ("scirtothrips_dorsalis_hood", "茶黄蓟马"),
        ("sternochetus_frigidus", "芒果果核象甲"),
        ("tetradacus_c_bactrocera_minax", "柑橘大实蝇"),
        ("toxoptera_aurantii", "橘二叉蚜"),
        ("toxoptera_citricidus", "橘蚜"),
        ("unaspis_yanonensis", "矢尖蚧"),
        ("viteus_vitifoliae", "葡萄根瘤蚜"),
        ("non_pest", "非害虫（干扰项）"),
    ]),
]

total = 0
missing = []
for sub, src, items in CROPS:
    dst_dir = os.path.join(OUT, sub)
    os.makedirs(dst_dir, exist_ok=True)
    for i, (cls, cn) in enumerate(items, 1):
        src_dir = os.path.join(src, cls)
        if not os.path.isdir(src_dir):
            missing.append(f"{sub}/{cls}")
            continue
        files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if not files:
            missing.append(f"{sub}/{cls}（空）")
            continue
        first = files[0]
        ext = os.path.splitext(first)[1].lower()
        dst_name = f"{i:02d}_{cn}{ext}"
        shutil.copy2(os.path.join(src_dir, first), os.path.join(dst_dir, dst_name))
        total += 1
        print(f"  {sub}/{dst_name}  <-  {cls}/{first}")

print(f"\n完成：共复制 {total} 张代表图")
if missing:
    print("以下类别缺失：")
    for m in missing:
        print("  ", m)
