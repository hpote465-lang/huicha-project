# -*- coding: utf-8 -*-
"""生成三种格式的小样本标注，用于验证 convert_label.py（中文一律用 \\u 转义，避免编码问题）"""
import json
import shutil
from pathlib import Path

root = Path(r'D:\huicha-project\data\labels\_selftest\src')
if root.exists():
    shutil.rmtree(root)

# 15 类课堂行为（与 backend/huicha/common/types.py 一致）
CLASSES = [
    '正常坐姿', '低头写字', '伸懒腰', '举右手低', '举左手低',
    '举右手高', '举左手高', '起立', '抬手', '右转身',
    '左转身', '右转头', '左转头', '上课睡觉', '严重低头',
]

# ---------------- COCO ----------------
coco_dir = root / 'coco'
coco_dir.mkdir(parents=True, exist_ok=True)
coco = {
    'images': [
        {'id': 1, 'file_name': 'vid_coco/frame_000001.jpg', 'width': 640, 'height': 480},
        {'id': 2, 'file_name': 'vid_coco/frame_000002.jpg', 'width': 640, 'height': 480},
        {'id': 3, 'file_name': 'vid_coco/frame_000003.jpg', 'width': 640, 'height': 480},
    ],
    'annotations': [
        # 普通 bbox（无 segmentation）
        {'id': 1, 'image_id': 1, 'category_id': 1, 'bbox': [100, 50, 200, 150],
         'area': 30000, 'iscrowd': 0},
        # 带 segmentation（多边形）—— 应以外接矩形为准，而不是用 bbox
        {'id': 2, 'image_id': 2, 'category_id': 2, 'bbox': [0, 0, 10, 10],
         'segmentation': [[10, 20, 110, 25, 105, 120, 12, 118]], 'area': 1, 'iscrowd': 0},
        # 多目标（同一张图两个框）
        {'id': 3, 'image_id': 3, 'category_id': 13, 'bbox': [200, 100, 100, 100],
         'area': 1, 'iscrowd': 0},
        {'id': 4, 'image_id': 3, 'category_id': 14, 'bbox': [300, 150, 80, 90],
         'area': 1, 'iscrowd': 0},
        # 未知类别（应被跳过并计数）
        {'id': 5, 'image_id': 1, 'category_id': 99, 'bbox': [10, 10, 20, 20],
         'area': 1, 'iscrowd': 0},
    ],
    # categories 用 1-based id（最小 id = 1，不是 0）
    'categories': [
        {'id': 1, 'name': CLASSES[1]},
        {'id': 2, 'name': CLASSES[2]},
        {'id': 13, 'name': CLASSES[13]},
        {'id': 14, 'name': CLASSES[14]},
    ],
}
(coco_dir / 'instances.json').write_text(
    json.dumps(coco, ensure_ascii=False, indent=2), encoding='utf-8')

# ---------------- VOC ----------------
voc_dir = root / 'voc'
voc_dir.mkdir(parents=True, exist_ok=True)
voc_xml = (
    '<?xml version="1.0"?>\n'
    '<annotation>\n'
    '  <folder>vid_voc</folder>\n'
    '  <filename>frame_000001.jpg</filename>\n'
    '  <size>\n'
    '    <width>640</width>\n'
    '    <height>480</height>\n'
    '    <depth>3</depth>\n'
    '  </size>\n'
    '  <object>\n'
    '    <name>' + CLASSES[5] + '</name>\n'
    '    <bndbox>\n'
    '      <xmin>101</xmin>\n'
    '      <ymin>51</ymin>\n'
    '      <xmax>301</xmax>\n'
    '      <ymax>201</ymax>\n'
    '    </bndbox>\n'
    '  </object>\n'
    '</annotation>\n'
)
(voc_dir / 'frame_000001.xml').write_text(voc_xml, encoding='utf-8')

# ---------------- LabelMe ----------------
lm_dir = root / 'labelme' / 'vid_lm'
lm_dir.mkdir(parents=True, exist_ok=True)

lm_poly = {
    'imagePath': 'frame_000001.jpg',
    'imageHeight': 480,
    'imageWidth': 640,
    'shapes': [
        {'label': CLASSES[7], 'points': [[50, 60], [250, 60], [250, 260], [50, 260]],
         'shape_type': 'polygon'},
    ],
}
(lm_dir / 'frame_000001.json').write_text(
    json.dumps(lm_poly, ensure_ascii=False, indent=2), encoding='utf-8')

lm_rect = {
    'imagePath': 'frame_000002.jpg',
    'imageHeight': 480,
    'imageWidth': 640,
    'shapes': [
        {'label': CLASSES[11], 'points': [[100, 100], [300, 200]], 'shape_type': 'rectangle'},
    ],
}
(lm_dir / 'frame_000002.json').write_text(
    json.dumps(lm_rect, ensure_ascii=False, indent=2), encoding='utf-8')

# circle 形状
lm_circle = {
    'imagePath': 'frame_000004.jpg',
    'imageHeight': 480,
    'imageWidth': 640,
    'shapes': [
        {'label': CLASSES[8], 'points': [[320, 240], [50]], 'shape_type': 'circle'},
    ],
}
(lm_dir / 'frame_000004.json').write_text(
    json.dumps(lm_circle, ensure_ascii=False, indent=2), encoding='utf-8')

# 缺 imageWidth/imageHeight 的情况 —— 应 fallback 到实际图片尺寸
lm_missing = {
    'imagePath': 'frame_000003.jpg',
    'shapes': [
        {'label': CLASSES[8], 'points': [[200, 200], [400, 300]], 'shape_type': 'rectangle'},
    ],
}
(lm_dir / 'frame_000003.json').write_text(
    json.dumps(lm_missing, ensure_ascii=False, indent=2), encoding='utf-8')

# 造一张真实的同名图片，供缺尺寸的样本 fallback
import cv2
import numpy as np
img = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.rectangle(img, (200, 200), (400, 300), (0, 255, 0), -1)
cv2.imwrite(str(lm_dir / 'frame_000003.jpg'), img)

# ---------------- 自定义类别表 ----------------
(root / 'classes.txt').write_text('\n'.join(CLASSES) + '\n', encoding='utf-8')

print('generated samples at:', root)
for p in sorted(root.rglob('*')):
    if p.is_file():
        print('  ', p.relative_to(root))
