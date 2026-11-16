# -*- coding: utf-8 -*-
"""
convert_label.py —— COCO / VOC / LabelMe 标注统一转 YOLO txt

用途
    把三种常见的标注格式统一转换成 YOLO 检测格式（每行 `cls cx cy w h`，全部归一化到 0~1），
    供 train_behavior.py 之类的小模型训练脚本直接读取。

    输出路径：dst/{视频名}/frame_%06d.txt
        与 collect.py 抽出来的 data/frames/{视频名}/frame_%06d.jpg 一一对应。

输入
    --src        源标注根目录（必填）。COCO 可以直接指向单个 json 文件
    --dst        输出根目录（默认 D:\\huicha-project\\data\\labels\\behavior）
    --fmt        coco | voc | labelme（默认 coco）
    --classes    类别名文件（每行一个类名）。不传则用内置的 15 类课堂行为
    --image-ext  从标注推断图片名时尝试的扩展名，逗号分隔（默认 jpg,jpeg,png,bmp）
    --dry-run    只统计不写文件

输出
    dst/{视频名}/frame_%06d.txt    每行 `cls cx cy w h`（6 位小数）
    并在终端打印转换文件数 + 每类样本数统计表（15 类全列出，0 样本也显示）

格式说明
    COCO     单个 json：images / annotations / categories
             bbox 是 xywh 像素；若 annotation 带 segmentation（多边形），
             则取所有多边形点的外接矩形（而不是用 bbox）。
             category_id 的基准：categories 里出现 id=0 → 0-based，否则 1-based（id-1）。
             类别映射优先按 categories 的 name 匹配类别名列表，匹配不到再按 id 匹配。

    VOC      每个 XML 一个图：<size> 给宽高，<object> 里 <name> 类名 + <bndbox> 坐标。
             VOC 坐标是 1-based 像素，转换时 xmin-1 / ymin-1，w = xmax-xmin+1。

    LabelMe  每个 json 一个图：imagePath / imageHeight / imageWidth / shapes。
             shape_type = polygon → 取所有 points 外接矩形
                         = rectangle → points 是两个对角点
                         = circle → points[0] 是圆心，points[1][0] 是半径
             imageHeight/imageWidth 缺失时，fallback 到目录里同名图片的实际尺寸
             （用 cv2.imread 读），再读不到就用 1.0 并告警。

用法示例
    # COCO
    python D:\\huicha-project\\scripts\\convert_label.py --src D:\\data\\coco\\instances.json --fmt coco

    # VOC
    python D:\\huicha-project\\scripts\\convert_label.py --src D:\\data\\voc --fmt voc

    # LabelMe，指定自定义类别表，先干跑看统计
    python D:\\huicha-project\\scripts\\convert_label.py --src D:\\data\\labelme --fmt labelme \\
        --classes D:\\data\\classes.txt --dry-run
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover - 依赖缺失路径
    # cv2 只在 LabelMe 缺尺寸、需要读图片实际分辨率时用到，缺失只降级不致命
    cv2 = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:  # pragma: no cover - 依赖缺失路径
    sys.exit('[错误] 缺少 numpy，无法转换标注。请使用 D:\\yolo_env\\Scripts\\python.exe 运行。')


# ---------------------------------------------------------------- 常量

#: 15 类课堂行为（顺序即训练标签号），与 backend/huicha/common/types.py 完全一致
BEHAVIORS = [
    '正常坐姿', '低头写字', '伸懒腰', '举右手低', '举左手低',
    '举右手高', '举左手高', '起立', '抬手', '右转身',
    '左转身', '右转头', '左转头', '上课睡觉', '严重低头',
]
NUM_BEHAVIORS = len(BEHAVIORS)

#: 目录名看起来不像"视频名"的常见情况（回退用父目录的父目录名）
GENERIC_DIR_NAMES = {
    'images', 'image', 'imgs', 'img', 'jpg', 'png', 'photos', 'pictures',
    'annotations', 'annotation', 'annot', 'labels', 'label', 'jsons', 'json',
    'voc', 'coco', 'labelme', 'xmls', 'xml', 'frames', 'frame',
    'train', 'val', 'test', 'data', 'dataset', 'raw', 'src', 'dist',
}

#: 解析源图片路径里的帧号
FRAME_RE = re.compile(r'frame[_-]?(\d+)', re.IGNORECASE)


# ---------------------------------------------------------------- 工具函数


def eprint(*args) -> None:
    """stderr 输出（警告/错误用）"""
    print(*args, file=sys.stderr)


def safe_name(name: str) -> str:
    """把字符串转成合法的 Windows 目录名（非法字符换 _）"""
    cleaned = re.sub(r'[\\/:*?"<>|]', '_', name).strip().rstrip('.')
    return cleaned or 'video'


def load_classes(classes_file: Optional[Path]) -> List[str]:
    """
    载入类别名列表。
    - 不传 → 用内置的 15 类课堂行为
    - 传了 → 读文件，每行一个类名（去掉空行与 # 注释行）
    """
    if classes_file is None:
        return list(BEHAVIORS)
    if not classes_file.is_file():
        sys.exit(f'[错误] --classes 指定的文件不存在：{classes_file}')
    try:
        raw = classes_file.read_text(encoding='utf-8-sig')
    except OSError as e:
        sys.exit(f'[错误] 读取类别文件失败：{classes_file}\n       原因：{e}')
    names = [ln.strip() for ln in raw.splitlines()]
    names = [n for n in names if n and not n.startswith('#')]
    if not names:
        sys.exit(f'[错误] 类别文件里没有任何有效类名：{classes_file}')
    print(f'[提示] 使用自定义类别表：{classes_file}（{len(names)} 类）')
    if len(names) != NUM_BEHAVIORS:
        eprint(f'[警告] 类别数量是 {len(names)}，与项目约定的 {NUM_BEHAVIORS} 类不一致。')
        eprint('       继续执行，但下游 train_behavior.py 可能按 15 类写死标签空间，需要留意。')
    return names


def class_index_map(class_names: Sequence[str]) -> Dict[str, int]:
    """类名 → 类别 id"""
    return {name: i for i, name in enumerate(class_names)}


def infer_video_name(image_rel: str) -> str:
    """
    从源图片路径推断"视频名"。

    规则：
      1. 图片所在目录名若不是通用目录名（images/Annotations/labels 之类），直接用作视频名；
      2. 否则回退用父目录的父目录名（典型结构：xxx/vid1/images/frame_000001.jpg → vid1）；
      3. 再不行就用图片文件名本身（去掉扩展名）。
    """
    parts = [p for p in re.split(r'[\\/]+', image_rel) if p and p != '.']
    if not parts:
        return 'video'
    if len(parts) >= 2:
        parent = parts[-2]
        if parent.lower() not in GENERIC_DIR_NAMES:
            return safe_name(parent)
        if len(parts) >= 3:
            return safe_name(parts[-3])
        return safe_name(parent)
    # 只有文件名，没有目录：尝试从文件名里猜（frame_000001 → 目录未知）
    return safe_name(parts[0].rsplit('.', 1)[0])


def frame_stem_to_index(stem: str) -> Optional[int]:
    """
    从图片文件名里解析帧号（frame_000001 → 1）。
    解析不出来返回 None（调用方自行决定命名策略）。
    """
    m = FRAME_RE.search(stem)
    if m:
        return int(m.group(1))
    nums = re.findall(r'\d+', stem)
    if nums:
        return int(nums[-1])
    return None


def bbox_to_yolo(x: float, y: float, w: float, h: float,
                 img_w: float, img_h: float) -> Optional[Tuple[float, float, float, float]]:
    """
    像素 xyxy + 图片尺寸 → 归一化 cx cy w h。
    尺寸非法或框退化时返回 None（该标注跳过）。
    """
    if img_w <= 0 or img_h <= 0:
        return None
    if w <= 0 or h <= 0:
        return None
    cx = (x + w / 2.0) / img_w
    cy = (y + h / 2.0) / img_h
    nw = w / img_w
    nh = h / img_h
    # 归一化后必须落在 0~1，超出说明坐标异常（多边形越界等），直接裁剪
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    nw = min(max(nw, 0.0), 1.0)
    nh = min(max(nh, 0.0), 1.0)
    if nw <= 0.0 or nh <= 0.0:
        return None
    return cx, cy, nw, nh


def poly_bbox(points: Sequence[Sequence[float]]) -> Optional[Tuple[float, float, float, float]]:
    """
    多边形/点集 → 外接矩形 (x, y, w, h)，左上角 + 宽高。
    点数不足 2 返回 None。
    """
    pts = [p for p in points if isinstance(p, (list, tuple)) and len(p) >= 2]
    if len(pts) < 2:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return None
    return x1, y1, w, h


# ---------------------------------------------------------------- 输出器


class YoloWriter:
    """
    把 (视频名, 帧号, [(cls, cx, cy, w, h), ...]) 累积起来，
    统一写到 dst/{视频名}/frame_%06d.txt。
    """

    def __init__(self, dst_root: Path, dry_run: bool) -> None:
        self.dst_root = dst_root
        self.dry_run = dry_run
        self.items: Dict[Tuple[str, int], List[Tuple[int, float, float, float, float]]] = {}
        self.class_counter: Counter = Counter()
        self.n_files = 0
        self.written = 0

    def add(self, video: str, frame_idx: int, boxes: List[Tuple[int, float, float, float, float]]) -> None:
        """登记一个文件的内容（同一文件多次 add 会合并）"""
        if not boxes:
            return
        key = (video, frame_idx)
        self.items.setdefault(key, []).extend(boxes)
        for b in boxes:
            self.class_counter[b[0]] += 1
        self.n_files += 1

    def flush(self) -> None:
        """把所有登记的内容写到磁盘（dry-run 时只统计不写）"""
        if self.dry_run:
            print(f'      --dry-run 生效，不写任何文件（共 {self.n_files} 个标注文件、'
                  f'{sum(self.class_counter.values())} 个目标框）')
            return
        for (video, frame_idx), boxes in sorted(self.items.items()):
            out_dir = self.dst_root / safe_name(video)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f'frame_{frame_idx:06d}.txt'
            lines = []
            for cls, cx, cy, w, h in boxes:
                lines.append(f'{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')
            out_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
            self.written += 1


# ---------------------------------------------------------------- COCO


def coco_category_maps(categories: List[dict], class_names: Sequence[str]) -> Tuple[Dict[int, int], str]:
    """
    建立 COCO category_id → 我们的类别 id 的映射。

    策略（按约定）：
      1. 先按 categories 里的 name 去类别名列表里查 index（最可靠）；
      2. 匹配不到的再按 id 匹配 —— 这里有 0-based / 1-based 的坑：
         若 categories 里出现 id=0，说明是 0-based，直接用 id；
         否则是 1-based（id=1 对应第 0 类），用 id-1。
         另外，若 categories 的 id 恰好是 0..N-1 的连续整数，也直接用 id。
    返回 (映射字典, 基准说明文字)。
    """
    name_to_idx = class_index_map(class_names)
    id_map: Dict[int, int] = {}

    # 1) 按 name 匹配
    for cat in categories:
        cid = cat.get('id')
        name = str(cat.get('name', '')).strip()
        if cid is None or not name:
            continue
        if name in name_to_idx:
            id_map[int(cid)] = name_to_idx[name]

    # 2) 判断 id 基准
    ids = sorted(int(c['id']) for c in categories if c.get('id') is not None)
    if ids and min(ids) == 0:
        base = 0
        base_desc = '0-based（categories 出现了 id=0，category_id 直接当标签号）'
    else:
        base = 1
        base_desc = '1-based（categories 最小 id != 0，category_id - 1 当标签号）'

    # 3) 未匹配的按 id 兜底
    for cid in ids:
        if cid in id_map:
            continue
        if base == 0:
            idx = cid
        else:
            idx = cid - 1
        if 0 <= idx < len(class_names):
            id_map[cid] = idx
    return id_map, base_desc


def convert_coco(src: Path, writer: YoloWriter, class_names: Sequence[str],
                 image_exts: Sequence[str]) -> Counter:
    """转换 COCO 标注；返回警告计数器"""
    warn: Counter = Counter()
    if src.is_file():
        json_files = [src]
    else:
        json_files = sorted(src.rglob('*.json'))
    if not json_files:
        sys.exit(f'[错误] 在 {src} 下没有找到任何 .json 文件（COCO 源应当是单个 json 或含 json 的目录）')

    ext_set = {e.lower().lstrip('.') for e in image_exts}
    img_index: Dict[str, dict] = {}     # file_name → image info
    img_by_id: Dict[int, dict] = {}

    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as e:
            eprint(f'[警告] 读取 JSON 失败，已跳过：{jf}（原因：{e}）')
            warn['json_read_fail'] += 1
            continue
        if not isinstance(data, dict) or 'annotations' not in data:
            eprint(f'[警告] JSON 结构不像 COCO（缺 annotations），已跳过：{jf}')
            warn['not_coco'] += 1
            continue
        for im in data.get('images', []) or []:
            fn = str(im.get('file_name', '')).replace('\\', '/')
            if not fn:
                continue
            img_index[fn] = im
            if im.get('id') is not None:
                img_by_id[int(im['id'])] = im
        categories = data.get('categories', []) or []
        id_map, base_desc = coco_category_maps(categories, class_names)
        print(f'      {jf.name}：{len(data.get("images", []) or [])} 图 / '
              f'{len(data.get("annotations", []) or [])} 标注 / 类别基准 {base_desc}')

        for ann in data.get('annotations', []) or []:
            img_id = ann.get('image_id')
            im = img_by_id.get(int(img_id)) if img_id is not None else None
            if im is None:
                warn['no_image'] += 1
                continue
            fn = str(im.get('file_name', '')).replace('\\', '/')
            img_w = float(im.get('width') or 0)
            img_h = float(im.get('height') or 0)
            if img_w <= 0 or img_h <= 0:
                warn['bad_size'] += 1
                continue

            cat_id = ann.get('category_id')
            if cat_id is None or int(cat_id) not in id_map:
                warn['unknown_category'] += 1
                continue
            cls = id_map[int(cat_id)]

            # 优先用 segmentation（多边形）求外接矩形，没有才用 bbox
            box: Optional[Tuple[float, float, float, float]] = None
            seg = ann.get('segmentation')
            if isinstance(seg, list) and seg:
                all_pts: List[List[float]] = []
                for poly in seg:
                    if isinstance(poly, (list, tuple)) and len(poly) >= 6:
                        # COCO 多边形是扁平的 [x1,y1,x2,y2,...]
                        all_pts.extend([[poly[i], poly[i + 1]] for i in range(0, len(poly) - 1, 2)])
                    elif isinstance(poly, (list, tuple)) and len(poly) >= 2:
                        # 兼容 [[x,y],...] 的写法
                        all_pts.extend([[p[0], p[1]] for p in poly if isinstance(p, (list, tuple)) and len(p) >= 2])
                box = poly_bbox(all_pts)
            if box is None:
                bbox = ann.get('bbox')
                if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                    bx, by, bw, bh = [float(v) for v in bbox[:4]]
                    box = (bx, by, bw, bh)
            if box is None:
                warn['no_box'] += 1
                continue

            yolo = bbox_to_yolo(box[0], box[1], box[2], box[3], img_w, img_h)
            if yolo is None:
                warn['bad_box'] += 1
                continue

            video = infer_video_name(fn)
            idx = frame_stem_to_index(Path(fn).stem)
            if idx is None:
                warn['no_frame_idx'] += 1
                continue
            writer.add(video, idx, [(cls, yolo[0], yolo[1], yolo[2], yolo[3])])

    return warn


# ---------------------------------------------------------------- VOC


def convert_voc(src: Path, writer: YoloWriter, class_names: Sequence[str],
                image_exts: Sequence[str]) -> Counter:
    """转换 Pascal VOC 标注；返回警告计数器"""
    warn: Counter = Counter()
    if src.is_file():
        xml_files = [src]
    else:
        xml_files = sorted(src.rglob('*.xml'))
    if not xml_files:
        sys.exit(f'[错误] 在 {src} 下没有找到任何 .xml 文件（VOC 源应当是含 XML 的目录）')

    name_to_idx = class_index_map(class_names)
    ext_set = {e.lower().lstrip('.') for e in image_exts}

    for xf in xml_files:
        try:
            tree = ET.parse(str(xf))
            root = tree.getroot()
        except (OSError, ET.ParseError) as e:
            eprint(f'[警告] 解析 XML 失败，已跳过：{xf}（原因：{e}）')
            warn['xml_read_fail'] += 1
            continue

        size_el = root.find('size')
        img_w = float(size_el.findtext('width', '0') or 0) if size_el is not None else 0.0
        img_h = float(size_el.findtext('height', '0') or 0) if size_el is not None else 0.0

        # 图片名：优先 <filename>，否则与 xml 同名找图片
        filename_el = root.find('filename')
        img_name = (filename_el.text or '').strip() if filename_el is not None else ''
        if not img_name:
            for ext in sorted(ext_set):
                cand = xf.with_suffix('.' + ext)
                if cand.is_file():
                    img_name = cand.name
                    break
            if not img_name:
                img_name = xf.stem + '.jpg'

        if img_w <= 0 or img_h <= 0:
            # 缺 size 就去读同名图片的实际尺寸
            real_w, real_h = read_image_size(src, xf, img_name, ext_set)
            img_w, img_h = real_w, real_h
            if img_w <= 0 or img_h <= 0:
                warn['bad_size'] += 1
                continue

        boxes: List[Tuple[int, float, float, float, float]] = []
        for obj in root.findall('object'):
            name_el = obj.find('name')
            name = (name_el.text or '').strip() if name_el is not None else ''
            if name not in name_to_idx:
                warn['unknown_class'] += 1
                continue
            cls = name_to_idx[name]
            bnd = obj.find('bndbox')
            if bnd is None:
                warn['no_box'] += 1
                continue
            try:
                xmin = float(bnd.findtext('xmin', '0') or 0)
                ymin = float(bnd.findtext('ymin', '0') or 0)
                xmax = float(bnd.findtext('xmax', '0') or 0)
                ymax = float(bnd.findtext('ymax', '0') or 0)
            except ValueError:
                warn['bad_box'] += 1
                continue
            # VOC 是 1-based 像素坐标，转 0-based；宽高 = max-min+1
            x = xmin - 1.0
            y = ymin - 1.0
            w = xmax - xmin + 1.0
            h = ymax - ymin + 1.0
            if w <= 0 or h <= 0:
                warn['bad_box'] += 1
                continue
            yolo = bbox_to_yolo(x, y, w, h, img_w, img_h)
            if yolo is None:
                warn['bad_box'] += 1
                continue
            boxes.append((cls, yolo[0], yolo[1], yolo[2], yolo[3]))

        video = infer_video_name(str(xf.relative_to(src)).replace('\\', '/'))
        idx = frame_stem_to_index(Path(img_name).stem)
        if idx is None:
            warn['no_frame_idx'] += 1
            continue
        writer.add(video, idx, boxes)

    return warn


# ---------------------------------------------------------------- LabelMe


def read_image_size(src: Path, anchor: Path, img_name: str,
                    ext_set: Sequence[str]) -> Tuple[float, float]:
    """
    在 src 目录里找同名图片并读它的实际尺寸（用于 LabelMe / VOC 缺尺寸时的 fallback）。
    找不到或读不出来返回 (0, 0)。
    """
    if cv2 is None:
        return 0.0, 0.0
    stem = Path(img_name).stem
    candidates: List[Path] = []
    for ext in sorted(ext_set):
        candidates.append(anchor.with_name(stem + '.' + ext))
        candidates.append(anchor.parent / img_name)
    for c in candidates:
        if c.is_file():
            img = cv2.imread(str(c))
            if img is not None:
                h, w = img.shape[:2]
                return float(w), float(h)
    # 再全局扫一遍 src
    try:
        for c in src.rglob(stem + '.*'):
            if c.suffix.lower().lstrip('.') in ext_set:
                img = cv2.imread(str(c))
                if img is not None:
                    h, w = img.shape[:2]
                    return float(w), float(h)
    except OSError:
        pass
    return 0.0, 0.0


def convert_labelme(src: Path, writer: YoloWriter, class_names: Sequence[str],
                    image_exts: Sequence[str]) -> Counter:
    """转换 LabelMe 标注；返回警告计数器"""
    warn: Counter = Counter()
    if src.is_file():
        json_files = [src]
    else:
        json_files = sorted(src.rglob('*.json'))
    if not json_files:
        sys.exit(f'[错误] 在 {src} 下没有找到任何 .json 文件（LabelMe 源应当是含 json 的目录）')

    name_to_idx = class_index_map(class_names)
    ext_set = {e.lower().lstrip('.') for e in image_exts}

    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as e:
            eprint(f'[警告] 读取 JSON 失败，已跳过：{jf}（原因：{e}）')
            warn['json_read_fail'] += 1
            continue
        if not isinstance(data, dict) or 'shapes' not in data:
            eprint(f'[警告] JSON 不像 LabelMe（缺 shapes），已跳过：{jf}')
            warn['not_labelme'] += 1
            continue

        img_path = str(data.get('imagePath') or '').replace('\\', '/')
        img_w = float(data.get('imageWidth') or 0)
        img_h = float(data.get('imageHeight') or 0)
        if img_w <= 0 or img_h <= 0:
            # 缺尺寸 → fallback 到目录里同名图片的实际尺寸，再不行用 1.0 并告警
            real_w, real_h = read_image_size(src, jf, img_path, ext_set)
            if real_w > 0 and real_h > 0:
                img_w, img_h = real_w, real_h
                warn['size_from_image'] += 1
            else:
                img_w = img_h = 1.0
                warn['size_missing'] += 1
                eprint(f'[警告] {jf} 缺少 imageWidth/imageHeight 且找不到同名图片，'
                       f'宽高按 1.0 处理（归一化结果可能失真）')

        boxes: List[Tuple[int, float, float, float, float]] = []
        for shape in data.get('shapes', []) or []:
            if not isinstance(shape, dict):
                continue
            label = str(shape.get('label', '')).strip()
            if label not in name_to_idx:
                warn['unknown_class'] += 1
                continue
            cls = name_to_idx[label]
            points = shape.get('points') or []
            shape_type = str(shape.get('shape_type') or 'polygon').strip().lower()

            box: Optional[Tuple[float, float, float, float]] = None
            if shape_type == 'circle':
                # points[0] 是圆心，points[1][0] 是半径
                if len(points) >= 2:
                    cx = float(points[0][0])
                    cy = float(points[0][1])
                    r = float(points[1][0])
                    if r > 0:
                        box = (cx - r, cy - r, 2 * r, 2 * r)
            elif shape_type == 'rectangle':
                # 两个对角点
                if len(points) >= 2:
                    x1, y1 = float(points[0][0]), float(points[0][1])
                    x2, y2 = float(points[1][0]), float(points[1][1])
                    box = (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
            else:
                # polygon（默认）：取所有 points 的外接矩形
                box = poly_bbox(points)

            if box is None:
                warn['bad_box'] += 1
                continue
            yolo = bbox_to_yolo(box[0], box[1], box[2], box[3], img_w, img_h)
            if yolo is None:
                warn['bad_box'] += 1
                continue
            boxes.append((cls, yolo[0], yolo[1], yolo[2], yolo[3]))

        # 视频名：优先用 imagePath 的父目录；imagePath 缺失时用 json 所在目录
        if img_path:
            video = infer_video_name(img_path)
        else:
            rel = str(jf.relative_to(src)).replace('\\', '/') if jf.is_relative_to(src) else jf.name
            video = infer_video_name(rel)
        idx = frame_stem_to_index(Path(img_path).stem if img_path else jf.stem)
        if idx is None:
            warn['no_frame_idx'] += 1
            continue
        writer.add(video, idx, boxes)

    return warn


# ---------------------------------------------------------------- 打印


def print_class_table(class_names: Sequence[str], counter: Counter) -> None:
    """打印每类样本数统计表（0 样本的类也列出）"""
    print('-' * 74)
    print('每类目标框统计')
    print('-' * 74)
    print(f'{"ID":<5}{"类别":<14}{"目标框数":>12}')
    for cid, name in enumerate(class_names):
        print(f'{cid:<5}{name:<14}{counter.get(cid, 0):>12}')
    unknown = sum(v for k, v in counter.items() if k < 0 or k >= len(class_names))
    if unknown:
        print(f'{"":<5}{"(越界类别)":<14}{unknown:>12}')
    print('-' * 74)
    print(f'{"合计":<19}{sum(counter.values()):>12}')


def print_warnings(warn: Counter) -> None:
    """打印警告统计"""
    if not warn:
        return
    print('-' * 74)
    print('警告统计（被跳过的数据）')
    print('-' * 74)
    desc = {
        'json_read_fail': 'JSON 读取失败',
        'xml_read_fail': 'XML 解析失败',
        'not_coco': 'JSON 结构不像 COCO',
        'not_labelme': 'JSON 结构不像 LabelMe',
        'no_image': '找不到对应 image',
        'unknown_category': '未知 category_id',
        'unknown_class': '类名不在类别表中',
        'bad_size': '图片宽高非法',
        'size_from_image': '宽高缺失（已从图片实际尺寸补齐）',
        'size_missing': '宽高缺失且找不到图片（按 1.0 处理）',
        'no_box': '标注缺少 bbox/points',
        'bad_box': '框坐标非法',
        'no_frame_idx': '文件名里解析不出帧号',
    }
    for k, v in warn.items():
        print(f'{desc.get(k, k):<34}{v:>10}')
    print('-' * 74)


# ---------------------------------------------------------------- 主流程


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='把 COCO / VOC / LabelMe 标注统一转换成 YOLO txt 格式',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''示例:
  python convert_label.py --src D:\\data\\coco\\instances.json --fmt coco
  python convert_label.py --src D:\\data\\voc --fmt voc
  python convert_label.py --src D:\\data\\labelme --fmt labelme --classes D:\\data\\classes.txt
  python convert_label.py --src D:\\data\\coco --fmt coco --dry-run
''')
    p.add_argument('--src', required=True, help='源标注根目录（COCO 可直接指向单个 json 文件）（必填）')
    p.add_argument('--dst', default=r'D:\huicha-project\data\labels\behavior',
                   help='输出根目录（默认 D:\\huicha-project\\data\\labels\\behavior）')
    p.add_argument('--fmt', choices=['coco', 'voc', 'labelme'], default='coco',
                   help='源标注格式（默认 coco）')
    p.add_argument('--classes', default=None,
                   help='类别名文件（每行一个类名）。不传则用内置的 15 类课堂行为')
    p.add_argument('--image-ext', default='jpg,jpeg,png,bmp',
                   help='推断图片名时尝试的扩展名，逗号分隔（默认 jpg,jpeg,png,bmp）')
    p.add_argument('--dry-run', action='store_true', help='只统计不写文件')
    return p


def main() -> None:
    args = build_parser().parse_args()

    src = Path(args.src).expanduser()
    if not src.exists():
        sys.exit(f'[错误] --src 指定的路径不存在：{src}')

    dst_root = Path(args.dst).expanduser()
    class_names = load_classes(Path(args.classes).expanduser() if args.classes else None)
    image_exts = [e.strip().lower().lstrip('.') for e in args.image_ext.split(',') if e.strip()]
    if not image_exts:
        sys.exit('[错误] --image-ext 不能为空')

    writer = YoloWriter(dst_root, args.dry_run)

    print(f'[1/3] 源格式：{args.fmt}    源路径：{src}')
    print(f'      输出目录：{dst_root}    类别数：{len(class_names)}')
    print(f'      图片扩展名候选：{",".join(image_exts)}')

    if args.fmt == 'coco':
        warn = convert_coco(src, writer, class_names, image_exts)
    elif args.fmt == 'voc':
        warn = convert_voc(src, writer, class_names, image_exts)
    else:
        warn = convert_labelme(src, writer, class_names, image_exts)

    print('[2/3] 写出标注文件 ...')
    writer.flush()
    print(f'      转换标注文件数：{writer.n_files}')
    if not args.dry_run:
        print(f'      实际写出文件数：{writer.written}')

    print('[3/3] 统计 ...')
    print_class_table(class_names, writer.class_counter)
    print_warnings(warn)
    print('完成。')


if __name__ == '__main__':
    main()
