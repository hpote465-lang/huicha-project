# -*- coding: utf-8 -*-
"""
prepare_scb5.py —— 把 SCB-Dataset 的 YOLO 子包转成慧察训练输入

用途
    读取 SCB-Dataset 中带 YOLO 检测标注的子包（Handrise-Read-write、BowTurnHead），
    做「类别映射 → 真实 RTMW 姿态推理 → 转慧察自定义 136 点 → 分层划分」，
    产出与 ClaBehavior 链路同构的训练数据，供 scripts/train_behavior.py 使用。

输入
    --handrise-root  SCB5-Handrise-Read-write-2024-9-17 解压后的根目录（可选）
    --bowturn-root   SCB_BowTurnHead_20250509 解压后的根目录（可选）
    两者至少给一个。每个根目录下需有 images/{train,val} 与 labels/{train,val}。

输出（默认 data/scb5-ready）
    labels/behavior/scb5/{stem}.txt       慧察行为 ID 的 YOLO 框
    labels/keypoints/scb5/{stem}.npy      [人数, 136, 3] 真实 RTMW 关键点
    splits/{train,val,test}.txt           每行一个 labels/behavior 相对路径
    prepare_report.json                   来源、映射、排除原因、清洗统计

类别映射（只映射无歧义标签，绝不伪造方向或手势高低）
    hand-raising -> 8  抬手
    write        -> 1  低头写字
    BowHead      -> 14 严重低头
    read         -> 排除（15 类里没有「阅读」）
    TurnHead     -> 排除（要分左/右转头 11/12 必须先有方向判定，不能靠猜）
    其余标签       -> 排除并在报告里计数

用法
    D:\\ETest5\\Python38\\python.exe scripts\\prepare_scb5.py \
        --handrise-root data/scb5/SCB5-Handrise-Read-write-2024-9-17 \
        --bowturn-root  data/scb5/SCB_BowTurnHead_20250509 \
        --out data/scb5-ready

    冒烟测试先加 --limit-per-image 2 减少推理量。

★ 解释器注意：本脚本需要 rtmlib + onnxruntime，这两个包装在
  D:\\ETest5\\Python38\\python.exe 里（训练解释器 D:\\yolo_env 没有 rtmlib）。
  推理出的关键点与训练环境无关，因此用 ETest5 跑本脚本、用 yolo_env 跑
  train_behavior.py 不受影响。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import cv2
import numpy as np

from huicha.common.types import BEHAVIORS  # noqa: E402
from huicha.perception.rtmw import (  # noqa: E402
    DEFAULT_POSE, rtmw133_to_huicha136)

#: SCB5 原始标签 → 慧察行为 ID。None 表示明确排除。
LABEL_MAP = {
    'hand-raising': 8,
    'write': 1,
    'BowHead': 14,
}
#: 记录排除原因，报告里必须出现，避免「悄悄丢数据」。
EXCLUDE_REASON = {
    'read': '15 类中没有「阅读」，强行并入任一类都会污染标签',
    'TurnHead': '要区分左/右转头(11/12)必须先做方向判定，不能按单标签平摊',
}
#: 未在映射表里出现的标签统一记为「未映射」。
UNMAPPED_REASON = '不在慧察 15 类行为映射表中'

MIN_SIDE = 4.0          # 小于 4px 的框视为无效
MIN_IOU_DUP = 0.98      # 同图同类几乎重合的框去重（SCB 存在重复标注）


def load_classes(yaml_path: Path, fallback: list[str]) -> list[str]:
    """从子包 yaml 读 names；读不到就用调用方给的兜底顺序。"""
    if not yaml_path.is_file():
        return fallback
    try:
        text = yaml_path.read_text(encoding='utf-8', errors='ignore')
    except OSError:
        return fallback
    for line in text.splitlines():
        line = line.strip()
        if not line.lower().startswith('names'):
            continue
        _, _, raw = line.partition(':')
        raw = raw.strip()
        if raw.startswith('[') and raw.endswith(']'):
            items = [s.strip().strip('\'"') for s in raw[1:-1].split(',')]
            items = [s for s in items if s]
            if items:
                return items
    return fallback


def discover_splits(root: Path) -> dict[str, tuple[Path, Path]]:
    """返回 {split: (images_dir, labels_dir)}，只收录两者都存在的 split。"""
    found = {}
    for split in ('train', 'val', 'test'):
        img = root / 'images' / split
        lab = root / 'labels' / split
        if img.is_dir() and lab.is_dir():
            found[split] = (img, lab)
    return found


def parse_yolo_label(path: Path, num_classes: int) -> list[tuple[int, float, float, float, float]]:
    """读 YOLO 标签，返回 (cls, cx, cy, w, h) 归一化原值。"""
    if not path.is_file():
        return []
    rows = []
    try:
        text = path.read_text(encoding='utf-8', errors='ignore')
    except OSError:
        return []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            continue
        if cls < 0 or cls >= num_classes:
            continue
        rows.append((cls, cx, cy, w, h))
    return rows


def iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def collect(args) -> tuple[list[dict], dict]:
    """扫描所有来源，产出「图片 + 已映射框」列表，并统计清洗情况。"""
    sources = []
    if args.handrise_root:
        sources.append(('handrise', args.handrise_root.resolve(),
                        ['hand-raising', 'read', 'write']))
    if args.bowturn_root:
        sources.append(('bowturn', args.bowturn_root.resolve(),
                        ['BowHead', 'TurnHead']))

    stats = {
        'excluded_label_counts': Counter(),
        'unmapped_label_counts': Counter(),
        'dropped_small_box': 0,
        'dropped_out_of_bounds': 0,
        'dropped_duplicate_box': 0,
        'images_without_target': 0,
        'images_total': 0,
    }
    samples: list[dict] = []

    for tag, root, fallback_names in sources:
        if not root.is_dir():
            raise SystemExit(f'来源目录不存在：{root}')
        yaml_path = next(iter(sorted(root.glob('*.yaml'))), None)
        names = load_classes(yaml_path, fallback_names) if yaml_path else fallback_names
        splits = discover_splits(root)
        if not splits:
            raise SystemExit(
                f'{root} 下没找到 images/{{train,val}} + labels/{{train,val}}，'
                '请确认解压层级（zip 里通常还套一层同名目录）')
        print(f'[{tag}] classes={names} splits={sorted(splits)}', flush=True)

        for split, (img_dir, lab_dir) in sorted(splits.items()):
            taken_in_split = 0
            for img_path in sorted(img_dir.iterdir()):
                if img_path.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.bmp'):
                    continue
                if args.limit_images and taken_in_split >= args.limit_images:
                    break
                stats['images_total'] += 1
                image = cv2.imread(str(img_path))
                if image is None:
                    continue
                height, width = image.shape[:2]
                rows = parse_yolo_label(lab_dir / f'{img_path.stem}.txt', len(names))
                kept: list[tuple[int, list[float]]] = []
                seen: list[list[float]] = []
                for cls, cx, cy, w, h in rows:
                    label = names[cls] if cls < len(names) else f'class{cls}'
                    target = LABEL_MAP.get(label)
                    if target is None:
                        if label in EXCLUDE_REASON:
                            stats['excluded_label_counts'][label] += 1
                        else:
                            stats['unmapped_label_counts'][label] += 1
                        continue
                    x1 = (cx - w / 2) * width
                    y1 = (cy - h / 2) * height
                    x2 = (cx + w / 2) * width
                    y2 = (cy + h / 2) * height
                    x1, y1 = max(0.0, x1), max(0.0, y1)
                    x2, y2 = min(float(width), x2), min(float(height), y2)
                    if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
                        stats['dropped_small_box'] += 1
                        continue
                    if x2 <= x1 or y2 <= y1:
                        stats['dropped_out_of_bounds'] += 1
                        continue
                    box = [x1, y1, x2, y2]
                    if any(iou_xyxy(box, prev) >= MIN_IOU_DUP for prev in seen):
                        stats['dropped_duplicate_box'] += 1
                        continue
                    seen.append(box)
                    kept.append((target, box))
                if not kept:
                    stats['images_without_target'] += 1
                    continue
                if args.limit_per_image > 0:
                    kept = kept[:args.limit_per_image]
                stem = f'{tag}_{split}_{img_path.stem}'
                samples.append({
                    'stem': stem,
                    'source': tag,
                    'split': split,
                    'image_path': str(img_path),
                    'image_size': [width, height],
                    'boxes': kept,
                })
                taken_in_split += 1
    return samples, stats


def stratified_split(samples: list[dict], seed: int, test_ratio: float = 0.2) -> dict[str, list[dict]]:
    """
    按图片分层划分。已有 val 的样本进 val，train 样本再切一份 test，
    保证同一个来源的每类都尽量在 test 里出现，且同图不跨集。
    """
    rng = random.Random(seed)
    by_split = defaultdict(list)
    for s in samples:
        by_split[s['split']].append(s)

    train_pool = by_split.get('train', [])
    groups: dict[str, list[dict]] = defaultdict(list)
    for s in train_pool:
        labels = {b[0] for b in s['boxes']}
        key = str(min(labels))
        groups[key].append(s)

    train, test = [], []
    for _, rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: r['stem'])
        rng.shuffle(rows)
        n_test = max(1, round(len(rows) * test_ratio)) if len(rows) > 1 else 0
        test.extend(rows[:n_test])
        train.extend(rows[n_test:])

    val = by_split.get('val', [])
    return {
        'train': sorted(train, key=lambda r: r['stem']),
        'val': sorted(val, key=lambda r: r['stem']),
        'test': sorted(by_split.get('test', []) + test, key=lambda r: r['stem']),
    }


def class_counts(rows: list[dict]) -> dict[str, int]:
    counter = Counter()
    for row in rows:
        for target, _ in row['boxes']:
            counter[target] += 1
    return {BEHAVIORS[k]: int(v) for k, v in sorted(counter.items())}


def main() -> None:
    parser = argparse.ArgumentParser(
        description='把 SCB-Dataset YOLO 子包转成慧察三类训练输入（真实 RTMW 姿态）')
    parser.add_argument('--handrise-root', type=Path, default=None,
                        help='SCB5-Handrise-Read-write-2024-9-17 解压后的根目录')
    parser.add_argument('--bowturn-root', type=Path, default=None,
                        help='SCB_BowTurnHead_20250509 解压后的根目录')
    parser.add_argument('--out', type=Path,
                        default=Path('data/scb5-ready'),
                        help='输出目录（默认 data/scb5-ready）')
    parser.add_argument('--limit-per-image', type=int, default=0,
                        help='每张图最多保留几个人（0=不限，冒烟测试可设 2）')
    parser.add_argument('--limit-images', type=int, default=0,
                        help='每类最多处理多少张图（0=不限，冒烟测试可设 20）')
    parser.add_argument('--seed', type=int, default=20261208, help='划分随机种子')
    parser.add_argument('--model-url', default=DEFAULT_POSE,
                        help='RTMW ONNX 模型 URL（默认 Cocktail14，与本项目在线链路一致）')
    args = parser.parse_args()

    if not args.handrise_root and not args.bowturn_root:
        parser.error('至少提供 --handrise-root 或 --bowturn-root 之一')

    out = args.out.resolve()
    for sub in ('labels/behavior/scb5', 'labels/keypoints/scb5', 'splits'):
        (out / sub).mkdir(parents=True, exist_ok=True)

    samples, stats = collect(args)
    if not samples:
        raise SystemExit('没有收集到任何可用样本，请检查类别映射与标注目录')

    splits = stratified_split(samples, args.seed)
    for name, rows in splits.items():
        (out / 'splits' / f'{name}.txt').write_text(
            ''.join(f'labels/behavior/scb5/{r["stem"]}.txt\n' for r in rows),
            encoding='utf-8')

    print('加载真实 RTMW-133 姿态模型…', flush=True)
    from rtmlib import RTMPose
    model = RTMPose(args.model_url, model_input_size=(192, 256),
                    backend='onnxruntime', device='cpu')

    started = time.time()
    done_people = 0
    for split, rows in splits.items():
        for index, row in enumerate(rows, 1):
            stem = row['stem']
            label_path = out / 'labels/behavior/scb5' / f'{stem}.txt'
            kp_path = out / 'labels/keypoints/scb5' / f'{stem}.npy'
            image = cv2.imread(row['image_path'])
            if image is None:
                raise SystemExit(f'无法读取图片：{row["image_path"]}')
            height, width = image.shape[:2]
            boxes = [b for _, b in row['boxes']]
            lines = []
            for target, (x1, y1, x2, y2) in row['boxes']:
                cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
                lines.append(f'{target} {cx:.8f} {cy:.8f} '
                             f'{(x2 - x1) / width:.8f} {(y2 - y1) / height:.8f}\n')
            label_path.write_text(''.join(lines), encoding='utf-8')

            if kp_path.exists():
                cached = np.load(kp_path, allow_pickle=False)
                if cached.shape == (len(boxes), 136, 3):
                    done_people += len(boxes)
                    continue
            keypoints, scores = model(image, boxes)
            people = np.stack([
                rtmw133_to_huicha136(np.asarray(k, dtype=np.float32),
                                     np.asarray(s, dtype=np.float32),
                                     np.asarray(b, dtype=np.float32))
                for k, s, b in zip(keypoints, scores, boxes)])
            np.save(kp_path, people.astype(np.float32))
            done_people += len(boxes)
            if index % 20 == 0 or index == len(rows):
                print(f'{split}: {index}/{len(rows)} images, people={done_people}, '
                      f'elapsed={time.time() - started:.1f}s', flush=True)

    report = {
        'source': 'https://github.com/Whiffe/SCB-dataset',
        'mirror': 'https://hf-mirror.com/datasets/wintonYF/SCB-Dataset',
        'citation': 'arXiv:2304.02488',
        'license': '仅供学术研究/个人学习/非商用；商用须书面授权',
        'pose_model': args.model_url,
        'pose_keypoints': '真实 RTMW-133 推理结果，转换为慧察自定义 136 点顺序',
        'label_map': {k: {'id': v, 'name': BEHAVIORS[v]}
                      for k, v in LABEL_MAP.items()},
        'excluded_labels': {k: {'reason': v, 'count': int(stats['excluded_label_counts'][k])}
                            for k, v in EXCLUDE_REASON.items()},
        'unmapped_labels': dict(stats['unmapped_label_counts']),
        'cleaning': {
            'dropped_small_box': stats['dropped_small_box'],
            'dropped_out_of_bounds': stats['dropped_out_of_bounds'],
            'dropped_duplicate_box': stats['dropped_duplicate_box'],
            'images_total': stats['images_total'],
            'images_without_target': stats['images_without_target'],
        },
        'splits': {name: {'images': len(rows), 'people': sum(len(r['boxes']) for r in rows),
                          'classes': class_counts(rows)}
                   for name, rows in splits.items()},
        'total_pose_people': done_people,
        'capability_boundary': (
            '本次只新增「抬手 8 / 低头写字 1 / 严重低头 14」三类样本；'
            'TurnHead 未映射为左/右转头，read 未映射。'
            '不构成对完整 15 类的支持声明。'),
    }
    (out / 'prepare_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()