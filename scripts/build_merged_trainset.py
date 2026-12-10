# -*- coding: utf-8 -*-
"""
build_merged_trainset.py —— 把多个「已就绪」数据集合并成 train_behavior.py 的输入

用途
    ClaBehavior 与 SCB5 两个数据准备链路各自产出同构目录（labels/behavior、
    labels/keypoints、splits、frames），但 train_behavior.py 只接受**一个**根目录。
    本脚本把它们合并成一个可直接训练的目录，并用硬链接复用图片（不占额外空间）。

输入（每个源都必须具备）
    {src}/splits/{train,val,test}.txt      每行 labels/behavior/{子目录}/{stem}.txt
    {src}/labels/behavior/{子目录}/{stem}.txt     YOLO 标签
    {src}/labels/keypoints/{子目录}/{stem}.npy    [人数,136,3]
    frames/{子目录}/{stem}.jpg 或可推导的原图路径

    ★ scb5-ready 不含 frames/，其图片按 stem 规则反推：
        bowturn_{split}_{orig}  →  {scb5 根}/images/{split}/{orig}.jpg
      test 部分的图片来自 train（stratified_split 从 train 切出），所以 test 也查 images/train。

输出（默认 data/behavior-merged）
    labels/behavior/{子目录}/…、labels/keypoints/{子目录}/…、
    frames/{子目录}/…（硬链接）、splits/{train,val,test}.txt、merge_report.json

用法
    D:\\ETest5\\Python38\\python.exe scripts\\build_merged_trainset.py \
        --clabehavior data/clabehavior-ready \
        --scb5 data/scb5-ready --scb5-raw data/scb5/SCB_BowTurnHead_20250509/SCB5-Turn-Bow-Head-2024-9-17 \
        --out data/behavior-merged

    # 只合并其中一个
    D:\\ETest5\\Python38\\python.exe scripts\\build_merged_trainset.py --scb5 data/scb5-ready ...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

SPLITS = ('train', 'val', 'test')
BEHAVIORS = [
    '正常坐姿', '低头写字', '伸懒腰', '举右手低', '举左手低',
    '举右手高', '举左手高', '起立', '抬手', '右转身',
    '左转身', '右转头', '左转头', '上课睡觉', '严重低头',
]
#: bowturn_{split}_{orig}  —— 只匹配本项目的 scb5 命名
SCB5_STEM_RE = re.compile(r'^(?P<tag>bowturn|handrise)_(?P<split>train|val|test)_(?P<orig>.+)$')


def read_list(path: Path) -> list[str]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        s = line.strip()
        if s and not s.startswith('#'):
            out.append(s.replace('\\', '/'))
    return out


def split_paths(rel: str) -> tuple[str, str]:
    """labels/behavior/{sub}/{stem}.txt → (sub, stem)"""
    parts = rel.split('/')
    return parts[-2], Path(parts[-1]).stem


def link_or_copy(src: Path, dst: Path) -> str:
    """优先硬链接（同卷零成本），失败则复制。返回 'link' / 'copy' / 'skip'。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return 'skip'
    try:
        os.link(src, dst)
        return 'link'
    except OSError:
        shutil.copy2(src, dst)
        return 'copy'


def resolve_frame(src_root: Path, sub: str, stem: str,
                  scb5_raw: Path | None) -> Path | None:
    """
    找原图。先查 {src}/frames/{sub}/{stem}.jpg；
    找不到且是 scb5 命名，则按 stem 反推原始 images 目录。
    """
    direct = src_root / 'frames' / sub / f'{stem}.jpg'
    if direct.is_file():
        return direct
    if scb5_raw is None:
        return None
    m = SCB5_STEM_RE.match(stem)
    if not m:
        return None
    split = m.group('split')
    orig = m.group('orig')
    # test 的图片来自 train（stratified_split 从 train 切出）
    candidates = [scb5_raw / 'images' / split / f'{orig}.jpg']
    if split == 'test':
        candidates.append(scb5_raw / 'images' / 'train' / f'{orig}.jpg')
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def merge_one(out: Path, src_root: Path, scb5_raw: Path | None,
              report: dict) -> dict:
    """把一个源并入 out，返回该源的统计。"""
    stat = {'source': str(src_root), 'splits': {}, 'linked': 0, 'copied': 0,
            'frames_missing': 0, 'labels_missing': 0, 'keypoints_missing': 0}
    for split in SPLITS:
        rels = read_list(src_root / 'splits' / f'{split}.txt')
        out_lines = []
        class_counter: Counter = Counter()
        for rel in rels:
            sub, stem = split_paths(rel)
            lab_src = src_root / 'labels' / 'behavior' / sub / f'{stem}.txt'
            kp_src = src_root / 'labels' / 'keypoints' / sub / f'{stem}.npy'
            if not lab_src.is_file():
                stat['labels_missing'] += 1
                continue
            if not kp_src.is_file():
                stat['keypoints_missing'] += 1
                continue

            lab_dst = out / 'labels' / 'behavior' / sub / f'{stem}.txt'
            kp_dst = out / 'labels' / 'keypoints' / sub / f'{stem}.npy'
            if not lab_dst.exists():
                lab_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(lab_src, lab_dst)
            if not kp_dst.exists():
                kp_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(kp_src, kp_dst)

            for line in lab_src.read_text(encoding='utf-8').splitlines():
                p = line.split()
                if len(p) >= 5:
                    try:
                        class_counter[int(float(p[0]))] += 1
                    except ValueError:
                        pass

            frame_src = resolve_frame(src_root, sub, stem, scb5_raw)
            if frame_src is None:
                stat['frames_missing'] += 1
            else:
                how = link_or_copy(frame_src, out / 'frames' / sub / f'{stem}.jpg')
                if how == 'link':
                    stat['linked'] += 1
                elif how == 'copy':
                    stat['copied'] += 1

            out_lines.append(f'labels/behavior/{sub}/{stem}.txt')

        # ★ 必须**追加**而不是覆盖：多个源共用同一份 splits 文件，
        #   用 'w' 会让后一个源把前一个源的样本全部冲掉（曾导致 train 集只剩一类）。
        with (out / 'splits' / f'{split}.txt').open('a', encoding='utf-8') as fp:
            fp.write(''.join(l + '\n' for l in out_lines))
        stat['splits'][split] = {
            'images': len(out_lines),
            'targets': {BEHAVIORS[k]: int(v) for k, v in sorted(class_counter.items())
                        if 0 <= k < len(BEHAVIORS)},
        }
        report['totals'][split] += len(out_lines)
        for k, v in class_counter.items():
            if 0 <= k < len(BEHAVIORS):
                report['class_totals'][split][BEHAVIORS[k]] += int(v)
    return stat


def main() -> None:
    ap = argparse.ArgumentParser(
        description='合并 ClaBehavior / SCB5 就绪数据，产出 train_behavior.py 可直接使用的目录')
    ap.add_argument('--clabehavior', type=Path, default=None,
                    help='ClaBehavior 就绪目录（含 splits/ 与 labels/）')
    ap.add_argument('--scb5', type=Path, default=None,
                    help='SCB5 就绪目录（含 splits/ 与 labels/）')
    ap.add_argument('--scb5-raw', type=Path, default=None,
                    help='SCB5 原始解压根目录，用于反推图片路径（scb5 无 frames/ 时必填）')
    ap.add_argument('--out', type=Path, default=Path('data/behavior-merged'),
                    help='合并输出目录（默认 data/behavior-merged）')
    args = ap.parse_args()

    if not args.clabehavior and not args.scb5:
        ap.error('至少提供 --clabehavior 或 --scb5 之一')

    out = args.out.resolve()
    for sub in ('splits', 'labels/behavior', 'labels/keypoints', 'frames'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    # ★ 先清空旧划分文件：本次是「重建」，不是「增量追加」，
    #   否则上一次的残留会和本次结果混在一起。
    for split in SPLITS:
        (out / 'splits' / f'{split}.txt').write_text('', encoding='utf-8')

    report = {
        'output': str(out),
        'sources': [],
        'totals': {s: 0 for s in SPLITS},
        'class_totals': {s: Counter() for s in SPLITS},
        'notes': [
            '图片以硬链接复用，删除合并目录不会影响原始数据',
            'scb5 的 test 图片来自 images/train（分层划分从 train 切出）',
        ],
    }

    if args.clabehavior:
        st = merge_one(out, args.clabehavior.resolve(), None, report)
        report['sources'].append(st)
        print(f'[cla] {st["splits"]}', flush=True)
    if args.scb5:
        st = merge_one(out, args.scb5.resolve(),
                       args.scb5_raw.resolve() if args.scb5_raw else None, report)
        report['sources'].append(st)
        print(f'[scb5] {st["splits"]}  frames_missing={st["frames_missing"]}', flush=True)

    report['class_totals'] = {k: dict(v) for k, v in report['class_totals'].items()}
    all_cls: Counter = Counter()
    for s in SPLITS:
        all_cls.update(report['class_totals'][s])
    report['class_counts_all_splits'] = dict(sorted(all_cls.items()))
    report['imbalance_ratio'] = round(max(all_cls.values()) / min(all_cls.values()), 3) \
        if all_cls else 0.0

    # ★ 合并后的自检：训练集必须同时含有多个来源与多个类别。
    #   若某个源被覆盖掉，这里会直接报错，避免带着「只有一类」的划分去训练。
    train_subs = set()
    for rel in read_list(out / 'splits' / 'train.txt'):
        sub, _stem = split_paths(rel)
        train_subs.add(sub)
    report['train_subdirs'] = sorted(train_subs)
    train_classes = set(report['class_totals']['train'].keys())
    report['train_classes'] = sorted(train_classes)
    if len(train_subs) < len(report['sources']):
        raise SystemExit(
            f'[错误] 合并后 train 划分的来源子目录只有 {sorted(train_subs)}，'
            f'少于 {len(report["sources"])} 个源 —— 合并逻辑有问题，已中止。')
    if len(train_classes) < 2:
        raise SystemExit(
            f'[错误] 合并后 train 集只有 {train_classes} 一类，'
            '无法训练多分类模型（sklearn 会直接报错）。已中止。')

    (out / 'merge_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print('')
    print('合并完成：', out)
    for s in SPLITS:
        print(f'  {s}: {report["totals"][s]} 图')
    print('  类别合计：', report['class_counts_all_splits'])
    print('  最大/最小类样本比：', report['imbalance_ratio'])
    print('  报告：', out / 'merge_report.json')


if __name__ == '__main__':
    main()