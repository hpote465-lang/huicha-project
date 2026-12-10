# -*- coding: utf-8 -*-
"""
diagnose_domain_shift.py —— 合并多来源行为数据前的**必做**体检

为什么需要这个脚本
    2026-12-10 尝试把 SCB-Dataset 的「严重低头」(BowHead) 并入 ClaBehavior 训练的
    三类模型，结果原三类 Top-1 从 97.09% 掉到 88.37%。
    根因不是数据质量、不是类别不平衡、也不是特征维度不够，而是**域偏移**：
    用 56 维特征去区分「样本来自哪个数据集」，5 折交叉验证准确率高达 **90.8%**
    （随机猜测 50%）。模型学到的是「这是 SCB 的图」而不是「这是低头行为」。

    只要两个来源的成像分布能被特征轻易区分，合并训练就一定会退化，
    而且退化会以「准确率看起来还行，少数类召回崩掉」的形式出现，极难察觉。

怎么用
    # 1) 合并前先体检（--labels/--keypoints/--frames 指向合并目录）
    D:\\ETest5\\Python38\\python.exe scripts\\diagnose_domain_shift.py \
        --merged-root data/behavior-merged

    # 2) 若体检不通过（源可区分度 > 0.75），不要合并；
    #    改用：同源数据扩充 / 先做域适应 / 分场景独立模型。

判定标准
    源可区分度 < 0.70  → 可合并
    0.70 ~ 0.85         → 可合并但必须做类平衡 + 逐类召回验收
    > 0.85              → **禁止合并**，存在严重域偏移
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_behavior import (BEHAVIORS, KP_56_INDICES, build_dataset,  # noqa: E402
                            DatasetStats, keypoint_path_for, label_path_for,
                            load_keypoints, parse_yolo_labels)


def source_of(rel: str) -> str:
    """样本路径的倒数第二段就是来源子目录（clabehavior / scb5 / ...）。"""
    parts = rel.replace('\\', '/').split('/')
    return parts[-2] if len(parts) >= 2 else 'unknown'


def main() -> int:
    ap = argparse.ArgumentParser(
        description='合并多来源行为数据前的域偏移体检')
    ap.add_argument('--merged-root', type=Path, default=Path('data/behavior-merged'),
                    help='合并后的数据根目录（需含 splits/ labels/ frames/）')
    ap.add_argument('--split', default='train', help='用哪个划分做体检（默认 train）')
    ap.add_argument('--out', type=Path, default=None, help='诊断报告 JSON 输出路径')
    args = ap.parse_args()

    root = args.merged_root.resolve()
    stats = DatasetStats()
    src_labels: list[str] = []
    X, y = build_dataset(root / 'splits', root / 'labels' / 'behavior',
                         root / 'labels' / 'keypoints', root / 'frames',
                         args.split, 0.3, stats, source_out=src_labels)
    if len(y) == 0:
        print('[错误] 没能从合并目录读到样本', file=sys.stderr)
        return 1
    # ★ source_out 是**逐人**级别，与 X/y 一一对应（不是逐图级别）。

    sources = sorted(set(src_labels))
    print('=== 合并数据体检：%s（%s 划分）===' % (root, args.split))
    print('  样本 %d，来源：%s' % (len(y), sources))
    for s in sources:
        idx = [i for i, v in enumerate(src_labels) if v == s]
        cls = Counter(int(y[i]) for i in idx)
        print('    %-14s n=%-6d 类别=%s' % (
            s, len(idx), {BEHAVIORS[k]: v for k, v in sorted(cls.items())
                           if k < len(BEHAVIORS)}))

    if len(sources) < 2:
        print('\n  只有一个来源，无需域偏移体检。')
        return 0

    # 域偏移强度：用特征区分来源
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print('[错误] 需要 sklearn（训练环境 D:\\yolo_env\\Scripts\\python.exe）',
              file=sys.stderr)
        return 2

    y_src = np.asarray([sources.index(s) for s in src_labels], dtype=np.int64)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.3, max_iter=2000)
    scores = cross_val_score(clf, sc.transform(X), y_src, cv=5, scoring='accuracy')
    sep = float(scores.mean())

    print('\n=== 域偏移强度 ===')
    print('  用 56 维特征区分「样本来自哪个来源」5 折交叉验证准确率 = %.3f' % sep)
    print('  （随机猜测 = %.3f）' % (1.0 / len(sources)))
    if sep > 0.85:
        verdict = '禁止合并：严重域偏移，模型会学成像分布而非行为'
    elif sep > 0.70:
        verdict = '谨慎合并：必须做类平衡，并逐类验收召回，不能只看总准确率'
    else:
        verdict = '可以合并：域偏移在可接受范围'
    print('  判定：%s' % verdict)

    # 类不平衡
    counts = Counter(int(v) for v in y)
    ratio = max(counts.values()) / max(1, min(counts.values()))
    print('\n=== 类不平衡 ===')
    print('  各类样本：%s' % {BEHAVIORS[k]: v for k, v in sorted(counts.items())
                           if k < len(BEHAVIORS)})
    print('  最大/最小类比 = %.1f' % ratio)
    if ratio > 20:
        print('  → 训练必须加 --balance resample，且验收要看逐类召回')

    report = {
        'merged_root': str(root),
        'split': args.split,
        'n_samples': int(len(y)),
        'sources': sources,
        'source_class_counts': {
            s: {BEHAVIORS[k]: int(v) for k, v in sorted(
                Counter(int(y[i]) for i, lab in enumerate(src_labels) if lab == s).items())
                if k < len(BEHAVIORS)}
            for s in sources},
        'domain_separability': round(sep, 4),
        'domain_verdict': verdict,
        'class_counts': {BEHAVIORS[k]: int(v) for k, v in sorted(counts.items())
                         if k < len(BEHAVIORS)},
        'imbalance_ratio': round(float(ratio), 3),
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                            encoding='utf-8')
        print('\n  报告已保存：%s' % args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
