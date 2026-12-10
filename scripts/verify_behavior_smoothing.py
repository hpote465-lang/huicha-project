# -*- coding: utf-8 -*-
"""
verify_behavior_smoothing.py —— 用真实视频逐人记录量化行为平滑效果

输入
    JSON 数组，每项至少包含 frame、track、behavior 三个字段；
    可按 diagnosis 工具导出的格式直接使用。

输出
    打印并保存每条轨迹的原始/平滑后切换次数、总下降比例与行为计数。
    只衡量标签振荡，不代表识别准确率。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

from huicha.decision.temporal import BehaviorSmoother  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description='量化行为时序平滑前后的标签切换次数')
    ap.add_argument('--input', type=Path,
                    default=ROOT / 'reports' / 'stand_diagnosis.json',
                    help='真实逐人行为记录 JSON')
    ap.add_argument('--report', type=Path,
                    default=ROOT / 'reports' / 'behavior_smoothing_check.json',
                    help='输出报告路径')
    ap.add_argument('--window', type=int, default=5, help='滑动窗口大小')
    ap.add_argument('--min-votes', type=int, default=3, help='切换所需最小票数')
    ap.add_argument('--min-dwell', type=int, default=3, help='两次切换的最小间隔帧数')
    args = ap.parse_args()

    rows = json.loads(args.input.read_text(encoding='utf-8'))
    by_track = defaultdict(list)
    for row in rows:
        by_track[str(row['track'])].append(row)

    per_track = {}
    raw_counts, smooth_counts = Counter(), Counter()
    raw_total, smooth_total = 0, 0
    for track, items in sorted(by_track.items()):
        items.sort(key=lambda x: int(x['frame']))
        raw = [int(x['behavior']) for x in items]
        smoother = BehaviorSmoother(window=args.window,
                                    min_votes=args.min_votes,
                                    min_dwell=args.min_dwell)
        smoothed = [smoother.update(track, x) for x in raw]
        raw_flips = sum(a != b for a, b in zip(raw, raw[1:]))
        smooth_flips = sum(a != b for a, b in zip(smoothed, smoothed[1:]))
        raw_total += raw_flips
        smooth_total += smooth_flips
        raw_counts.update(raw)
        smooth_counts.update(smoothed)
        per_track[track] = {
            'samples': len(raw), 'raw_flips': raw_flips,
            'smoothed_flips': smooth_flips,
        }
        print('%s: %d -> %d 次切换' % (track, raw_flips, smooth_flips))

    reduction = (raw_total - smooth_total) / max(raw_total, 1) * 100
    report = {
        'input': str(args.input),
        'samples': len(rows),
        'parameters': {'window': args.window, 'min_votes': args.min_votes,
                       'min_dwell': args.min_dwell},
        'raw_flips': raw_total,
        'smoothed_flips': smooth_total,
        'flip_reduction_percent': round(reduction, 2),
        'raw_behavior_counts': dict(raw_counts),
        'smoothed_behavior_counts': dict(smooth_counts),
        'per_track': per_track,
        'note': '只衡量逐帧标签振荡，不是经过真值验证的识别准确率提升。',
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding='utf-8')
    print('总计：%d -> %d，减少 %.1f%%' % (raw_total, smooth_total, reduction))
    print('报告：%s' % args.report)
    return 0


if __name__ == '__main__':
    sys.exit(main())
