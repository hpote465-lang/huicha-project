# -*- coding: utf-8 -*-
"""临时脚本：造自测假数据集给 split_dataset.py（验收用，验完删除）"""
import json
import random
from pathlib import Path

ROOT = Path(r'D:\huicha-project\data\_selftest\scripts_split')
BEH_DIR = ROOT / 'labels' / 'behavior'
BEH_DIR.mkdir(parents=True, exist_ok=True)

random.seed(7)

# vidA/vidB 属于 person_001（跨 2 个视频）；vidC 属于 person_002；vidD 属于 person_003
VIDS = {
    'vidA': ('person_001', 8),
    'vidB': ('person_001', 7),
    'vidC': ('person_002', 6),
    'vidD': ('person_003', 6),
}

person_map = {}
for vid, (pid, n) in VIDS.items():
    d = BEH_DIR / vid
    d.mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        fn = f'frame_{i:06d}.txt'
        # 一帧里 1~3 个目标，15 类都出现几次
        nobj = random.choice([1, 1, 2, 3])
        cls = random.sample(range(15), nobj)
        lines = []
        for c in cls:
            cx = round(random.uniform(0.2, 0.8), 6)
            cy = round(random.uniform(0.2, 0.8), 6)
            w = round(random.uniform(0.05, 0.2), 6)
            h = round(random.uniform(0.05, 0.3), 6)
            lines.append(f'{c} {cx} {cy} {w} {h}')
        (d / fn).write_text('\n'.join(lines) + '\n', encoding='utf-8')
        person_map[f'labels/behavior/{vid}/{fn}'] = pid

# 再写一份用 "视频名/文件名" 形式的 key，测试后缀匹配的宽容性（部分条目换成短 key）
out = {}
for k, v in person_map.items():
    if k.endswith('frame_000002.txt') and 'vidC' in k:
        out[f'vidC/frame_000002.txt'] = v   # 短 key
    else:
        out[k] = v
out['frame_000001.txt'] = 'person_003'   # 仅 basename 的 key（会被 vidA/vidB/vidC/vidD 的 basename 命中 -> vidA）

(ROOT / 'splits').mkdir(parents=True, exist_ok=True)
(ROOT / 'splits' / 'person_groups.json').write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')

print('生成完成:', ROOT)
print('样本数:', len(person_map))
