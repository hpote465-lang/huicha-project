# -*- coding: utf-8 -*-
"""
make_calib_samples.py —— 生成 calibrate.py 的自测样本

用途
    从 backend 的 MockKeypointBackend 造一批 136 点关键点样本，
    存成 data/_selftest/calib/{视频名}/frame_%06d.npy，
    另给一部分样本写同名 .txt 标注（专注 / 走神），
    用来验证 calibrate.py 的「正负样本分位数法」与「纯分位数法」两条路径。

用法
    python D:\\huicha-project\\data\\_selftest\\make_calib_samples.py
"""
import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import shutil
from pathlib import Path

import numpy as np

ROOT = Path(r'D:\huicha-project')
sys.path.insert(0, str(ROOT / 'backend'))

from huicha.perception.keypoint import MockKeypointBackend  # noqa: E402

OUT = ROOT / 'data' / '_selftest' / 'calib'


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)

    # 视频组 1：全专注（无标注 → 走纯分位数法）
    g1 = OUT / 'attentive_only'
    g1.mkdir(parents=True, exist_ok=True)
    # 视频组 2：专注 + 走神（带标注 → 走正负样本分位数法）
    g2 = OUT / 'mixed_labeled'
    g2.mkdir(parents=True, exist_ok=True)

    backend = MockKeypointBackend(n_people=11, seed=20261027,
                                  frame_size=(720, 1280))
    for step in range(12):
        preds = backend.infer(np.zeros((720, 1280, 3), dtype=np.uint8))
        for pi, person in enumerate(preds):
            kp = np.asarray(person, dtype=np.float32)
            # 组 1：只放前 3 个人（模拟「都在认真听讲」）
            if pi < 3:
                np.save(str(g1 / f'frame_{step:06d}_{pi:02d}.npy'), kp)
            # 组 2：前 3 个专注、后 3 个走神
            if pi < 6:
                np.save(str(g2 / f'frame_{step:06d}_{pi:02d}.npy'), kp)
                label = '专注' if pi < 3 else '走神'
                (g2 / f'frame_{step:06d}_{pi:02d}.txt').write_text(
                    f'label: {label}\n', encoding='utf-8')

    n1 = len(list(g1.glob('*.npy')))
    n2 = len(list(g2.glob('*.npy')))
    print(f'已生成：{g1} → {n1} 个 .npy（无标注）')
    print(f'已生成：{g2} → {n2} 个 .npy + 同名 .txt 标注')


if __name__ == '__main__':
    main()
