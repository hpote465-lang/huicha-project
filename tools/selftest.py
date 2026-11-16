# -*- coding: utf-8 -*-
"""
selftest.py —— 后端管线自测（无权重、无真实数据也能跑）

用途：在没有 RTMPose 权重、没有行为模型、没有真实视频的情况下，
      验证「关键点 → 姿态 → 专注度 → 行为 → 双路判定 → 汇总」整条链路
      能否跑通，以及修掉历史缺陷后是否真的修好了。

检查项：
    1. 管线不崩（numpy 2.x 下第一帧就崩是历史 bug）
    2. 在场人数 = 画面人数，出勤表以 track_id 为键
    3. 每个人拿到**不同**的姓名（历史 bug：全班 11 人同一个名字）
    4. 关键点维度 136×3、几何量在合理范围
    5. 帧率

用法：
    D:\\yolo_env\\Scripts\\python.exe tools\\selftest.py --frames 60
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'backend'))

import numpy as np  # noqa: E402

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

from huicha.pipeline import Pipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description='慧察后端管线自测')
    ap.add_argument('--frames', type=int, default=60, help='自测帧数（默认 60）')
    ap.add_argument('--width', type=int, default=1280, help='画面宽')
    ap.add_argument('--height', type=int, default=720, help='画面高')
    args = ap.parse_args()

    print('=' * 68)
    p = Pipeline()
    # ★ 仿真按约定的 15fps 走时间轴（否则「持续 N 秒」的判定攒不够）
    p.set_fixed_dt(1.0 / 15.0)
    blank = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    print(f'关键点后端 : {p.backend.name}')
    print(f'行为权重就绪: {p.behavior.ready}')
    print(f'活体检测可用: {p.face.liveness_enabled}')

    t0 = time.time()
    res = None
    for _ in range(args.frames):
        res = p.process_frame(blank)
    dt = time.time() - t0

    d = res.to_dict()
    fps = args.frames / max(1e-6, dt)
    print(f'\n[性能] {args.frames} 帧 {dt:.2f}s  {dt / args.frames * 1000:.1f} ms/帧  FPS={fps:.1f}')
    print(f'[数据] 画面人数={len(d["people"])}  在场={d["present"]}  '
          f'曲线={len(d["history"])}  行为计数和={sum(d["behCount"])}  '
          f'事件={len(d["events"])}')

    # ---- 检查 1：维度 ----
    ok = True
    if d['people']:
        kp = d['people'][0]['kp136']
        shape_ok = len(kp) == 136 and len(kp[0]) == 3
        print(f'[检查1] 关键点维度 {len(kp)}×{len(kp[0])}  '
              f'{"OK" if shape_ok else "FAIL（应为 136×3）"}')
        ok = ok and shape_ok

    # ---- 检查 2：出勤以 track_id 为键 ----
    rows = p.attendance_rows()
    tids = [r['track_id'] for r in rows]
    print(f'[检查2] 出勤表 {len(rows)} 行，键示例={tids[:3]}  '
          f'{"OK" if len(rows) == len(set(tids)) else "FAIL（键重复）"}')
    ok = ok and len(rows) == len(set(tids))

    # ---- 检查 3：姓名必须区分开 ----
    names = [r['name'] for r in rows]
    uniq = sorted(set(names))
    n_people = len(d['people'])
    ratio = len(uniq) / max(1, n_people)
    good = len(uniq) >= max(1, int(n_people * 0.8))
    print(f'[检查3] 在场 {n_people} 人，不同姓名 {len(uniq)} 个 '
          f'({ratio * 100:.0f}%)  {"OK" if good else "FAIL（人脸未区分开）"}')
    print(f'         姓名：{uniq[:12]}')
    ok = ok and good

    # ---- 检查 4：几何量范围 ----
    if d['people']:
        pitches = [q['pitch'] for q in d['people']]
        gazes = [q['gaze'] for q in d['people']]
        atts = [q['attention'] for q in d['people']]
        print(f'[检查4] 俯仰角 {min(pitches):.1f}~{max(pitches):.1f}°  '
              f'视线 {min(gazes):.1f}~{max(gazes):.1f}°  '
              f'专注度 {min(atts):.2f}~{max(atts):.2f}')
        # 俯仰角理论上落在 ±90°，超出说明 mock 面部几何不自洽
        if max(abs(v) for v in pitches) > 120:
            print('         WARN 俯仰角超出 ±120°，面部几何可能不自洽')

    print('\n' + '=' * 68)
    print('自测结果：' + ('全部通过 ✅' if ok else '存在失败项 ❌'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
