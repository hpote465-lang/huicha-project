# -*- coding: utf-8 -*-
"""
test_dispersion.py —— 注意力分散双路判定的行为测试

验证三件事（都是真实踩过的坑）：
    1. 视线偏移超过门限并持续够久 → 触发事件
    2. 专注度持续低于门限超过 low_duration → 触发事件
    3. ★ 条件恢复后累计量必须回落，
       否则学生触发一次就永远被判为注意力分散

用法：
    D:\\yolo_env\\Scripts\\python.exe tools\\test_dispersion.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'backend'))

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

from huicha.decision.dispersion import DispersionDetector  # noqa: E402
from huicha.decision.state import StateHub  # noqa: E402

OK, BAD = 'OK  ', 'FAIL'
results = []


def check(name: str, ok: bool, detail: str = '') -> None:
    results.append((name, ok))
    print(f'  [{OK if ok else BAD}] {name:34s} {detail}')


def main() -> int:
    dt = 1.0 / 15.0

    # ---------------------------------------------------------- 1. 视线路
    print('\n[1] 第一路：视线偏移')
    d = DispersionDetector(state=StateHub(), gaze_gate=30.0,
                           attention_gate=0.45, low_duration=6.0)
    fired = 0
    for i in range(60):                      # 4 秒，视线一直偏 50°
        ev = d.detect('ID-01', '张三', 0.9, 50.0, dt)
        if ev:
            fired += 1
            if fired == 1:
                check('持续偏转后触发事件', True,
                      f'第 {i + 1} 帧触发，证据={ev.evidence}')
    check('视线路确实触发', fired > 0, f'4 秒内触发 {fired} 次')

    # 视线回正 → 累计量应回落
    before = d.state.get_field('ID-01', 'gaze_seconds')
    for _ in range(60):                      # 再 4 秒正常
        d.detect('ID-01', '张三', 0.9, 0.0, dt)
    after = d.state.get_field('ID-01', 'gaze_seconds')
    # 半衰期 2 秒 → 4 秒后应剩 1/4
    check('视线回正后累计量回落', after < before * 0.35,
          f'{before:.2f}s → {after:.2f}s（半衰期 2s，4 秒后应剩约 1/4）')

    # ---------------------------------------------------------- 2. 专注度路
    print('\n[2] 第二路：持续低专注度')
    d2 = DispersionDetector(state=StateHub(), gaze_gate=30.0,
                            attention_gate=0.45, low_duration=6.0)
    fired2 = 0
    first_at = None
    for i in range(300):                     # 20 秒
        ev = d2.detect('ID-02', '李四', 0.2, 0.0, dt)
        if ev and not first_at:
            first_at = i + 1
            fired2 += 1
        elif ev:
            fired2 += 1
    check('低专注度累积到门限后触发', first_at is not None,
          f'第 {first_at} 帧触发（约 {first_at * dt:.1f} 秒）')
    check('触发时间接近 low_duration', first_at is not None
          and 5.0 <= first_at * dt <= 8.0,
          f'实际 {first_at * dt:.1f}s / 设定 6.0s')

    # ★ 恢复专注后必须不再触发
    fired3 = 0
    for _ in range(120):                     # 恢复专注 8 秒
        ev = d2.detect('ID-02', '李四', 0.9, 0.0, dt)
        if ev:
            fired3 += 1
    check('★ 恢复专注后不再触发', fired3 == 0,
          f'恢复后 8 秒内又触发 {fired3} 次'
          + ('' if fired3 == 0 else '（累计量没回落！）'))

    # ---------------------------------------------------------- 3. 状态机
    print('\n[3] 状态机')
    hub = StateHub()
    hub.add_seconds('X', 'low_seconds', 1.0)
    hub.add_seconds('X', 'low_seconds', 1.0)
    v = hub.get_field('X', 'low_seconds')
    check('累计量按 dt 累加', abs(v - 2.0) < 1e-6, f'low_seconds={v:.2f}')

    hub2 = StateHub()
    hub2.add_seconds('Y', 'low_seconds', 6.0)
    v0 = hub2.get_field('Y', 'low_seconds')
    for _ in range(30):                      # 2 秒，半衰期 2 秒 → 减半
        hub2.decay_seconds('Y', 'low_seconds', dt, 2.0)
    v1 = hub2.get_field('Y', 'low_seconds')
    check('回落半衰期正确', abs(v1 / v0 - 0.5) < 0.12,
          f'{v0:.2f}s → {v1:.2f}s（2 秒后应约减半）')

    hub3 = StateHub(reid_timeout=1.0)
    hub3.bump('Z')
    # 还没超时就不该被清掉
    check('未超时不被清理', 'Z' in hub3.states and not hub3.expire([]), '')
    # 过了超时窗口才清
    import time as _t
    removed = hub3.expire([], now=_t.time() + 2.0)
    check('超时 ID 被清理', 'Z' not in hub3.states, f'已清理 {removed}')

    print('\n' + '=' * 60)
    bad = [n for n, ok in results if not ok]
    print(f'共 {len(results)} 项，通过 {len(results) - len(bad)} 项，失败 {len(bad)} 项')
    for n in bad:
        print(f'  ✗ {n}')
    print('=' * 60)
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
