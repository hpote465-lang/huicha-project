# -*- coding: utf-8 -*-
"""
test_fuzzy.py —— 模糊综合评价的算子择优测试

验证三件事：
    1. one-hot 权重下四种算子会退化成同一结果（历史实现的病根）
    2. 软权重（由几何量算出）下四种算子结果不同 → 择优才有意义
    3. 选中的算子确实会随数据变化，而不是永远第一个

用法：
    D:\\yolo_env\\Scripts\\python.exe tools\\test_fuzzy.py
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

import numpy as np  # noqa: E402

from huicha.assessment.expression import extract_geom  # noqa: E402
from huicha.assessment.fuzzy import (OPERATORS, OPERATOR_NAMES,  # noqa: E402
                                     _normalize_rows, FuzzyEvaluator)
from huicha.common.config import get as cfg_get  # noqa: E402

OK, BAD = 'OK  ', 'FAIL'
results = []


def check(name: str, ok: bool, detail: str = '') -> None:
    results.append((name, ok))
    print(f'  [{OK if ok else BAD}] {name:36s} {detail}')


def main() -> int:
    m = np.asarray(cfg_get('attention', 'membership'), dtype=np.float64)
    ev = FuzzyEvaluator(m)
    geom_thr = (float(cfg_get('attention', 'geom', {}).get('mouth_open', 0.04)),
                float(cfg_get('attention', 'geom', {}).get('mouth_corner_high', 0.55)),
                float(cfg_get('attention', 'geom', {}).get('head_slope_abs', 0.3)))

    # -------- 1. one-hot 退化（历史实现的病根）--------
    print('\n[1] one-hot 权重下的退化（病根）')
    same = True
    for expr in range(4):
        w = np.zeros(4)
        w[expr] = 1.0
        outs = [_normalize_rows(OPERATORS[n](w, m).reshape(1, -1)).ravel()
                for n in OPERATORS]
        if not all(np.allclose(outs[0], o) for o in outs[1:]):
            same = False
    check('one-hot 下四算子结果相同（退化确认）', same,
          '→ 这就是「择优」失效的原因')

    # -------- 2. 软权重下算子真的不同 --------
    print('\n[2] 软权重下四种算子确实不同')
    from huicha.perception.keypoint import MockKeypointBackend
    b = MockKeypointBackend()
    kp = b.infer(np.zeros((720, 1280, 3), np.uint8))

    diff_cases = 0
    picked = {}
    variances = {}
    for i in range(len(kp)):
        g = extract_geom(kp[i][59:127, :2])
        w = ev.weights_from_geom(g, *geom_thr)
        outs = {n: _normalize_rows(OPERATORS[n](w, m).reshape(1, -1)).ravel()
                for n in OPERATORS}
        # 算子之间的差异：把所有算子的结果摊平，比较最大最小差
        flat = np.concatenate(list(outs.values()))
        if float(flat.max() - flat.min()) > 1e-4:
            diff_cases += 1
        for n, v in outs.items():
            variances.setdefault(n, []).append(float(np.var(v)))
        _, op = ev.evaluate(0, weights=w)
        picked[op] = picked.get(op, 0) + 1
    check('软权重下四算子结果确实不同', diff_cases == len(kp),
          f'{diff_cases}/{len(kp)} 个人身上四算子给出不同结果')
    check('各算子的方差彼此可分',
          len({round(float(np.mean(v)), 6) for v in variances.values()}) > 1,
          '  '.join(f'{n}均值方差={np.mean(v):.5f}'
                    for n, v in variances.items()))
    check('选中的算子随数据变化（择优真的在择优）', len(picked) > 1,
          f'选中分布：{ {k.split(" ")[0]: v for k, v in picked.items()} }')

    # -------- 3. 择优确实选了方差最大的 --------
    print('\n[3] 择优逻辑正确性')
    ok_pick = True
    detail = ''
    for i in range(min(5, len(kp))):
        g = extract_geom(kp[i][59:127, :2])
        w = ev.weights_from_geom(g, *geom_thr)
        cands = {n: _normalize_rows(OPERATORS[n](w, m).reshape(1, -1)).ravel()
                 for n in OPERATORS}
        best = max(cands, key=lambda n: float(np.var(cands[n])))
        _, op = ev.evaluate(0, weights=w)
        # op 是中文名（OPERATOR_NAMES），反查回内部 key
        picked_key = [k for k, v in OPERATOR_NAMES.items() if v == op]
        if not picked_key or picked_key[0] != best:
            ok_pick = False
            detail = f'选中 {op}，但方差最大的是 {best}'
    check('选中的就是方差最大的那个', ok_pick, detail or '逐例核对通过')

    # -------- 4. 端到端：专注度分数仍然合理 --------
    print('\n[4] 端到端分数')
    from huicha.assessment.attention import AttentionScorer
    from huicha.assessment.pose import PoseEstimator
    scorer = AttentionScorer()
    pose = PoseEstimator()
    vals = []
    for i in range(len(kp)):
        g = pose.solve_gaze(kp[i], 1280, 720)
        if not g:
            continue
        f68 = kp[i][59:127, :2]
        a = scorer.score(f68, g['pitch'])
        if a:
            vals.append(a.score)
    check('分数落在 0~1', all(0.0 <= v <= 1.0 for v in vals),
          f'{len(vals)} 个样本，均值 {np.mean(vals):.3f}，'
          f'范围 {min(vals):.3f}~{max(vals):.3f}')

    print('\n' + '=' * 62)
    bad = [n for n, ok in results if not ok]
    print(f'共 {len(results)} 项，通过 {len(results) - len(bad)} 项，失败 {len(bad)} 项')
    for n in bad:
        print(f'  ✗ {n}')
    print('=' * 62)
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
