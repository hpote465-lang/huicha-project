# -*- coding: utf-8 -*-
"""
_verify_integration.py —— 临时集成验证脚本

作用
    用**真实推理端** backend/huicha/decision/behavior.py 加载训练脚本导出的 npz，
    验证：
      1) BehaviorClassifier 能正常加载（键名、形状都对）
      2) 推理端的 extract_features 与训练端算出的 56 维特征**逐元素相等**
      3) 推理端 predict 的 label_id / label 与训练端 sklearn.predict 一致
      4) classes 的顺序与 types.py 的 BEHAVIORS 一致
"""
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import numpy as np

ROOT = Path(r'D:\huicha-project')
sys.path.insert(0, str(ROOT / 'backend'))
sys.path.insert(0, str(ROOT / 'scripts'))

from huicha.decision.behavior import BehaviorClassifier, extract_features  # noqa: E402
from huicha.common.types import BEHAVIORS, KP_BODY  # noqa: E402
import train_behavior as tb  # noqa: E402

D = ROOT / 'data' / '_selftest' / 'train_behavior'
NPZ = D / 'weights' / 'behavior.npz'

# 1) 加载
clf = BehaviorClassifier(str(NPZ))
assert clf.ready, '推理端没能加载权重（ready=False）'
print(f'[1] 推理端加载成功：ready={clf.ready}')
print(f'    W={clf.W.shape} b={clf.b.shape} mean={clf.mean.shape} scale={clf.scale.shape}')

# 2) classes 顺序
assert clf.classes == list(BEHAVIORS), f'classes 顺序不一致：{clf.classes}'
print(f'[2] classes 顺序与 types.py 的 BEHAVIORS 一致（{len(clf.classes)} 类）')

# 3) 特征逐元素一致
stats = tb.DatasetStats()
Xte, yte = tb.build_dataset(D / 'splits', D / 'labels' / 'behavior',
                            D / 'keypoints', D / 'frames', 'test', 0.3, stats)
assert len(yte) > 0, '测试集没有样本'
kps = []
for rel in tb.read_split_list(D / 'splits' / 'test.txt'):
    lab = tb.label_path_for(rel, D / 'labels' / 'behavior')
    kp_path = tb.keypoint_path_for(rel, D / 'keypoints')
    if not lab.exists() or not kp_path.exists():
        continue
    rows = tb.parse_yolo_labels(lab)
    if not rows:
        continue
    arr = tb.load_keypoints(kp_path)
    if arr is None:
        continue
    for r in rows:
        best, bi = 0.0, -1
        tb_b = [((r[1] - r[3] / 2) * 320, (r[2] - r[4] / 2) * 240,
                 (r[1] + r[3] / 2) * 320, (r[2] + r[4] / 2) * 240)]
        for i, kp in enumerate(arr):
            pb = tb.bbox_from_body_points(kp[tb.KP_56_INDICES, :2])
            v = tb.bbox_iou(tb_b[0], pb)
            if v > best:
                best, bi = v, i
        if bi >= 0:
            kps.append((arr[bi], int(r[0])))

max_diff = 0.0
for kp, _ in kps:
    a = tb.extract_features(kp)
    b = extract_features(kp)
    max_diff = max(max_diff, float(np.max(np.abs(a - b))))
print(f'[3] 训练端/推理端特征最大逐元素差 = {max_diff:.3e}  '
      f'（{"一致 ✓" if max_diff < 1e-5 else "不一致 ✗"}）')
assert max_diff < 1e-5, '训练端与推理端特征构造不一致！'

# 4) 预测一致
import json
z = np.load(str(NPZ), allow_pickle=True)
W = np.asarray(z['W'], dtype=np.float32)
b = np.asarray(z['b'], dtype=np.float32)
mean = np.asarray(z['scaler_mean'], dtype=np.float32)
scale = np.asarray(z['scaler_scale'], dtype=np.float32)

n_agree = 0
for kp, true_c in kps:
    manual = int(np.argmax((W.T @ ((tb.extract_features(kp) - mean) / scale)) + b))
    infer = clf.predict(kp)
    assert manual == infer.label_id, f'推理端 label_id={infer.label_id} != 导出复算 {manual}'
    assert infer.label == BEHAVIORS[manual], f'类名错位：{infer.label}'
    n_agree += 1
print(f'[4] {n_agree} 条样本：推理端 predict 与导出复算 argmax 完全一致，类名不错位 ✓')

print('')
print('全部集成验证通过 ✓')
