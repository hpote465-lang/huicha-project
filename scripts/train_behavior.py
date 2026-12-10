# -*- coding: utf-8 -*-
"""
train_behavior.py —— 训练 15 类课堂行为分类器（逻辑回归），并导出推理端可直接加载的权重

用途
    用「关键点 → 56 维姿态特征 → 逻辑回归」这条链路训练课堂行为分类器，
    导出 backend/weights/behavior.npz，供 backend/huicha/decision/behavior.py
    的 BehaviorClassifier 用纯 numpy 推理（不依赖 sklearn）。

    ★ 特征构造必须与推理端 **逐字一致**：
      训练端在这里实现 extract_features 的等价逻辑，推理端实现见
      backend/huicha/decision/behavior.py。两边都做：
        1) 从 136 点里取 28 个身体点（KP_56_INDICES，与 types.py 的 KP_BODY 同源）
        2) 由 **这 28 个点自身** 求外接框 bbox（不是全部 136 点的外接框）
        3) 每点归一化 (x-x1)/w, (y-y1)/h，w/h 取 max(..., 1e-6)
        4) 再线性映射到 [-1, 1]：(v - 0.5) / 0.5
        5) 展平成 56 维 float32
      历史事故：训练端用「28 点外接框」，而管线传给推理端的是「136 点外接框」，
      两边特征错位，模型在推理端掉点到不可解释的水平。

输入
    --splits     划分目录（默认 data/splits），其下需有 train.txt / val.txt / test.txt，
                 每行一个相对 splits 目录的样本路径，例如 labels/behavior/vidA/frame_000001.txt
    --labels     行为标注根目录（默认 data/labels/behavior），
                 形如 {视频名}/frame_%06d.txt，每行 YOLO 格式 `class cx cy w h`（0~1 归一化）
    --keypoints  关键点根目录（默认 data/labels/keypoints），
                 形如 {视频名}/frame_%06d.npy，形状 [136,3]（每人一行 x,y,score）
                 也接受 [N,136,3]（一帧多人）
    --frames     抽帧图片根目录（默认 data/frames），用于把归一化标注框换算成像素框；
                 找不到图片时退化为「按关键点自身尺度估算」并给出警告

输出
    backend/weights/behavior.npz     推理端权重，键：W[56,15] / b[15] /
                                     scaler_mean[56] / scaler_scale[56] / classes[15]
    reports/behavior_train.json      训练报告：准确率、逐类 P/R/F1、混淆矩阵、丢弃计数等

用法示例
    # 最简：默认参数训练
    python D:\\huicha-project\\scripts\\train_behavior.py

    # 只用测试集评估已有权重（不训练）
    python D:\\huicha-project\\scripts\\train_behavior.py --test-only

    # 自定义路径与 IoU 阈值
    python D:\\huicha-project\\scripts\\train_behavior.py \\
        --splits data/splits --iou 0.25 --max-iter 5000
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

try:
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- 常量

#: 15 类课堂行为（顺序即标签号），与 backend/huicha/common/types.py 的 BEHAVIORS 逐字一致
BEHAVIORS = [
    '正常坐姿', '低头写字', '伸懒腰', '举右手低', '举左手低',
    '举右手高', '举左手高', '起立', '抬手', '右转身',
    '左转身', '右转头', '左转头', '上课睡觉', '严重低头',
]
NUM_BEHAVIORS = len(BEHAVIORS)

#: 行为分类用的 28 个身体点 → 56 维特征。
#: ★ 与 backend/huicha/common/types.py 的 KP_BODY 逐字一致（约定文档第 4 节）。
KP_56_INDICES = (
    list(range(0, 17))      # 0-16   躯干 17 点（含踝）
    + list(range(17, 22))   # 17-21  左手腕 + 4 指根
    + list(range(38, 43))   # 38-42  右手腕 + 4 指根
    + [127]                 # 127    头顶
)   # 共 17 + 5 + 5 + 1 = 28 点 → 56 维

FEATURE_DIM = len(KP_56_INDICES) * 2   # 56

#: 划分子集名
SPLIT_NAMES = ('train', 'val', 'test')

#: 逻辑回归的 C 候选值（正则化强度倒数），按验证集准确率择优
C_CANDIDATES = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)

#: frame_%06d 的帧号解析正则
FRAME_RE = re.compile(r'frame_(\d+)')


# ---------------------------------------------------------------- 基础工具


def eprint(*args) -> None:
    """stderr 输出（错误信息用）"""
    print(*args, file=sys.stderr)


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """
    两个 xyxy 框的交并比。

    :param a: [x1, y1, x2, y2]
    :param b: [x1, y1, x2, y2]
    :return: IoU，0~1
    """
    ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 1e-9:
        return 0.0
    return float(inter / union)


def bbox_from_body_points(kp: np.ndarray) -> Tuple[float, float, float, float]:
    """
    由这 28 个身体点自身求外接框（xyxy）。

    ★ 与 backend/huicha/common/geometry.py::bbox_from_kp 语义一致，
      区别只在于输入已经筛成 28 个点。
    """
    xy = np.asarray(kp, dtype=np.float32)[:, :2]
    return (float(xy[:, 0].min()), float(xy[:, 1].min()),
            float(xy[:, 0].max()), float(xy[:, 1].max()))


def extract_features(kp136: np.ndarray) -> np.ndarray:
    """
    从 [136, 2|3] 关键点构造 56 维特征。

    ★ 必须与 backend/huicha/decision/behavior.py::extract_features 逐字一致：
      1) 取 28 个身体点
      2) 由这 28 个点自身求外接框
      3) 每点归一化 (x-x1)/w, (y-y1)/h（w/h 取 max(..., 1e-6)）
      4) 再线性映射到 [-1,1]：(v - 0.5) / 0.5
      5) 展平成 56 维 float32

    :param kp136: [136, 2] 或 [136, 3]
    :return:      [56] float32
    """
    kp = np.asarray(kp136, dtype=np.float32)
    body = kp[KP_56_INDICES, :2]
    x1, y1, x2, y2 = bbox_from_body_points(body)
    w = max(x2 - x1, 1e-6)
    h = max(y2 - y1, 1e-6)
    norm = np.empty((len(KP_56_INDICES), 2), dtype=np.float32)
    norm[:, 0] = (body[:, 0] - x1) / w
    norm[:, 1] = (body[:, 1] - y1) / h
    norm = (norm - 0.5) / 0.5
    return norm.reshape(-1).astype(np.float32)


# ---------------------------------------------------------------- 数据读取


def read_split_list(path: Path) -> List[str]:
    """
    读划分文件，返回样本相对路径列表（去掉空行与 # 注释行）。
    """
    if not path.exists():
        raise FileNotFoundError(path)
    out: List[str] = []
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            out.append(s.replace('\\', '/'))
    return out


def _split_sample_rel(rel: str) -> Tuple[List[str], List[str]]:
    """
    把样本相对路径拆成「去前缀后的尾段」与「完整段」。

    划分文件里的路径写法不统一，常见三种：
        labels/behavior/vidA/frame_000001.txt   （split_dataset.py 的标准写法）
        behavior/vidA/frame_000001.txt
        vidA/frame_000001.txt
    但三种写法最后的「视频名/文件名」是一致的，
    而 --labels / --keypoints / --frames 三个根目录都以「视频名」为第一层，
    所以统一按「剥掉 labels/behavior 之类的前缀」得到尾段。

    :return: (tail_parts, all_parts)
    """
    parts = list(Path(rel.replace('/', str(Path('/')))).parts)
    tail = list(parts)
    # 剥掉前导的 labels / behavior 组合（可能只有其中一个）
    for prefix in (('labels', 'behavior'), ('behavior',), ('labels',)):
        if len(tail) >= len(prefix) + 1 and tuple(tail[:len(prefix)]) == prefix:
            tail = tail[len(prefix):]
            break
    return tail, parts


def label_path_for(rel: str, labels_root: Path) -> Path:
    """
    由样本相对路径推出行为标注绝对路径。

    划分文件里的路径通常是 `labels/behavior/vidA/frame_000001.txt`，
    而 --labels 根目录指向 `labels/behavior`，所以要去掉 `labels/behavior/` 前缀。
    为了兼容多种写法，这里做多级回退：
      1) 剥掉前缀后的尾段拼到 labels_root 下
      2) 相对路径原样拼到 labels_root 下
      3) 只保留最后两段（视频名/文件名）
    """
    tail, parts = _split_sample_rel(rel)
    if tail:
        cand = labels_root.joinpath(*tail)
        if cand.exists():
            return cand
    cand = labels_root.joinpath(*parts) if parts else labels_root
    if cand.exists():
        return cand
    # 退回：取最后两段（视频名/文件名）
    if len(parts) >= 2:
        return labels_root.joinpath(*parts[-2:])
    return cand


def keypoint_path_for(rel: str, keypoints_root: Path) -> Path:
    """
    由样本相对路径推出关键点绝对路径。

    规则：把 `labels/behavior/{视频名}/frame_%06d.txt` 换成
          `labels/keypoints/{视频名}/frame_%06d.npy`，
    再在 --keypoints 根目录下找（同名不同扩展名）。
    """
    tail, _parts = _split_sample_rel(rel)
    if not tail:
        return keypoints_root
    stem = Path(tail[-1]).stem
    tail = tail[:-1] + [stem + '.npy']
    return keypoints_root.joinpath(*tail)


def frame_path_for(rel: str, frames_root: Path) -> Path:
    """
    由样本相对路径推出抽帧图片路径（用于拿图像宽高）。

    `labels/behavior/{视频名}/frame_%06d.txt` → `frames/{视频名}/frame_%06d.jpg`
    """
    tail, _parts = _split_sample_rel(rel)
    if not tail:
        return frames_root
    stem = Path(tail[-1]).stem
    tail = tail[:-1] + [stem + '.jpg']
    return frames_root.joinpath(*tail)


def parse_yolo_labels(path: Path) -> List[Tuple[int, float, float, float, float]]:
    """
    读 YOLO 格式行为标注。

    每行 `class cx cy w h`（0~1 归一化），返回 [(cls, cx, cy, w, h), ...]。
    空文件返回空列表；无法解析的行跳过（并在调用方统计）。
    """
    out: List[Tuple[int, float, float, float, float]] = []
    if not path.exists():
        return out
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            parts = s.split()
            if len(parts) < 5:
                continue
            try:
                cls = int(float(parts[0]))
                vals = [float(v) for v in parts[1:5]]
            except ValueError:
                continue
            out.append((cls, vals[0], vals[1], vals[2], vals[3]))
    return out


def load_keypoints(path: Path) -> Optional[np.ndarray]:
    """
    加载关键点 npy，返回 [N, 136, 3]（每人一条）。

    兼容两种落盘格式：
      - [136, 3]    单人
      - [N, 136, 3] 一帧多人
    读失败或形状不对返回 None（调用方跳过并计数）。
    """
    try:
        arr = np.load(str(path), allow_pickle=False)
    except Exception:
        return None
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] < 136:
            return None
        arr = arr[:136]
        return arr[None, :, :]
    if arr.ndim == 3:
        if arr.shape[1] < 136:
            return None
        return arr[:, :136, :]
    return None


def guess_image_size(rel: str, frames_root: Path,
                     kp: np.ndarray) -> Tuple[float, float, bool]:
    """
    求该帧的图片宽高（像素）。

    优先从抽帧 jpg 读（用 cv2，最准）；读不到时按关键点自身的尺度估算
    （取所有点坐标的最大值并留 5% 余量），返回一个保守的估计值。

    :return: (width, height, is_exact)
    """
    img_path = frame_path_for(rel, frames_root)
    if img_path.exists():
        try:
            import cv2
            img = cv2.imread(str(img_path))
            if img is not None and img.size > 0:
                h, w = img.shape[:2]
                return float(w), float(h), True
        except Exception:
            pass
    # 退路：按关键点尺度估算
    xy = kp[:, :, :2]
    w = float(np.nanmax(xy[:, :, 0])) * 1.05 + 1.0
    h = float(np.nanmax(xy[:, :, 1])) * 1.05 + 1.0
    return max(w, 2.0), max(h, 2.0), False


# ---------------------------------------------------------------- 数据集构建


class DatasetStats:
    """数据统计（缺失/丢弃计数）"""

    def __init__(self) -> None:
        self.missing_keypoints = 0      # 关键点 .npy 不存在
        self.bad_keypoints = 0          # 关键点存在但读不出/形状不对
        self.missing_labels = 0         # 行为标注 .txt 不存在
        self.empty_labels = 0           # 标注文件存在但没有有效行
        self.dropped_targets = 0        # 标注目标没能匹配到人（IoU 不足）
        self.out_of_range_labels = 0    # 标注的 class 不在 0~14 范围内
        self.total_targets = 0          # 标注目标总数
        self.guessed_size = 0           # 图片尺寸靠估算的帧数
        self.samples_by_split: Dict[str, int] = {}
        self.samples_by_class: Counter = Counter()

    def as_dict(self) -> dict:
        return {
            'missing_keypoints_files': int(self.missing_keypoints),
            'unreadable_keypoints_files': int(self.bad_keypoints),
            'missing_label_files': int(self.missing_labels),
            'empty_label_files': int(self.empty_labels),
            'total_label_targets': int(self.total_targets),
            'dropped_targets_no_person_matched': int(self.dropped_targets),
            'labels_out_of_15_classes': int(self.out_of_range_labels),
            'frames_with_guessed_image_size': int(self.guessed_size),
            'samples_per_split': dict(self.samples_by_split),
            'samples_per_class': {BEHAVIORS[k] if 0 <= k < NUM_BEHAVIORS else str(k): int(v)
                                  for k, v in sorted(self.samples_by_class.items())},
        }


def build_dataset(splits_dir: Path, labels_root: Path, keypoints_root: Path,
                  frames_root: Path, split_name: str,
                  iou_thr: float, stats: DatasetStats,
                  source_out: Optional[List[str]] = None
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """
    构建某个子集的训练数据。

    流程（每个样本）：
      1. 找行为标注 .txt（每行 class cx cy w h，归一化）
      2. 找关键点 .npy（[136,3] 或 [N,136,3]）
      3. 把标注框换算成像素（cx±w/2 等，乘图片宽高）
      4. 对每个人（由其 28 个身体点算出像素外接框）算 IoU，
         取最大且 ≥ iou_thr 的那个人
      5. 匹配上 → 用这个人的 56 维特征 + 该行 class 作为一条样本；
         匹配不上 → 丢弃该目标并计数

    :return: (X [N,56] float32, y [N] int)
    """
    split_file = splits_dir / f'{split_name}.txt'
    rels = read_split_list(split_file)

    feats: List[np.ndarray] = []
    labels: List[int] = []

    for rel in rels:
        lab_path = label_path_for(rel, labels_root)
        kp_path = keypoint_path_for(rel, keypoints_root)

        targets = parse_yolo_labels(lab_path)
        if not lab_path.exists():
            stats.missing_labels += 1
            continue
        if not targets:
            stats.empty_labels += 1
            continue

        if not kp_path.exists():
            stats.missing_keypoints += 1
            continue
        kps = load_keypoints(kp_path)
        if kps is None or len(kps) == 0:
            stats.bad_keypoints += 1
            continue

        width, height, exact = guess_image_size(rel, frames_root, kps)
        if not exact:
            stats.guessed_size += 1

        # 每个人由其 28 个身体点算出像素外接框
        person_boxes: List[Tuple[float, float, float, float]] = []
        person_feats: List[np.ndarray] = []
        for kp in kps:
            person_boxes.append(bbox_from_body_points(kp[KP_56_INDICES, :2]))
            person_feats.append(extract_features(kp))

        for (cls, cx, cy, bw, bh) in targets:
            stats.total_targets += 1
            # 归一化 → 像素 xyxy
            x1 = (cx - bw / 2.0) * width
            x2 = (cx + bw / 2.0) * width
            y1 = (cy - bh / 2.0) * height
            y2 = (cy + bh / 2.0) * height
            tgt_box = (x1, y1, x2, y2)

            best_iou = 0.0
            best_idx = -1
            for i, pb in enumerate(person_boxes):
                v = bbox_iou(tgt_box, pb)
                if v > best_iou:
                    best_iou = v
                    best_idx = i
            if best_idx < 0 or best_iou < iou_thr:
                stats.dropped_targets += 1
                continue
            if cls < 0 or cls >= NUM_BEHAVIORS:
                # 标签超出 15 类范围：丢弃并单独计数。
                # ★ 不计入 dropped_targets —— 那个计数专门表示
                #   「标注框没匹配到任何人」，语义不同，混在一起会看错。
                stats.out_of_range_labels += 1
                continue
            feats.append(person_feats[best_idx])
            labels.append(int(cls))
            stats.samples_by_class[int(cls)] += 1
            # ★ 可选收集「每个样本的来源子目录」，供 diagnose_domain_shift.py
            #   做逐人级别的来源统计（不是逐图级别）。
            if source_out is not None:
                source_out.append(_split_sample_rel(rel)[0][0] if _split_sample_rel(rel)[0]
                                  else 'unknown')

    stats.samples_by_split[split_name] = len(feats)
    if not feats:
        X = np.zeros((0, FEATURE_DIM), dtype=np.float32)
        y = np.zeros((0,), dtype=np.int64)
    else:
        X = np.asarray(feats, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int64)
    return X, y


# ---------------------------------------------------------------- 评测


def evaluate(clf: LogisticRegression, scaler: StandardScaler,
             X: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    """
    在一个子集上评测，返回准确率、逐类 P/R/F1、混淆矩阵。

    子集为空或类别不足时只返回可用的部分（不抛异常），
    因为真实项目里某个子集完全为空是可能的。
    """
    n = len(y)
    if n == 0:
        return {'n_samples': 0, 'top1_accuracy': None,
                'per_class': {}, 'confusion_matrix': [],
                'note': '该子集没有可用样本'}
    pred = clf.predict(scaler.transform(X))
    acc = float(np.mean(pred == y))

    present = sorted(set(int(v) for v in y))
    labels_idx = sorted(set(present) | set(int(v) for v in pred))
    p, r, f, sup = precision_recall_fscore_support(
        y, pred, labels=labels_idx, zero_division=0)
    per_class: Dict[str, object] = {}
    for i, ci in enumerate(labels_idx):
        name = BEHAVIORS[ci] if 0 <= ci < NUM_BEHAVIORS else f'class_{ci}'
        per_class[name] = {
            'class_id': int(ci),
            'precision': round(float(p[i]), 6),
            'recall': round(float(r[i]), 6),
            'f1': round(float(f[i]), 6),
            'support': int(sup[i]),
        }
    cm = confusion_matrix(y, pred, labels=labels_idx).tolist()
    return {
        'n_samples': int(n),
        'top1_accuracy': round(acc, 6),
        'per_class': per_class,
        'confusion_matrix': cm,
        'confusion_matrix_class_ids': [int(c) for c in labels_idx],
    }


def macro_f1(report: Dict[str, object]) -> Optional[float]:
    """从评测结果里算宏平均 F1（用于 C 值择优时的 tie-break）"""
    pc = report.get('per_class')
    if not pc:
        return None
    vals = [float(v['f1']) for v in pc.values()]
    return float(np.mean(vals)) if vals else None


# ---------------------------------------------------------------- 权重导出

#: 训练集中缺席的类所使用的兜底 bias。
#: 取一个足够小的负数：只要训练集中有任何一类存在，它的 logit 就不会
#: 低于这个值，因此缺席类永远不会被 argmax 选中。
#: （推理端 predict 是对 15 维 logits 直接 argmax，然后按这个下标去 classes 里取名字，
#   所以缺席类必须占据一个「不会赢」的下标，否则类别名会整体错位。）
ABSENT_CLASS_BIAS = -1.0e6


def expand_to_full_label_space(clf: LogisticRegression) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    把 sklearn 的模型展开到完整的 15 类标签空间。

    ★ 为什么必须做这件事：
      sklearn 的 LogisticRegression 只为**训练集里出现过的类**生成一行 coef_/intercept_，
      clf.classes_ 是这些类的原始标签号。若训练集缺了 4 类，coef_ 就只有 11 行。
      而推理端 BehaviorClassifier 假定 W 是 [56,15]、classes 是完整的 15 个中文名，
      且 predict 直接对 15 维 logits 取 argmax 再按下标查名字。
      如果直接把 11 行权重塞进去，argmax 的下标 0..10 会错位到别的类名上，
      推理结果会「看着有标签、但全是错的」。

    做法：
      对每个真实类号 c（= clf.classes_[i]），把 coef_[i]/intercept_[i] 放到第 c 行；
      缺席的类放零权重 + 极负的 bias，保证永远不会被选中。

    :return: (W[56,15], b[15], present_class_ids)
    """
    coef = np.asarray(clf.coef_, dtype=np.float32)          # [n_present, 56]
    inter = np.asarray(clf.intercept_, dtype=np.float32).ravel()  # [n_present]
    present = [int(c) for c in np.asarray(clf.classes_).ravel()]

    W = np.zeros((FEATURE_DIM, NUM_BEHAVIORS), dtype=np.float32)
    b = np.full((NUM_BEHAVIORS,), ABSENT_CLASS_BIAS, dtype=np.float32)
    for i, cid in enumerate(present):
        if 0 <= cid < NUM_BEHAVIORS:
            W[:, cid] = coef[i]
            b[cid] = inter[i]
    return W, b, present


def export_weights(out_path: Path, clf: LogisticRegression,
                   scaler: StandardScaler, train_report: dict) -> None:
    """
    导出推理端权重 npz。

    ★ 键名与 backend/huicha/decision/behavior.py::BehaviorClassifier._load 完全一致：
      W[56,15]   —— 推理端算的是 W.T @ x + b，而 sklearn 的 coef_ 是 [n_classes, n_features]，
                    所以存 coef_.T（并且已展开到完整 15 类，见 expand_to_full_label_space）
      b[15]      —— intercept_（缺席类用极负值兜底）
      scaler_mean[56] / scaler_scale[56]
      classes[15] —— 15 个中文类名，顺序 = BEHAVIORS
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, b, _present = expand_to_full_label_space(clf)
    mean = np.asarray(scaler.mean_, dtype=np.float32).ravel()
    scale = np.asarray(scaler.scale_, dtype=np.float32).ravel()

    if W.shape != (FEATURE_DIM, NUM_BEHAVIORS):
        raise RuntimeError(f'权重形状异常：W={W.shape}，期望 {(FEATURE_DIM, NUM_BEHAVIORS)}')
    if b.shape != (NUM_BEHAVIORS,):
        raise RuntimeError(f'偏置形状异常：b={b.shape}，期望 {(NUM_BEHAVIORS,)}')

    # ★ classes 必须存成定长 unicode 字符串数组（dtype='<U…'），**不能**用 object 数组。
    #   推理端 BehaviorClassifier._load 里是 np.load(path, allow_pickle=False)，
    #   numpy 遇到 object 数组会直接抛
    #     "Object arrays cannot be loaded when allow_pickle=False"
    #   —— 权重会整个加载失败（ready=False），推理端静默返回「正常坐姿」。
    #   定长 unicode 数组不需要 pickle，allow_pickle=False 也能正常读出来。
    classes_arr = np.array(BEHAVIORS, dtype=np.str_)

    # train_report 同样存成 unicode 字符串（原因同上），内容是 JSON 文本
    report_text = np.array(json.dumps(train_report, ensure_ascii=False), dtype=np.str_)

    np.savez(
        str(out_path),
        W=W,
        b=b,
        scaler_mean=mean,
        scaler_scale=scale,
        classes=classes_arr,
        train_report=report_text,
    )


def verify_export(out_path: Path, clf: LogisticRegression,
                  scaler: StandardScaler, X: np.ndarray, y: np.ndarray,
                  n_check: int = 64) -> Dict[str, object]:
    """
    自检：把 npz 读回来，用推理端的公式复算 argmax，与 sklearn.predict 比对。

    ★ 这是训练端与推理端一致性的关键验证：
      推理端 logits() 算的是 W.T @ ((x - mean)/scale) + b，
      如果导出时 W 转置错了、或者 mean/scale 写错了，
      这里立刻就会发现「不一致条数 > 0」。

    :return: {'n_checked', 'n_mismatch', 'consistent', 'samples': [...]}
    """
    # ★ 用 allow_pickle=False 读，与推理端完全一致 ——
    #   只有这样才能发现「存了 object 数组导致推理端加载失败」这类问题。
    z = np.load(str(out_path), allow_pickle=False)
    W = np.asarray(z['W'], dtype=np.float32)
    b = np.asarray(z['b'], dtype=np.float32)
    mean = np.asarray(z['scaler_mean'], dtype=np.float32)
    scale = np.asarray(z['scaler_scale'], dtype=np.float32)

    n = len(y)
    if n == 0:
        return {'n_checked': 0, 'n_mismatch': 0, 'consistent': True,
                'note': '没有样本可自检'}
    k = min(n_check, n)
    Xc = X[:k]
    yc = y[:k]

    # 推理端公式：先标准化，再线性层，最后 argmax
    xz = (Xc - mean) / scale
    logits = (W.T @ xz.T).T + b
    pred_manual = np.argmax(logits, axis=1)

    pred_sklearn = clf.predict(scaler.transform(Xc))
    mismatch = int(np.sum(pred_manual != pred_sklearn))

    samples = []
    for i in range(min(5, k)):
        samples.append({
            'index': int(i),
            'true_label': BEHAVIORS[int(yc[i])],
            'sklearn_pred': BEHAVIORS[int(pred_sklearn[i])],
            'manual_pred': BEHAVIORS[int(pred_manual[i])],
            'agree': bool(pred_sklearn[i] == pred_manual[i]),
        })

    return {
        'n_checked': int(k),
        'n_mismatch': mismatch,
        'consistent': mismatch == 0,
        'npz_keys': sorted(z.files),
        'npz_shapes': {kk: list(np.asarray(z[kk]).shape) for kk in z.files},
        'samples': samples,
    }


# ---------------------------------------------------------------- 主流程


def apply_resample(X: np.ndarray, y: np.ndarray, seed: int = 20261210,
                   max_factor: float = 0.0) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """
    对少数类重复采样，使各类样本量接近多数类。

    ★ 为什么需要：
      合并 SCB 数据后，「严重低头」有 4000+ 样本，而「起立」只有几十个。
      不平衡的逻辑回归会退化成「什么都判严重低头」——
      实测未平衡时 Top-1 高达 91.8%，但低头写字召回只有 43%、
      起立召回只有 33%，准确率完全是多数类撑起来的假象。
      重复采样把少数类的梯度贡献拉回与多数类同一量级。

    :param max_factor: 少数类目标量相对多数类的上限（0=拉到与多数类持平）。
                       设 1.0 即完全拉平；设 0.5 表示最多补到多数类的一半。
    :return: (X_balanced, y_balanced, info)
    """
    if len(y) == 0:
        return X, y, {'applied': False, 'reason': '空训练集'}
    counts = Counter(int(v) for v in y)
    majority = max(counts.values())
    if len(counts) < 2:
        return X, y, {'applied': False, 'reason': '只有一类，无法重采样'}
    rng = np.random.RandomState(seed)
    target = majority if max_factor <= 0 else int(majority * max_factor)
    target = max(target, 1)

    keep_idx: List[int] = []
    for cls, cnt in sorted(counts.items()):
        idx_cls = np.where(y == cls)[0]
        if len(idx_cls) >= target:
            # 多数类本身超过目标量时，等比下采样，避免极端不平衡
            sel = rng.choice(idx_cls, size=target, replace=False)
            keep_idx.extend(int(i) for i in sel)
        else:
            keep_idx.extend(int(i) for i in idx_cls)
            need = target - len(idx_cls)
            if need > 0:
                extra = rng.choice(idx_cls, size=need, replace=True)
                keep_idx.extend(int(i) for i in extra)
    keep = np.asarray(sorted(keep_idx), dtype=np.int64)
    info = {
        'applied': True,
        'target_per_class': target,
        'before': {BEHAVIORS[k] if k < NUM_BEHAVIORS else str(k): int(v)
                   for k, v in sorted(counts.items())},
        'after': {BEHAVIORS[k]: int(v) for k, v in
                  sorted(Counter(int(v) for v in y[keep]).items())
                  if k < NUM_BEHAVIORS},
    }
    return X[keep], y[keep], info


def train(args: argparse.Namespace) -> int:
    """完整训练流程：读数据 → 标准化 → 选 C → 训练 → 导出 → 自检 → 报告"""
    splits_dir = Path(args.splits)
    labels_root = Path(args.labels)
    keypoints_root = Path(args.keypoints)
    frames_root = Path(args.frames)
    out_path = Path(args.out)
    report_path = Path(args.report)

    for name in ('train', 'val', 'test'):
        f = splits_dir / f'{name}.txt'
        if not f.exists():
            raise SystemExit(
                f'[错误] 找不到划分文件：{f}\n'
                f'       请先运行 scripts/split_dataset.py 生成 train/val/test.txt')
    if not labels_root.exists():
        raise SystemExit(
            f'[错误] 找不到行为标注目录：{labels_root}\n'
            f'       请先运行 scripts/convert_label.py 生成 YOLO 格式标注')
    if not keypoints_root.exists():
        raise SystemExit(
            f'[错误] 找不到关键点目录：{keypoints_root}\n'
            f'       请先运行 scripts/collect.py 抽取并落盘关键点（.npy）')
    if not frames_root.exists():
        eprint(f'[警告] 找不到抽帧目录：{frames_root}，将按关键点自身尺度估算图片尺寸（IoU 匹配会变粗糙）')

    stats = DatasetStats()
    print('[1/5] 读取数据并构造 56 维特征 ...')
    Xtr, ytr = build_dataset(splits_dir, labels_root, keypoints_root,
                             frames_root, 'train', args.iou, stats)
    Xva, yva = build_dataset(splits_dir, labels_root, keypoints_root,
                             frames_root, 'val', args.iou, stats)
    Xte, yte = build_dataset(splits_dir, labels_root, keypoints_root,
                             frames_root, 'test', args.iou, stats)

    print(f'      train={len(ytr)}  val={len(yva)}  test={len(yte)}')
    print(f'      标注目标总数={stats.total_targets}  丢弃(未匹配到人)={stats.dropped_targets}')
    print(f'      缺关键点文件={stats.missing_keypoints}  '
          f'关键点读不出={stats.bad_keypoints}  '
          f'缺标注文件={stats.missing_labels}  '
          f'空标注={stats.empty_labels}')
    if stats.out_of_range_labels:
        print(f'      [警告] 有 {stats.out_of_range_labels} 个标注的 class 不在 0~14 范围内，已丢弃')

    if len(ytr) == 0:
        raise SystemExit(
            '[错误] 训练集没有任何可用样本。\n'
            '       请检查：1) 关键点目录里是否真有 .npy 文件；\n'
            '             2) 标注框与关键点是否在同一个坐标系（IoU 阈值是否过高）。')

    # 有多少类在训练集里出现
    present_tr = sorted(set(int(v) for v in ytr))
    missing_cls = [BEHAVIORS[c] for c in range(NUM_BEHAVIORS) if c not in present_tr]
    if missing_cls:
        print(f'[注意] 训练集缺少以下类别的样本（共 {len(missing_cls)} 类）：'
              f'{"、".join(missing_cls)}')
        print('       模型对这些类没有判别能力，推理时不会预测它们（除非强制）。')

    print('[2/5] 标准化（StandardScaler） ...')
    # 类平衡：先做（重采样只影响训练集），再标准化
    balance_info: Dict[str, object] = {'mode': args.balance}
    if args.balance == 'resample':
        Xtr, ytr, resample_info = apply_resample(
            Xtr, ytr, max_factor=args.balance_max_factor)
        balance_info['resample'] = resample_info
        print(f'      重采样后 train={len(ytr)}  各类：'
              f'{resample_info.get("after", {})}')
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xva_s = scaler.transform(Xva) if len(yva) else Xva
    Xte_s = scaler.transform(Xte) if len(yte) else Xte

    print('[3/5] 在候选 C 值里按验证集准确率择优 ...')
    best_C = None
    best_clf = None
    best_val_acc = -1.0
    best_val_f1 = -1.0
    c_search: List[Dict[str, object]] = []
    for C in C_CANDIDATES:
        try:
            # ★ 不传 multi_class：sklearn 1.7+ 已移除该参数，
            #   且 lbfgs + 多分类默认就是 multinomial softmax，行为一致。
            # ★ class_weight='balanced' 让少数类在损失里权重更高，
            #   抵消「严重低头 4000+ vs 起立 60」的量级差。
            clf = LogisticRegression(
                C=float(C),
                max_iter=int(args.max_iter),
                solver='lbfgs',
                class_weight='balanced' if args.balance == 'weight' else None,
            )
            clf.fit(Xtr_s, ytr)
        except Exception as e:
            eprint(f'[警告] C={C} 训练失败：{e}')
            c_search.append({'C': float(C), 'error': str(e)})
            continue
        if len(yva):
            acc = float(np.mean(clf.predict(Xva_s) == yva))
        else:
            # 没有验证集时退化为用训练集准确率（并在报告里标注）
            acc = float(np.mean(clf.predict(Xtr_s) == ytr))
        rep = evaluate(clf, scaler, Xva, yva) if len(yva) else evaluate(clf, scaler, Xtr, ytr)
        f1 = macro_f1(rep) or 0.0
        c_search.append({'C': float(C), 'val_accuracy': round(acc, 6),
                         'val_macro_f1': round(f1, 6)})
        print(f'      C={C:<8} 验证集准确率={acc:.4f}  宏平均F1={f1:.4f}')
        # 主判据是准确率；准确率并列时比宏平均 F1（更稳健）
        if acc > best_val_acc + 1e-9 or (abs(acc - best_val_acc) <= 1e-9 and f1 > best_val_f1):
            best_val_acc = acc
            best_val_f1 = f1
            best_C = float(C)
            best_clf = clf

    if best_clf is None:
        raise SystemExit('[错误] 所有候选 C 值都训练失败，请检查数据与 max_iter。')

    print(f'[4/5] 用选中的 C={best_C} 重新训练全量训练集 ...')
    final_clf = LogisticRegression(
        C=best_C,
        max_iter=int(args.max_iter),
        solver='lbfgs',
        class_weight='balanced' if args.balance == 'weight' else None,
    )
    final_clf.fit(Xtr_s, ytr)

    print('[5/5] 评测并导出权重 ...')
    report_tr = evaluate(final_clf, scaler, Xtr, ytr)
    report_va = evaluate(final_clf, scaler, Xva, yva)
    report_te = evaluate(final_clf, scaler, Xte, yte)

    train_report = {
        'selected_C': best_C,
        'c_search': c_search,
        'feature_dim': FEATURE_DIM,
        'kp_indices': KP_56_INDICES,
        'iou_threshold': float(args.iou),
        'classes_missing_in_train': missing_cls,
        'balance': balance_info,
        'splits': {'train': report_tr, 'val': report_va, 'test': report_te},
        'data_stats': stats.as_dict(),
    }
    export_weights(out_path, final_clf, scaler, train_report)
    print(f'      已导出权重：{out_path}')

    check = verify_export(out_path, final_clf, scaler, Xte if len(yte) else Xtr,
                          yte if len(yte) else ytr)
    train_report['export_self_check'] = check
    if check['consistent']:
        print(f'      自检通过：读回 npz 用推理端公式复算 {check["n_checked"]} 条，'
              f'与 sklearn.predict 完全一致')
    else:
        print(f'      [错误] 自检失败：{check["n_mismatch"]}/{check["n_checked"]} 条不一致，'
              f'导出写错了，请检查 W 的转置与 scaler 参数')

    # 把自检结果也回填进 npz 里的 train_report，
    # 这样单独拿到权重文件也能看到当时的训练概况（含自检结论）
    export_weights(out_path, final_clf, scaler, train_report)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('w', encoding='utf-8') as f:
        json.dump(train_report, f, ensure_ascii=False, indent=2)
    print(f'      已保存报告：{report_path}')

    # ---------------------------------------------------------- 打印摘要
    print('')
    print('=' * 60)
    print('训练结果摘要')
    print('=' * 60)
    for name, rep in (('train', report_tr), ('val', report_va), ('test', report_te)):
        acc = rep.get('top1_accuracy')
        acc_s = f'{acc:.4f}' if acc is not None else 'N/A'
        print(f'  {name:<5} Top-1 准确率 = {acc_s}   样本数 = {rep.get("n_samples", 0)}')
    print(f'  选中的 C = {best_C}')
    print(f'  样本总数 = train {len(ytr)} + val {len(yva)} + test {len(yte)}')
    print(f'  丢弃的标注目标 = {stats.dropped_targets} / {stats.total_targets}')
    if missing_cls:
        print(f'  训练集缺失的类 = {"、".join(missing_cls)}')
    print(f'  权重键名 = {check.get("npz_keys")}')
    print(f'  权重形状 = {check.get("npz_shapes")}')
    print('=' * 60)

    if not check['consistent']:
        eprint('[错误] 导出自检未通过，权重不可信，请勿用于推理。')
        return 2
    return 0


def test_only(args: argparse.Namespace) -> int:
    """只用测试集评估已存在的权重（不训练）"""
    splits_dir = Path(args.splits)
    labels_root = Path(args.labels)
    keypoints_root = Path(args.keypoints)
    frames_root = Path(args.frames)
    out_path = Path(args.out)
    report_path = Path(args.report)

    if not out_path.exists():
        raise SystemExit(f'[错误] 找不到权重文件：{out_path}\n'
                         f'       请先运行 train_behavior.py 训练导出。')
    if not keypoints_root.exists():
        raise SystemExit(f'[错误] 找不到关键点目录：{keypoints_root}')
    test_file = splits_dir / 'test.txt'
    if not test_file.exists():
        raise SystemExit(f'[错误] 找不到划分文件：{test_file}\n'
                         f'       请先运行 scripts/split_dataset.py')

    stats = DatasetStats()
    print('[1/3] 读取测试集 ...')
    Xte, yte = build_dataset(splits_dir, labels_root, keypoints_root,
                             frames_root, 'test', args.iou, stats)
    if len(yte) == 0:
        raise SystemExit('[错误] 测试集没有可用样本，无法评测。')

    print('[2/3] 加载权重并评测 ...')
    z = np.load(str(out_path), allow_pickle=False)
    W = np.asarray(z['W'], dtype=np.float32)
    b = np.asarray(z['b'], dtype=np.float32)
    mean = np.asarray(z['scaler_mean'], dtype=np.float32)
    scale = np.asarray(z['scaler_scale'], dtype=np.float32)
    classes = [str(c) for c in z['classes']] if 'classes' in z else list(BEHAVIORS)

    xz = (Xte - mean) / scale
    logits = (W.T @ xz.T).T + b
    pred = np.argmax(logits, axis=1)
    acc = float(np.mean(pred == yte))

    present = sorted(set(int(v) for v in yte))
    labels_idx = sorted(set(present) | set(int(v) for v in pred))
    p, r, f, sup = precision_recall_fscore_support(
        yte, pred, labels=labels_idx, zero_division=0)
    per_class: Dict[str, object] = {}
    for i, ci in enumerate(labels_idx):
        name = classes[ci] if 0 <= ci < len(classes) else f'class_{ci}'
        per_class[name] = {
            'class_id': int(ci),
            'precision': round(float(p[i]), 6),
            'recall': round(float(r[i]), 6),
            'f1': round(float(f[i]), 6),
            'support': int(sup[i]),
        }
    cm = confusion_matrix(yte, pred, labels=labels_idx).tolist()

    print('[3/3] 生成报告 ...')
    report = {
        'mode': 'test_only',
        'weights': str(out_path),
        'iou_threshold': float(args.iou),
        'splits': {
            'test': {
                'n_samples': int(len(yte)),
                'top1_accuracy': round(acc, 6),
                'per_class': per_class,
                'confusion_matrix': cm,
                'confusion_matrix_class_ids': [int(c) for c in labels_idx],
            }
        },
        'data_stats': stats.as_dict(),
        'npz_shapes': {kk: list(np.asarray(z[kk]).shape) for kk in z.files},
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print('')
    print('=' * 60)
    print('测试集评测（--test-only，只评估不训练）')
    print('=' * 60)
    print(f'  样本数 = {len(yte)}')
    print(f'  Top-1 准确率 = {acc:.4f}')
    print(f'  丢弃的标注目标 = {stats.dropped_targets} / {stats.total_targets}')
    print(f'  报告已保存：{report_path}')
    print('=' * 60)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器（每个参数都有中文 help）"""
    p = argparse.ArgumentParser(
        description='训练 15 类课堂行为分类器（逻辑回归）并导出推理端权重 behavior.npz',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument('--splits', default='data/splits',
                   help='划分文件目录，需含 train.txt/val.txt/test.txt（默认 data/splits）')
    p.add_argument('--keypoints', default='data/labels/keypoints',
                   help='关键点根目录，形如 {视频名}/frame_%%06d.npy（默认 data/labels/keypoints）')
    p.add_argument('--labels', default='data/labels/behavior',
                   help='行为标注根目录，形如 {视频名}/frame_%%06d.txt，YOLO 格式（默认 data/labels/behavior）')
    p.add_argument('--out', default='backend/weights/behavior.npz',
                   help='导出的权重文件路径（默认 backend/weights/behavior.npz）')
    p.add_argument('--report', default='reports/behavior_train.json',
                   help='训练报告 JSON 输出路径（默认 reports/behavior_train.json）')
    p.add_argument('--iou', type=float, default=0.3,
                   help='标注框与关键点人体框的最小 IoU 匹配阈值（默认 0.3）')
    p.add_argument('--max-iter', type=int, default=3000,
                   help='逻辑回归最大迭代次数（默认 3000）')
    p.add_argument('--frames', default='data/frames',
                   help='抽帧图片根目录，用于把归一化标注框换算成像素框（默认 data/frames）')
    p.add_argument('--test-only', action='store_true',
                   help='只用测试集评估已存在的权重，不训练也不重新导出')
    p.add_argument('--balance', choices=['none', 'weight', 'resample'], default='none',
                   help='类别不平衡处理：none=不处理；weight=sklearn class_weight=balanced；'
                        'resample=对少数类重复采样到多数类数量（合并 SCB 数据时必须用，'
                        '严重低头样本量可达起立的 60 倍以上）')
    p.add_argument('--balance-max-factor', type=float, default=0.0,
                   help='resample 模式下少数类目标量相对多数类的比例上限（默认 0=不限制）')
    return p


def main() -> int:
    """脚本入口"""
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.test_only:
            return test_only(args)
        return train(args)
    except SystemExit:
        raise
    except Exception as e:
        eprint(f'[错误] 训练过程异常：{type(e).__name__}: {e}')
        return 1


if __name__ == '__main__':
    sys.exit(main())
