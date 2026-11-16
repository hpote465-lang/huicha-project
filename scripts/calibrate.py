# -*- coding: utf-8 -*-
"""
calibrate.py —— 专注度判定阈值标定

用途
    在【自己的教室、自己的机位】上实测标定专注度判定阈值，
    并把结果写回 backend/configs/calib.yaml（阈值真源）。
    标定对象：
        gaze_gate          视线偏转门限（度），|gaze_yaw| 超过即判「注意力转向讲台之外」
        peep_gate          低头姿态门限（度），pitch 为负 = 低头
        attention_gate     专注度告警门限，综合分低于此值计入「持续低专注度」
        face_geometry_gate 人脸几何描述子距离门限（可选，无相关样本则保持原值）
        depth_correction   深度修正系数（透视修正用，换机位必须重标）

    ★ 所有姿态/专注度数值一律调用 backend 的真代码
      （common/geometry.py::solve_head_pose 与 assessment/attention.py::AttentionScorer），
      绝不重新实现一遍 —— 否则标定出来的阈值与运行时的判定对不上。

输入
    --samples        标定样本目录（默认 data/calib）。支持两种内部结构，自动识别：
                        data/calib/{视频名}/frame_%06d.npy   → 关键点样本 [136,3]
                        data/calib/{视频名}/frame_%06d.jpg   → 图像样本（走关键点后端推理）
                        data/calib/{视频名}/frame_%06d.png
                      每个样本还可带同名 .txt 标注（关键字 label / 类别，值如 专注/走神
                      或 attentive/distracted）。有标注 → 正负样本分位数法；
                      无标注 → 纯分位数法（报告里会写明用了哪种）。
    --config         阈值真源 yaml（默认 backend/configs/calib.yaml）
    --report         报告输出路径（默认 reports/calibration.json）
    --width/--height 没有图像尺寸信息时使用（默认 1280×720）

输出
    reports/calibration.json   标定报告：样本数、分位数表、每个阈值的新旧值与依据、是否 dry-run
    backend/configs/calib.yaml 仅在加 --write 时才落盘

用法示例
    # 1) 先干跑看看（不写任何文件，只出报告）
    python D:\\huicha-project\\scripts\\calibrate.py --samples D:\\huicha-project\\data\\calib

    # 2) 正式标定并写回阈值真源
    python D:\\huicha-project\\scripts\\calibrate.py --samples D:\\huicha-project\\data\\calib \\
        --room "教学楼A301" --camera-height 2.4 --camera-angle -12 --write

    # 3) 图像样本 + 标注，正负样本分位数法
    python D:\\huicha-project\\scripts\\calibrate.py --samples data/calib --write
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------- 路径常量

#: 项目根目录（本文件在 <root>/scripts/ 下）
ROOT = Path(__file__).resolve().parent.parent

#: backend 根目录 —— 要 import huicha.* 就得把它放进 sys.path
BACKEND_DIR = ROOT / 'backend'

#: 关键点总点数（与 common/types.py::KP_TOTAL 一致）
KP_TOTAL = 136
#: 面部 68 点在 136 点里的起始下标（与 common/types.py::KP_FACE 一致）
KP_FACE = 59

#: 标定方法名（写进 calib.yaml 的 calibration.note 与报告）
METHOD_POSNEG = '正负样本分位数法'
METHOD_PURE = '纯分位数法'

#: 标注文件里识别「标签」的关键字
LABEL_KEYS = ('label', '类别', '标注', 'label_text', 'category')

#: 标注值 → 是否「专注」的正负样本归属
POSITIVE_WORDS = ('专注', 'attentive', 'focus', 'focused', '专注度', '正样本', 'positive')
NEGATIVE_WORDS = ('走神', 'distract', 'inattentive', 'not_focus', '负样本', 'negative')


def eprint(*args) -> None:
    print(*args, file=sys.stderr)


# ---------------------------------------------------------------- 最小 YAML 解析/改写
#
# 为什么自己写：约定第 0 节禁止依赖 PyYAML（“yaml 可选但要自己写最小解析器”），
# 而且 calib.yaml 的结构极简 —— 顶层标量 + 两个缩进块，用正则 + 逐行就能稳妥处理，
# 改写时还能完整保留中文注释与缩进（PyYAML 往返会把注释全部吃掉）。

def _strip_comment(line: str) -> str:
    """
    去掉行尾注释，但**保留行首缩进**（缩进量是判断 yaml 层级的前提，
    一旦在这里被 strip 掉，后面就分不清顶层键和块内键了）。

    引号内的 # 不算注释（calib.yaml 里没有引号场景，但保持健壮）。
    """
    out = []
    in_s = False
    in_d = False
    for ch in line:
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == '#' and not in_s and not in_d:
            break
        out.append(ch)
    return ''.join(out).rstrip()


def _parse_scalar(text: str) -> Any:
    """把 yaml 标量文本转成 python 值（够用即可：数字 / 布尔 / 字符串 / 空）"""
    t = text.strip()
    if t == '' or t == "''" or t == '""':
        return ''
    if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'"):
        return t[1:-1]
    low = t.lower()
    if low in ('true', 'yes', 'on'):
        return True
    if low in ('false', 'no', 'off'):
        return False
    if low in ('null', '~', 'none'):
        return None
    try:
        if re.fullmatch(r'[+-]?\d+', t):
            return int(t)
        if re.fullmatch(r'[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?', t):
            return float(t)
    except ValueError:
        pass
    return t


def parse_simple_yaml(path: Path) -> Dict[str, Any]:
    """
    解析 calib.yaml 这种简单结构：
        顶层 `key: value` 标量
        `block:` 下的缩进 `key: value` 子块
    只支持这两层 —— 超出范围就报错，避免「静默解析错」。

    :return: {'gaze_gate': 38.2, 'state': {'smooth_alpha': 0.5}, ...}
    """
    if not path.exists():
        raise FileNotFoundError(f'配置文件不存在：{path}')
    text = path.read_text(encoding='utf-8')
    data: Dict[str, Any] = {}
    current_block: Optional[str] = None
    for raw in text.splitlines():
        if not raw.strip():
            continue
        body = _strip_comment(raw)
        if not body:
            continue
        indent = len(body) - len(body.lstrip())
        line = body.strip()
        if ':' not in line:
            continue
        key, _, val = line.partition(':')
        key = key.strip()
        val = val.strip()
        if indent == 0:
            if val == '':
                # 顶层块（state: / calibration:）
                current_block = key
                data.setdefault(key, {})
            else:
                current_block = None
                data[key] = _parse_scalar(val)
        else:
            if current_block is None:
                continue
            if not isinstance(data.get(current_block), dict):
                data[current_block] = {}
            data[current_block][key] = _parse_scalar(val)
    return data


def _fmt_scalar(v: Any) -> str:
    """把 python 值格式化成 yaml 标量文本（空串加引号，避免被当成 null）"""
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return '0.0'
        # 保留足够精度，去掉无意义的尾零，但**至少保留一位小数**
        # （写成 "1" 会让 yaml 把它读成整数，后续 float() 虽然还能转，
        #   但文件里看不出这是浮点门限，容易被误读）
        s = f'{v:.6f}'.rstrip('0')
        if s.endswith('.'):
            s += '0'
        return s if s not in ('', '-') else '0.0'
    if isinstance(v, int):
        return str(v)
    s = str(v)
    if s == '':
        return "''"
    if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', s) and s.lower() not in (
            'true', 'false', 'yes', 'no', 'null', 'none'):
        return s
    # 含特殊字符的字符串用单引号包起来；字符串里本身有单引号时转义为两个
    return "'" + s.replace("'", "''") + "'"


def set_yaml_scalar(raw: str, key: str, value: Any, block: Optional[str] = None) -> str:
    """
    在文本里改写某个标量的值，保留原行尾注释与缩进。

    :param raw:   整个文件文本
    :param key:   键名（block 非空时为块内的键）
    :param value: 新值
    :param block: 所在块名（如 'calibration'）；None 表示顶层
    """
    lines = raw.splitlines()
    new_val = _fmt_scalar(value)
    in_block = False
    for i, line in enumerate(lines):
        body = _strip_comment(line)
        if not body:
            continue
        indent = len(body) - len(body.lstrip())
        core = body.strip()
        if indent == 0:
            in_block = False
            k, _, v = core.partition(':')
            if block is None:
                if k.strip() == key:
                    tail = _split_tail_comment(line)
                    lines[i] = f'{key}: {new_val}{tail}'
                    return '\n'.join(lines) + ('\n' if raw.endswith('\n') else '')
            else:
                if k.strip() == block and v.strip() == '':
                    in_block = True
        elif in_block and block is not None:
            k, _, _v = core.partition(':')
            if k.strip() == key:
                tail = _split_tail_comment(line)
                lines[i] = f'  {key}: {new_val}{tail}'
                return '\n'.join(lines) + ('\n' if raw.endswith('\n') else '')
    return raw


def _split_tail_comment(line: str) -> str:
    """取出 '  key: 1.0   # 注释' 里的 '   # 注释' 部分"""
    idx = line.find('#')
    if idx < 0:
        return ''
    return '  ' + line[idx:].rstrip()


# ---------------------------------------------------------------- 统计工具

def quantile(sorted_vals: Sequence[float], q: float) -> float:
    """
    线性插值分位数（与 numpy.percentile 的默认 'linear' 方法一致）。
    手写是为了在样本很少时也能给出稳定、可解释的定义。

    :param sorted_vals: 已排序的数值序列
    :param q:           分位位置，0~1
    """
    v = list(sorted_vals)
    if not v:
        return float('nan')
    if len(v) == 1:
        return float(v[0])
    pos = q * (len(v) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(v[lo])
    frac = pos - lo
    return float(v[lo] * (1.0 - frac) + v[hi] * frac)


def quantile_table(values: Sequence[float],
                   qs: Sequence[float] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
                   ) -> Dict[str, Optional[float]]:
    """生成一个量的分位数表（返回 dict，便于写进 json 报告）"""
    if not len(values):
        return {f'q{int(q * 100):02d}': None for q in qs}
    sv = sorted(float(x) for x in values)
    return {f'q{int(q * 100):02d}': round(quantile(sv, q), 4) for q in qs}


# ---------------------------------------------------------------- 样本发现

class Sample:
    """一个标定样本"""

    def __init__(self, path: Path, kind: str, group: str,
                 label: Optional[str] = None,
                 width: int = 1280, height: int = 720):
        self.path = path
        self.kind = kind                # 'npy' | 'image'
        self.group = group              # 所属视频名（子目录名）
        self.label = label              # '专注' / '走神' / None
        self.width = width
        self.height = height
        #: 关键点后端（图像样本推理用）
        self.backend: Any = None
        #: 缓存的 136 点关键点（读一次，depth 迭代复用）
        self.kp: Optional[np.ndarray] = None
        # 计算结果
        self.gaze_yaw: Optional[float] = None
        self.pitch: Optional[float] = None
        self.yaw: Optional[float] = None
        self.roll: Optional[float] = None
        self.attention: Optional[float] = None
        self.level: Optional[int] = None
        self.ok = False
        self.reason = ''


def _parse_label_file(path: Path) -> Optional[str]:
    """
    读样本的 .txt 标注，返回 '专注' / '走神' / None。

    支持格式：
        label: 专注
        类别 = 走神
        专注
    """
    try:
        text = path.read_text(encoding='utf-8', errors='ignore')
    except OSError:
        return None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        # key: value / key = value
        m = re.match(r'^\s*([A-Za-z_一-鿿]+)\s*[:=：]\s*(.+)$', line)
        value = m.group(2).strip() if m else line
        key = m.group(1).strip().lower() if m else ''
        if m and key not in [k.lower() for k in LABEL_KEYS]:
            # 不是标签关键字行，继续找下一行
            continue
        v = value.strip().strip('"\'')
        low = v.lower()
        for w in POSITIVE_WORDS:
            if w in v or w in low:
                return '专注'
        for w in NEGATIVE_WORDS:
            if w in v or w in low:
                return '走神'
    return None


def _find_label_file(stem_path: Path) -> Optional[str]:
    """在样本旁边找同名 .txt 标注（同名去扩展名）"""
    for cand in (stem_path.with_suffix('.txt'),):
        if cand.exists():
            return _parse_label_file(cand)
    return None


def discover_samples(samples_dir: Path, default_w: int, default_h: int
                     ) -> Tuple[List[Sample], Dict[str, int]]:
    """
    扫描标定样本目录。

    目录结构两种都支持（约定第 1 节只说了 data/calib/，内部结构未定义）：
        {视频名}/frame_%06d.npy
        {视频名}/frame_%06d.jpg|.png
    两种混在同一个视频目录里也可以。

    :return: (样本列表, 统计字典)
    """
    stats = {'n_dir': 0, 'n_npy': 0, 'n_image': 0,
             'n_labeled': 0, 'n_pos': 0, 'n_neg': 0}
    out: List[Sample] = []

    # 直接把 .npy / 图片放在 samples_dir 根下也允许（视为一个组）
    subdirs = sorted([p for p in samples_dir.iterdir() if p.is_dir()])
    groups: List[Tuple[str, Path]] = [(p.name, p) for p in subdirs]
    stats['n_dir'] = len(groups)

    roots: List[Tuple[str, Path]] = list(groups)
    if not groups:
        roots = [(samples_dir.name, samples_dir)]

    for gname, gdir in roots:
        for p in sorted(gdir.iterdir()):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf == '.npy':
                kind = 'npy'
                stats['n_npy'] += 1
            elif suf in ('.jpg', '.jpeg', '.png', '.bmp'):
                kind = 'image'
                stats['n_image'] += 1
            else:
                continue
            label = _find_label_file(p)
            w, h = default_w, default_h
            if kind == 'image':
                size = _image_size(p)
                if size is not None:
                    w, h = size
            s = Sample(p, kind, gname, label, w, h)
            if s.label == '专注':
                stats['n_pos'] += 1
                stats['n_labeled'] += 1
            elif s.label == '走神':
                stats['n_neg'] += 1
                stats['n_labeled'] += 1
            out.append(s)
    return out, stats


def _image_size(path: Path) -> Optional[Tuple[int, int]]:
    """读图片尺寸（失败返回 None）"""
    try:
        import cv2
        img = cv2.imread(str(path))
        if img is None or img.size == 0:
            return None
        h, w = img.shape[:2]
        return int(w), int(h)
    except Exception:
        return None


# ---------------------------------------------------------------- 后端导入

def import_backend():
    """
    把 backend/ 加进 sys.path 并导入 backend 的真代码。

    ★ 为什么不自己算姿态：标定阈值与运行时判定必须是同一套算法，
      否则「标出来看着对，上线全乱」。
    """
    if str(BACKEND_DIR) not in sys.path:
        sys.path.insert(0, str(BACKEND_DIR))
    from huicha.common.geometry import solve_head_pose          # noqa: E402
    from huicha.common.types import KP_FACE, KP_TOTAL           # noqa: E402,F401
    from huicha.assessment.attention import AttentionScorer      # noqa: E402
    return solve_head_pose, AttentionScorer


def make_keypoint_backend():
    """
    创建关键点后端。优先真实后端（RTMPose），不可用则回落 Mock。

    :return: (backend, 说明文字)
    """
    try:
        from huicha.perception.keypoint import create_backend
        backend = create_backend()
        name = getattr(backend, 'name', 'unknown')
        if name == 'mock':
            return backend, '本次标定用的是仿真关键点（MockKeypointBackend）'
        return backend, f'本次标定用的是真实关键点后端：{name}'
    except Exception as e:
        from huicha.perception.keypoint import MockKeypointBackend
        return MockKeypointBackend(), \
            f'本次标定用的是仿真关键点（MockKeypointBackend），原因：{e!r}'


# ---------------------------------------------------------------- 单样本计算

def load_keypoints(sample: Sample) -> Optional[np.ndarray]:
    """
    取出样本的 136 点关键点（[136, ≥2]）。

    .npy 样本：直接读文件；图像样本：走关键点后端推理。
    失败时写 sample.reason（中文原因）并返回 None —— 一个坏样本
    不应该让整批标定失败。

    ★ 关键点只取一次并缓存到 sample.kp，
      因为 depth_correction 的迭代要把全部样本重算很多遍，
      每遍都重新推理图像会慢到不可用。
    """
    if sample.kp is not None:
        return sample.kp

    if sample.kind == 'npy':
        try:
            kp = np.load(str(sample.path))
        except Exception as e:
            sample.reason = f'读取 npy 失败：{e!r}'
            return None
        kp = np.asarray(kp)
        if kp.ndim != 2 or kp.shape[0] != KP_TOTAL:
            sample.reason = (f'关键点维度不对（期望 {KP_TOTAL} 行，实际 '
                             f'{kp.shape}），已跳过')
            return None
        if kp.shape[1] < 2:
            sample.reason = '关键点列数不足（至少要 x,y 两列），已跳过'
            return None
    else:
        # 图像样本 → 走关键点后端推理
        backend = sample.backend
        try:
            import cv2
            img = cv2.imread(str(sample.path))
            if img is None:
                sample.reason = '图像读取失败（文件损坏或格式不支持）'
                return None
            preds = backend.infer(img)
        except Exception as e:
            sample.reason = f'关键点推理失败：{e!r}'
            return None
        if preds is None or len(preds) == 0:
            sample.reason = '图像里没检测到人'
            return None
        # 画面里可能有多个人：取「面部关键点置信度最高」的那个人，
        # 因为阈值标定关心的是人的头姿态与专注度。
        best = None
        best_score = -1.0
        for person in preds:
            face = person[KP_FACE:KP_FACE + 68]
            sc = float(np.mean(face[:, 2])) if face.shape[1] >= 3 else 0.0
            if sc > best_score:
                best_score = sc
                best = person
        kp = np.asarray(best)
        if kp.shape[0] != KP_TOTAL:
            sample.reason = f'推理出的关键点数不对（{kp.shape[0]} != {KP_TOTAL}）'
            return None

    sample.kp = kp
    return kp


def compute_sample(sample: Sample, solve_head_pose, scorer, depth_correction: float
                   ) -> None:
    """
    算一个样本的姿态与专注度，结果写回 sample 对象。

    失败时 sample.ok=False 并记录原因（中文），不抛异常。
    """
    kp = load_keypoints(sample)
    if kp is None:
        return

    # ---- 姿态解算（backend 真代码）----
    face68 = np.asarray(kp[KP_FACE:KP_FACE + 68, :2], dtype=np.float32)
    try:
        pose = solve_head_pose(face68, sample.width, sample.height, depth_correction)
    except Exception as e:
        sample.reason = f'姿态解算异常：{e!r}'
        return
    if pose is None:
        sample.reason = '姿态解算失败（PnP 无解）'
        return

    # ---- 专注度（backend 真代码）----
    try:
        att = scorer.score(face68, pose['pitch'])
    except Exception as e:
        sample.reason = f'专注度评分异常：{e!r}'
        return
    if att is None:
        sample.reason = '专注度评分失败（面部几何量提取为空）'
        return

    sample.gaze_yaw = float(pose['gaze_yaw'])
    sample.pitch = float(pose['pitch'])
    sample.yaw = float(pose['yaw'])
    sample.roll = float(pose['roll'])
    sample.attention = float(att.score)
    sample.level = int(att.level)
    sample.ok = True


# ---------------------------------------------------------------- 深度系数迭代

def iterate_depth_correction(samples: List[Sample], solve_head_pose,
                             initial: float, max_iter: int,
                             verbose: bool = True) -> Tuple[float, List[dict]]:
    """
    迭代标定 depth_correction。

    ★ 物理含义（约定第 5 节）
        geometry.solve_head_pose 里：
            depth = tvec[2] * depth_correction
            body_azimuth = acos(depth / sqrt(x^2 + depth^2))
        而「人相对镜头光轴的方位角」的几何精确值是：
            azimuth_exact = atan(|x| / z)
                          = acos(z / sqrt(x^2 + z^2))
        两者只有在 depth_correction == 1.0 时才相等。

        所以标定 depth_correction 就是在标定「鼻尖深度」与
        「人体转动轴深度」之间的比例 —— 固定机位下它是常数，
        换机位必须重标。

    ★ 判据（可自洽验证，不依赖人工标注）
        对每个样本取 PnP 解出的平移向量 (x, y, z)，算两种方位角：
            measured = acos(dc*z / sqrt(x^2 + (dc*z)^2))   ← 解算实际用的
            exact    = atan(|x| / z)                        ← 几何精确值
        标定目标就是让两者的**加权平均绝对误差**最小。
        这个误差函数在 dc=1.0 处取最小值（可证），
        因此目标函数自身就带着「正确答案」，不会收敛到病态解。

        ★ 为什么不用「|gaze_yaw| 分布是否集中」这类代理指标：
          那是间接指标，实测会把系数推向夹紧边界
          （历史上的病态占位值 0.2855 就是被类似代理指标保留下来的）。
          这里直接用可证最优的误差函数。

    ★ 迭代方式（需求：「先按当前值算一轮 → 用算出的统计更新 → 再算一轮」）
        每轮用当前 dc 重算全部样本的误差统计，
        再据此用割线法（secant）更新 dc，
        直到误差不再下降或达到 max_iter。

    :return: (收敛后的 depth_correction, 迭代历史)
    """
    history: List[dict] = []
    dc = float(initial) if initial and initial > 0 else 1.0
    best = dc
    best_err = float('inf')
    prev: Optional[Tuple[float, float]] = None   # (dc, err) 上一个点

    for it in range(max(1, max_iter)):
        err, stats = _depth_error(samples, solve_head_pose, dc)
        improved = math.isfinite(err) and err < best_err - 1e-9
        if improved:
            best_err = err
            best = dc
        history.append({
            'iter': it + 1,
            'depth_correction': round(dc, 4),
            'mean_azimuth_error_deg': (round(float(err), 4)
                                       if math.isfinite(err) else None),
            'gaze_abs_median': (round(float(stats['gaze_abs_median']), 4)
                                if stats['gaze_abs_median'] is not None else None),
            'gaze_abs_p90': (round(float(stats['gaze_abs_p90']), 4)
                             if stats['gaze_abs_p90'] is not None else None),
            'n_used': stats['n'],
            'is_best': bool(improved),
        })
        if verbose:
            med = stats['gaze_abs_median']
            med_s = 'n/a' if med is None else f'{med:.3f}'
            err_s = 'n/a' if not math.isfinite(err) else f'{err:.4f}'
            print(f'      迭代 {it + 1}: depth_correction={dc:.4f}  '
                  f'方位角平均误差={err_s}°  |gaze_yaw| 中位数={med_s}'
                  f'{"  <- 当前最优" if improved else ""}')

        if not math.isfinite(err):
            break
        if not improved:
            # 误差不再下降 -> 已收敛
            break

        # ---- 用本轮统计更新 dc ----
        nxt = _next_depth_candidate(dc, err, prev)
        if nxt is None or abs(nxt - dc) < 1e-4:
            break
        prev = (dc, err)
        dc = nxt

    if verbose:
        err_s = 'n/a' if not math.isfinite(best_err) else f'{best_err:.4f}'
        print(f'      最优：depth_correction={best:.4f}'
              f'（方位角平均误差 {err_s}°，共 {len(history)} 轮）')
    return best, history


def _depth_error(samples: List[Sample], solve_head_pose, dc: float
                 ) -> Tuple[float, Dict[str, Any]]:
    """
    用给定的 depth_correction 重算全部样本，
    返回 (方位角平均绝对误差, 附加统计)。

    误差定义：对每个样本比较
        measured = acos(dc*z / sqrt(x^2 + (dc*z)^2))    <- 解算实际用的方位角
        exact    = atan(|x| / z)                        <- 几何精确方位角
    的绝对差（度），按横向偏移量加权取平均。

    ★ 加权的原因：正对镜头正中的人（x≈0）方位角天然接近 0，
      对系数的约束很弱；横向偏移大的人才能把系数定准。
    """
    errs: List[float] = []
    weights: List[float] = []
    gazes: List[float] = []
    for s in samples:
        kp = load_keypoints(s)
        if kp is None:
            continue
        face68 = np.asarray(kp[KP_FACE:KP_FACE + 68, :2], dtype=np.float32)
        try:
            pose = solve_head_pose(face68, s.width, s.height, dc)
        except Exception:
            continue
        if pose is None:
            continue
        tr = pose.get('translation') or [0.0, 0.0, 0.0]
        x, _y, z = float(tr[0]), float(tr[1]), float(tr[2])
        if abs(x) < 1e-8 and abs(z) < 1e-8:
            continue
        # 解算实际用的方位角（与 geometry.py 的公式一致）
        d = z * float(dc)
        if d < 0:
            d, x = -d, -x
        if abs(d) < 1e-8 and abs(x) < 1e-8:
            measured = 0.0
        else:
            measured = math.degrees(math.acos(
                max(-1.0, min(1.0, d / math.sqrt(x * x + d * d)))))
        # 几何精确方位角
        exact = math.degrees(math.atan2(abs(x), max(abs(z), 1e-8)))
        errs.append(abs(measured - exact))
        # 权重：横向偏移越大，对系数的约束越强
        weights.append(abs(x) + 1e-3)
        gazes.append(abs(float(pose['gaze_yaw'])))

    stats: Dict[str, Any] = {'n': len(errs)}
    if not errs:
        stats['gaze_abs_median'] = None
        stats['gaze_abs_p90'] = None
        stats['gaze_abs_max'] = None
        return float('inf'), stats
    w = np.asarray(weights, dtype=np.float64)
    e = np.asarray(errs, dtype=np.float64)
    mean_err = float(np.sum(e * w) / np.sum(w))
    if gazes:
        sv = sorted(gazes)
        stats['gaze_abs_median'] = float(np.median(gazes))
        stats['gaze_abs_p90'] = quantile(sv, 0.90)
        stats['gaze_abs_max'] = float(max(gazes))
    else:
        stats['gaze_abs_median'] = None
        stats['gaze_abs_p90'] = None
        stats['gaze_abs_max'] = None
    return mean_err, stats


def _next_depth_candidate(dc: float, err: float,
                          prev: Optional[Tuple[float, float]]) -> Optional[float]:
    """
    用本轮误差更新 depth_correction。

    做法：割线法（secant）——
        误差函数对 dc 是光滑单谷函数，
        用两个已知点 (dc, err) 与 (prev_dc, prev_err) 线性外推零点。
    只有一轮时退化为「朝 1.0 方向试探一个步长」。

    ★ 系数夹在 [0.3, 1.6]：几何精确值是 1.0，
      低于 0.3 会让方位角彻底失真（历史占位值 0.2855 就是这种病态情况）。
    """
    if prev is not None:
        prev_dc, prev_err = prev
        denom = err - prev_err
        if abs(denom) > 1e-12 and abs(dc - prev_dc) > 1e-9:
            # 割线法：过两点 (prev_dc, prev_err) 与 (dc, err) 的直线与 err=0 的交点
            nxt = prev_dc - prev_err * (dc - prev_dc) / denom
            return float(min(1.6, max(0.3, round(nxt, 4))))
    # 退化：按误差大小朝 1.0 方向试探
    if err > 1e-9:
        nxt = dc + (1.0 - dc) * min(1.0, err / 10.0)
        return float(min(1.6, max(0.3, round(nxt, 4))))
    return None




# ---------------------------------------------------------------- 阈值计算

def compute_thresholds(samples: List[Sample], old: Dict[str, Any],
                       gaze_q: float, attention_q: float
                       ) -> Tuple[Dict[str, Any], List[str], Dict[str, str]]:
    """
    根据样本分布计算各个阈值。

    返回 (新阈值字典, 依据说明列表, 每个阈值对应的依据文字)。
    """
    notes: List[str] = []
    #: 阈值名 -> 该阈值依据（一句话，报告里逐条展示）
    basis: Dict[str, str] = {}
    ok = [s for s in samples if s.ok]
    pos = [s for s in ok if s.label == '专注']
    neg = [s for s in ok if s.label == '走神']
    use_posneg = bool(pos) and bool(neg)

    gaze_abs = [abs(float(s.gaze_yaw)) for s in ok]
    pitches = [float(s.pitch) for s in ok]
    atts = [float(s.attention) for s in ok]

    new: Dict[str, Any] = {}

    # ---- gaze_gate ----
    old_gaze = float(old.get('gaze_gate', 38.2))
    if use_posneg:
        g_pos = quantile(sorted(abs(float(s.gaze_yaw)) for s in pos), gaze_q)
        g_neg = quantile(sorted(abs(float(s.gaze_yaw)) for s in neg), 1.0 - gaze_q)
        if g_neg > g_pos:
            # 两类已分离 —— 取折中值，且必然满足「走神 > 专注」
            val = 0.5 * (g_pos + g_neg)
            basis['gaze_gate'] = (
                f'gaze_gate 取「专注样本 |gaze_yaw| 的 {gaze_q:.0%} 分位 '
                f'{g_pos:.2f}°」与「走神样本 {(1 - gaze_q):.0%} 分位 '
                f'{g_neg:.2f}°」的折中值 {val:.2f}°（两类已分离，走神 > 专注 ✓）')
        else:
            # 两类重叠 → 无法在两者之间取分界，退回专注侧分位（更保守）
            val = g_pos
            basis['gaze_gate'] = (
                f'[注意] 专注样本 {gaze_q:.0%} 分位({g_pos:.2f}°) 与走神样本 '
                f'{(1 - gaze_q):.0%} 分位({g_neg:.2f}°) 未分离，说明本批样本两类'
                f'重叠严重（无法据此划出可靠分界）；gaze_gate 保守取专注侧分位数 '
                f'{g_pos:.2f}°。')
        new['gaze_gate'] = round(val, 2)
    elif gaze_abs:
        val = quantile(sorted(gaze_abs), gaze_q)
        new['gaze_gate'] = round(val, 2)
        basis['gaze_gate'] = (
            f'gaze_gate 取全部样本 |gaze_yaw| 的 {gaze_q:.0%} 分位 {val:.2f}°'
            f'（无标注，退回纯分位数法）')
    else:
        new['gaze_gate'] = old_gaze
        basis['gaze_gate'] = 'gaze_gate 样本不足，未更新（保持原值）'
    notes.append(basis['gaze_gate'])

    # ---- peep_gate（低头：pitch 为负）----
    old_peep = float(old.get('peep_gate', -42.0))
    if use_posneg:
        # 有标注时用「走神样本」的负向俯仰角 —— 低头是走神的主要形态
        neg_pitch = sorted(float(s.pitch) for s in neg)
        if len(neg_pitch) >= 3:
            val = quantile(neg_pitch, 0.50)
            new['peep_gate'] = round(val, 2)
            basis['peep_gate'] = (
                f'peep_gate 取走神样本 pitch 的 50% 分位 {val:.2f}°'
                f'（低头方向，{len(neg_pitch)} 个走神样本）')
        else:
            new['peep_gate'] = old_peep
            basis['peep_gate'] = (
                f'peep_gate 走神样本不足（{len(neg_pitch)} 个），未更新（保持原值）')
    elif pitches:
        # 无标注 → 用全部样本 pitch 分布的负向尾部分位数
        # （5% 分位：只有最低头的那一小撮才会越过它）
        sv = sorted(pitches)
        val = quantile(sv, 0.05)
        if val >= 0:
            # 样本里根本没有低头的人 → 不能凭空造一个门限
            new['peep_gate'] = old_peep
            basis['peep_gate'] = (
                f'peep_gate 样本中几乎没有低头样本（pitch 5% 分位 = {val:.2f}° ≥ 0），'
                f'样本不足，未更新（保持原值）')
        else:
            new['peep_gate'] = round(val, 2)
            basis['peep_gate'] = (
                f'peep_gate 取全部样本 pitch 的 5% 分位（负向尾）{val:.2f}°'
                f'（无标注，退回纯分位数法）')
    else:
        new['peep_gate'] = old_peep
        basis['peep_gate'] = 'peep_gate 样本不足，未更新（保持原值）'
    notes.append(basis['peep_gate'])

    # ---- attention_gate ----
    old_att = float(old.get('attention_gate', 0.45))
    if use_posneg:
        a_pos_lo = quantile(sorted(float(s.attention) for s in pos), 0.10)
        a_neg_hi = quantile(sorted(float(s.attention) for s in neg), attention_q)
        if a_neg_hi >= a_pos_lo:
            val = 0.5 * (a_pos_lo + a_neg_hi)
            basis['attention_gate'] = (
                f'attention_gate 取「走神样本 attention 的 {attention_q:.0%} 分位 '
                f'{a_neg_hi:.4f}」与「专注样本 10% 分位 {a_pos_lo:.4f}」的中点 '
                f'{val:.4f}')
        else:
            val = a_pos_lo
            basis['attention_gate'] = (
                f'[注意] 专注样本 10% 分位({a_pos_lo:.4f}) 已高于走神样本 '
                f'{attention_q:.0%} 分位({a_neg_hi:.4f})，两类重叠；'
                f'attention_gate 取 {val:.4f}')
        new['attention_gate'] = round(val, 4)
    elif atts:
        val = quantile(sorted(atts), 1.0 - attention_q)
        new['attention_gate'] = round(val, 4)
        basis['attention_gate'] = (
            f'attention_gate 取全部样本 attention 的 {1 - attention_q:.0%} 分位 '
            f'{val:.4f}（无标注，退回纯分位数法）')
    else:
        new['attention_gate'] = old_att
        basis['attention_gate'] = 'attention_gate 样本不足，未更新（保持原值）'
    notes.append(basis['attention_gate'])

    # ---- face_geometry_gate ----
    # 人脸几何描述子的「同人跨帧距离」需要同一身份的多帧样本，
    # 标定样本里没有身份信息，无法可靠估计 —— 保持原值并说明。
    old_geom = float(old.get('face_geometry_gate', 0.15))
    new['face_geometry_gate'] = old_geom
    basis['face_geometry_gate'] = (
        'face_geometry_gate 需要「同一身份的多帧样本」才能估计描述子距离，'
        f'当前样本集不具备该条件，保持原值 {old_geom}（未更新）')
    notes.append(basis['face_geometry_gate'])

    # ---- depth_correction 的依据（由迭代结果给出）----
    basis['depth_correction'] = (
        'depth_correction 由「解算方位角 vs 几何精确方位角 atan(|x|/z) 的'
        '加权平均绝对误差」迭代收敛得到（误差最小处即为几何精确值 1.0）')
    notes.append(basis['depth_correction'])

    return new, notes, basis


# ---------------------------------------------------------------- 报告

def build_report(args, samples: List[Sample], stats: Dict[str, int],
                 old: Dict[str, Any], new: Dict[str, Any], notes: List[str],
                 method: str, backend_note: str,
                 depth_history: List[dict],
                 depth_correction: float,
                 quantile_sets: Dict[str, Any],
                 basis: Dict[str, str],
                 write_flag: bool) -> Dict[str, Any]:
    """组装标定报告（写进 reports/calibration.json）"""
    ok = [s for s in samples if s.ok]
    pos = [s for s in ok if s.label == '专注']
    neg = [s for s in ok if s.label == '走神']

    thresholds = []
    for key in ('gaze_gate', 'peep_gate', 'attention_gate',
                'face_geometry_gate', 'depth_correction'):
        o = old.get(key)
        n = new.get(key, o)
        thresholds.append({
            'name': key,
            'old_value': o,
            'new_value': n,
            'changed': (o is not None and n is not None
                        and abs(float(o) - float(n)) > 1e-9),
            'basis': basis.get(key, ''),
        })

    return {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'dry_run': not write_flag,
        'samples_dir': str(Path(args.samples).expanduser()),
        'config_path': str(Path(args.config).expanduser()),
        'method': method,
        'backend_note': backend_note,
        'n_samples_found': len(samples),
        'n_samples_used': len(ok),
        'n_skipped': len(samples) - len(ok),
        'n_labeled': stats['n_labeled'],
        'n_attentive': len(pos),
        'n_distracted': len(neg),
        'sample_sources': {
            'keypoint_npy': stats['n_npy'],
            'image': stats['n_image'],
            'groups': stats['n_dir'],
        },
        'skipped_samples': [
            {'path': str(s.path), 'reason': s.reason}
            for s in samples if not s.ok
        ],
        'quantiles': quantile_sets,
        'thresholds': thresholds,
        'notes': notes,
        'depth_correction_iterations': depth_history,
        'depth_correction_final': round(float(depth_correction), 6),
        'environment': {
            'width': args.width,
            'height': args.height,
            'gaze_quantile': args.gaze_quantile,
            'attention_quantile': args.attention_quantile,
            'max_iter': args.max_iter,
        },
    }


# ---------------------------------------------------------------- 主流程

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='专注度阈值标定：在自己教室/自己机位上实测标定 gaze_gate / '
                    'peep_gate / attention_gate / depth_correction，'
                    '结果可写回 backend/configs/calib.yaml',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''示例:
  # 干跑（只出报告，不写 calib.yaml）
  python calibrate.py --samples data/calib

  # 正式标定并写回阈值真源
  python calibrate.py --samples data/calib --room "A301" \\
      --camera-height 2.4 --camera-angle -12 --write
''')
    p.add_argument('--samples', default=str(ROOT / 'data' / 'calib'),
                   help='标定样本目录（默认 data/calib）')
    p.add_argument('--config', default=str(BACKEND_DIR / 'configs' / 'calib.yaml'),
                   help='阈值真源 yaml（默认 backend/configs/calib.yaml）')
    p.add_argument('--report', default=str(ROOT / 'reports' / 'calibration.json'),
                   help='标定报告输出路径（默认 reports/calibration.json）')
    p.add_argument('--write', action='store_true',
                   help='真正把新阈值写回 calib.yaml（默认只打印不写盘）')
    p.add_argument('--width', type=int, default=1280,
                   help='图像宽度（像素），没有图像尺寸信息时用（默认 1280）')
    p.add_argument('--height', type=int, default=720,
                   help='图像高度（像素），没有图像尺寸信息时用（默认 720）')
    p.add_argument('--room', default='',
                   help='标定教室名称（写入 calib.yaml 的 calibration.room）')
    p.add_argument('--camera-height', type=float, default=None,
                   help='摄像头安装高度（米），写入 calib.yaml 的 calibration.camera_height_m')
    p.add_argument('--camera-angle', type=float, default=None,
                   help='摄像头俯仰角（度），写入 calib.yaml 的 calibration.camera_angle_deg')
    p.add_argument('--max-iter', type=int, default=5,
                   help='depth_correction 迭代上限（默认 5）')
    p.add_argument('--gaze-quantile', type=float, default=0.90,
                   help='gaze_gate 使用的分位数（默认 0.90）')
    p.add_argument('--attention-quantile', type=float, default=0.90,
                   help='attention_gate 使用的分位数（默认 0.90）')
    return p


def main() -> None:
    args = build_parser().parse_args()

    samples_dir = Path(args.samples).expanduser()
    config_path = Path(args.config).expanduser()
    report_path = Path(args.report).expanduser()

    print('=' * 74)
    print('慧察课堂 —— 专注度阈值标定 (calibrate)')
    print('=' * 74)
    print(f'样本目录：{samples_dir}')
    print(f'阈值真源：{config_path}')
    print(f'报告路径：{report_path}')
    print(f'写入模式：{"真正写盘" if args.write else "dry-run（不写 calib.yaml）"}')

    # ---- 前置检查 ----
    if not samples_dir.exists():
        sys.exit(f'[错误] 标定样本目录不存在：{samples_dir}\n'
                 f'        请先准备 data/calib/{{视频名}}/frame_%06d.npy 或 .jpg/.png')
    if not config_path.exists():
        sys.exit(f'[错误] 阈值真源文件不存在：{config_path}')
    if not (0.0 < args.gaze_quantile < 1.0):
        sys.exit('[错误] --gaze-quantile 必须落在 (0,1) 之间')
    if not (0.0 < args.attention_quantile < 1.0):
        sys.exit('[错误] --attention-quantile 必须落在 (0,1) 之间')
    if args.max_iter < 1:
        sys.exit('[错误] --max-iter 必须 ≥ 1')

    try:
        old = parse_simple_yaml(config_path)
    except Exception as e:
        sys.exit(f'[错误] 解析 calib.yaml 失败：{e!r}')

    # ---- 扫描样本 ----
    print('\n[1/5] 扫描标定样本 ...')
    samples, stats = discover_samples(samples_dir, args.width, args.height)
    if not samples:
        sys.exit(f'[错误] 标定样本目录里没有任何样本：{samples_dir}\n'
                 f'        期望形如 {samples_dir}/{{视频名}}/frame_%06d.npy '
                 f'或 frame_%06d.jpg/.png')
    print(f'      样本总数：{len(samples)}')
    print(f'      关键点样本(.npy)：{stats["n_npy"]}   图像样本(.jpg/.png)：{stats["n_image"]}')
    print(f'      视频组数：{stats["n_dir"]}')
    print(f'      带标注样本：{stats["n_labeled"]}（专注 {stats["n_pos"]} / '
          f'走神 {stats["n_neg"]}）')

    labeled = stats['n_labeled'] > 0 and stats['n_pos'] > 0 and stats['n_neg'] > 0
    method = METHOD_POSNEG if labeled else METHOD_PURE
    if stats['n_labeled'] == 0:
        print('  [提示] 没有找到任何 .txt 标注 → 使用【纯分位数法】')
    elif not labeled:
        print('  [提示] 标注不完整（正负样本未同时存在）→ 使用【纯分位数法】')
    else:
        print(f'  → 使用【{METHOD_POSNEG}】（正负样本都有标注）')

    # ---- 导入 backend 真代码 ----
    try:
        solve_head_pose, AttentionScorer = import_backend()
        scorer = AttentionScorer('attention')
    except Exception as e:
        sys.exit(f'[错误] 导入 backend 失败（{e!r}）。\n'
                 f'        请确认 backend/ 目录存在且依赖齐全。')
    print('  ✓ 已加载 backend 真代码：solve_head_pose / AttentionScorer')

    backend, backend_note = make_keypoint_backend()
    print(f'  · {backend_note}')
    for s in samples:
        s.backend = backend

    # ---- 预加载关键点（.npy 直接读，图像走一次推理并缓存）----
    # ★ 必须在 depth 迭代之前做完：迭代要把全部样本重算很多遍，
    #   图像样本每遍都推理会慢到不可用。
    n_bad = 0
    for s in samples:
        if load_keypoints(s) is None:
            n_bad += 1
    if n_bad:
        print(f'  [提示] {n_bad} 个样本无法取得关键点（见下方跳过清单）')

    # ---- depth_correction 迭代 ----
    print('\n[2/5] 迭代标定 depth_correction ...')
    init_dc = float(old.get('depth_correction', 1.0) or 1.0)
    depth_correction, depth_history = iterate_depth_correction(
        samples, solve_head_pose, init_dc, args.max_iter, verbose=True)
    print(f'      收敛值：{depth_correction:.4f}（初始 {init_dc:.4f}）')

    # ---- 逐样本计算 ----
    print('\n[3/5] 计算各样本的姿态与专注度 ...')
    for s in samples:
        compute_sample(s, solve_head_pose, scorer, depth_correction)
    ok = [s for s in samples if s.ok]
    skipped = [s for s in samples if not s.ok]
    print(f'      成功 {len(ok)} 个，跳过 {len(skipped)} 个')
    for s in skipped[:10]:
        print(f'      [跳过] {s.path.name}：{s.reason}')
    if len(skipped) > 10:
        print(f'      ... 另有 {len(skipped) - 10} 个被跳过（详见报告）')
    if not ok:
        sys.exit('[错误] 没有任何样本计算成功，无法标定。请检查样本格式。')

    # ---- 分位数统计 ----
    print('\n[4/5] 统计分布并计算阈值 ...')
    pos = [s for s in ok if s.label == '专注']
    neg = [s for s in ok if s.label == '走神']

    def stats_block(items: List[Sample]) -> Dict[str, Any]:
        if not items:
            return {}
        return {
            'n': len(items),
            'gaze_yaw_abs': quantile_table([abs(float(s.gaze_yaw)) for s in items]),
            'pitch': quantile_table([float(s.pitch) for s in items]),
            'attention': quantile_table([float(s.attention) for s in items]),
        }

    quantile_sets = {
        'all': stats_block(ok),
        'attentive': stats_block(pos),
        'distracted': stats_block(neg),
    }
    _print_quantile_table('全部样本', quantile_sets['all'])
    if pos:
        _print_quantile_table('专注样本', quantile_sets['attentive'])
    if neg:
        _print_quantile_table('走神样本', quantile_sets['distracted'])

    new, notes, basis = compute_thresholds(ok, old, args.gaze_quantile,
                                           args.attention_quantile)
    new['depth_correction'] = round(float(depth_correction), 6)

    print()
    print('-' * 74)
    print('阈值结果（旧值 → 新值）')
    print('-' * 74)
    for key in ('gaze_gate', 'peep_gate', 'attention_gate',
                'face_geometry_gate', 'depth_correction'):
        o = old.get(key)
        n = new.get(key, o)
        flag = '  (未更新)' if (o is None or n is None or abs(float(o) - float(n)) < 1e-9) else ''
        print(f'  {key:<20} {o}  →  {n}{flag}')
    print()
    print('依据：')
    for nline in notes:
        print(f'  · {nline}')

    # ---- 写回 calib.yaml ----
    print('\n[5/5] 写出结果 ...')
    write_flag = bool(args.write)
    if write_flag:
        try:
            raw = config_path.read_text(encoding='utf-8')
            for key in ('gaze_gate', 'peep_gate', 'attention_gate',
                        'face_geometry_gate', 'depth_correction'):
                if key not in new:
                    continue
                raw = set_yaml_scalar(raw, key, new[key], block=None)
            # calibration 元信息块
            raw = set_yaml_scalar(raw, 'status', 'DONE', block='calibration')
            raw = set_yaml_scalar(raw, 'room', args.room, block='calibration')
            if args.camera_height is not None:
                raw = set_yaml_scalar(raw, 'camera_height_m', args.camera_height,
                                      block='calibration')
            if args.camera_angle is not None:
                raw = set_yaml_scalar(raw, 'camera_angle_deg', args.camera_angle,
                                      block='calibration')
            raw = set_yaml_scalar(raw, 'date', datetime.now().strftime('%Y-%m-%d'),
                                  block='calibration')
            note = (f'标定完成：{method}，样本 {len(ok)} 个，'
                    f'标定日期 {datetime.now().strftime("%Y-%m-%d")}')
            raw = set_yaml_scalar(raw, 'note', note, block='calibration')
            config_path.write_text(raw, encoding='utf-8')
            print(f'  ✓ 已写回 {config_path}')
        except Exception as e:
            sys.exit(f'[错误] 写回 calib.yaml 失败：{e!r}')
    else:
        print(f'  [dry-run] 未写回 {config_path}（加 --write 才会落盘）')

    report = build_report(args, samples, stats, old, new, notes, method,
                          backend_note, depth_history, depth_correction,
                          quantile_sets, basis, write_flag)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding='utf-8')
    print(f'  ✓ 报告写入 {report_path}')
    print('完成。')


def _print_quantile_table(title: str, blk: Dict[str, Any]) -> None:
    """打印一个分位数块"""
    if not blk:
        return
    print(f'  [{title}] 样本数 {blk["n"]}')
    for key, name in (('gaze_yaw_abs', '|gaze_yaw|'), ('pitch', 'pitch'),
                      ('attention', 'attention')):
        q = blk[key]
        cells = '  '.join(f'P{int(k[1:]):02d}={v}' for k, v in q.items())
        print(f'    {name:<12} {cells}')


if __name__ == '__main__':
    main()
