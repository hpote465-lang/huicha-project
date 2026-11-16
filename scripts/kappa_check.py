# -*- coding: utf-8 -*-
"""
kappa_check.py —— 标注一致性检验（双人 / 多人标注对比）

用途
    对同一批课堂帧的"专注度等级"标注做一致性统计：
      - Cohen's kappa（不加权 / 线性加权）
      - Fleiss kappa（多标注员模式）
      - Pearson / Spearman 相关系数（连续 score）
      - 逐类一致率、混淆矩阵、每类 precision/recall
    并按阈值给出判定结论与改进建议，同时生成"判定细则文件模板"。

输入
    --a / --b   标注 A / 标注 B：可以是单个 csv 文件，也可以是目录
                （目录下每个 csv 视为一个视频，文件名 stem = 视频名）
    csv 表头：frame_idx,score,level
        frame_idx  帧号，同一视频内对齐用的 key
        score      0~1 连续分（可缺省）
        level      等级字符串（优/良/中/差）或 0~3 数字（可缺省，但至少要有一个）
    --c         第三个标注者（--multi 时使用），同样支持文件或目录

输出
    out/confusion_matrix.csv     混淆矩阵（行=A，列=B）
    out/per_class_agreement.csv  逐类一致率 / precision / recall
    out/summary.json             所有指标 + 阈值判定结论
    out/判定细则模板.csv          判定细则文件模板（--out 下）
    out/README.txt               模板使用说明
    scripts/templates/            细则模板的推荐存放位置（--templates-dir 可覆盖）

用法示例
    # 双人对比
    python D:\\huicha-project\\scripts\\kappa_check.py \\
        --a D:\\huicha-project\\data\\labels\\attention\\annA.csv \\
        --b D:\\huicha-project\\data\\labels\\attention\\annB.csv

    # 目录对目录（每个 csv 一个视频），并算 bootstrap 置信区间
    python D:\\huicha-project\\scripts\\kappa_check.py --a dirA --b dirB --ci 1000

    # 多人模式（额外算 Fleiss kappa）
    python D:\\huicha-project\\scripts\\kappa_check.py --a dirA --b dirB --c dirC --multi
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import argparse
import csv
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    sys.exit('[错误] 缺少 numpy，请使用 D:\\yolo_env\\Scripts\\python.exe 运行本脚本')

try:
    from scipy import stats as _sp_stats
except ImportError:  # scipy 可选，缺失时 Spearman 用 numpy 退化实现
    _sp_stats = None


# ---------------------------------------------------------------- 常量

#: 默认等级（顺序从好到差，与 backend/huicha/common/types.py 的 LEVELS 一致）
DEFAULT_LABELS = ['优', '良', '中', '差']

#: kappa 阈值判定门槛
KAPPA_LOW = 0.4      # 低于此值：细则基本不可用
KAPPA_WARN = 0.6     # 低于此值：一致性不足，需改进

#: 判定细则模板的字段清单
TEMPLATE_FIELDS = [
    '条目ID', '行为类别', '判定条件(几何量+阈值)', '边界情形处理', '排除条件',
    '正例示例', '反例示例', '争议仲裁规则', '标注员', '标注日期', '备注',
]

#: 判定细则模板的示例行
TEMPLATE_EXAMPLE = [
    'R-001', '低头写字', '鼻尖y>肩线y+0.12*肩宽 且 手腕y>桌面高度-0.02',
    '同时满足"严重低头"时优先判严重低头', '戴帽子遮挡头部时本条不判',
    'frames/R-001_pos.jpg', 'frames/R-001_neg.jpg',
    '两名标注员不一致时由第三人仲裁，以多数决为准', '', '', '',
]


# ---------------------------------------------------------------- 基础工具


def eprint(*args) -> None:
    print(*args, file=sys.stderr)


def norm_level(raw: str, labels: Sequence[str]) -> Optional[int]:
    """
    把 level 字段归一化成类别下标（0..k-1）；无法识别返回 None。
    支持：等级字符串（优/良/中/差 或用户 --labels 里给的任意字符串）、数字 0~3。
    """
    s = str(raw).strip()
    if not s or s.lower() in ('nan', 'none', 'null'):
        return None
    # 先按标签字符串匹配（精确，再按去掉空白）
    for i, lab in enumerate(labels):
        if s == str(lab):
            return i
    for i, lab in enumerate(labels):
        if s.replace(' ', '') == str(lab).replace(' ', ''):
            return i
    # 数字
    try:
        v = float(s)
    except ValueError:
        return None
    iv = int(round(v))
    if 0 <= iv < len(labels):
        return iv
    return None


def parse_labels_arg(text: str) -> List[str]:
    """解析 --labels：逗号分隔的字符串；纯数字则生成 0,1,2.. 的字符串标签"""
    parts = [p for p in str(text).replace('：', ',').split(',') if p.strip() != '']
    if not parts:
        return list(DEFAULT_LABELS)
    out: List[str] = []
    for p in parts:
        p = p.strip()
        try:
            float(p)
            out.append(str(int(float(p))))
        except ValueError:
            out.append(p)
    return out


# ---------------------------------------------------------------- 标注读取


class Annotation:
    """一份标注（可能来自单个视频或多个视频）"""

    def __init__(self, name: str):
        self.name = name
        # key: (video, frame_idx) -> (level_idx, score or None)
        self.records: Dict[Tuple[str, int], Tuple[int, Optional[float]]] = {}
        self.videos: set = set()
        self.has_score = False
        self.n_rows = 0
        self.n_unparsed = 0


def read_csv_file(path: Path, labels: Sequence[str], video_hint: str) -> Annotation:
    """读一个标注 csv"""
    ann = Annotation(video_hint)
    try:
        with path.open('r', encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError('空文件 / 没有表头')
            names = {n.strip().lower(): n for n in reader.fieldnames if n}
            f_idx = None
            for cand in ('frame_idx', 'frameidx', 'frame', 'idx', '帧号', '帧序'):
                if cand in names:
                    f_idx = names[cand]
                    break
            f_lvl = None
            for cand in ('level', '等级', 'label', 'grade'):
                if cand in names:
                    f_lvl = names[cand]
                    break
            f_score = None
            for cand in ('score', '分数', 'focus', 'attention'):
                if cand in names:
                    f_score = names[cand]
                    break
            f_vid = None
            for cand in ('video', '视频', 'video_name', 'vid'):
                if cand in names:
                    f_vid = names[cand]
                    break

            if f_idx is None:
                raise ValueError('缺少 frame_idx 列')
            if f_lvl is None:
                raise ValueError('缺少 level 列')

            for row in reader:
                ann.n_rows += 1
                raw_vid = (row.get(f_vid) or '').strip() if f_vid else ''
                video = raw_vid if raw_vid else video_hint
                try:
                    idx = int(float(str(row.get(f_idx)).strip()))
                except (TypeError, ValueError):
                    ann.n_unparsed += 1
                    continue
                lvl = norm_level(row.get(f_lvl, ''), labels)
                if lvl is None:
                    ann.n_unparsed += 1
                    continue
                sc: Optional[float] = None
                if f_score is not None:
                    sv = row.get(f_score)
                    if sv is not None and str(sv).strip() != '':
                        try:
                            sc = float(str(sv).strip())
                            ann.has_score = True
                        except ValueError:
                            sc = None
                ann.records[(video, idx)] = (lvl, sc)
                ann.videos.add(video)
    except OSError as e:
        raise ValueError(f'读取失败：{path}\n原因：{e}')
    return ann


def load_annotations(target: str, labels: Sequence[str], tag: str) -> Annotation:
    """加载一个标注源：文件或目录"""
    p = Path(target).expanduser()
    if p.is_dir():
        csvs = sorted(p.glob('*.csv'))
        if not csvs:
            raise ValueError(f'--{tag} 目录里没有 csv 文件：{p}')
        merged = Annotation(f'{tag}:{p.name}')
        for c in csvs:
            sub = read_csv_file(c, labels, video_hint=c.stem)
            merged.records.update(sub.records)
            merged.videos |= sub.videos
            merged.has_score = merged.has_score or sub.has_score
            merged.n_rows += sub.n_rows
            merged.n_unparsed += sub.n_unparsed
        return merged
    if p.is_file():
        return read_csv_file(p, labels, video_hint=p.stem)
    raise ValueError(f'--{tag} 指定的路径不存在：{p}')


# ---------------------------------------------------------------- 指标计算


def confusion_matrix(pairs: Sequence[Tuple[int, int]], k: int) -> np.ndarray:
    """构造 k×k 混淆矩阵，行=A，列=B"""
    m = np.zeros((k, k), dtype=np.int64)
    for a, b in pairs:
        m[a, b] += 1
    return m


def cohen_kappa(cm: np.ndarray, weights: Optional[str] = None) -> float:
    """
    Cohen's kappa。
    kappa = (po - pe) / (1 - pe)
    weights=None → 不加权；weights='linear' → 线性权重（disagreement = |i-j|/(k-1)）
    """
    n = cm.sum()
    if n == 0:
        return float('nan')
    k = cm.shape[0]
    if k < 2:
        return float('nan')
    row = cm.sum(axis=1).astype(np.float64)
    col = cm.sum(axis=0).astype(np.float64)

    if weights is None:
        W = np.ones((k, k), dtype=np.float64)
    else:
        idx = np.arange(k, dtype=np.float64)
        d = np.abs(idx[:, None] - idx[None, :])
        W = 1.0 - d / (k - 1)  # agreement 权重，disagreement = 1 - W
        np.fill_diagonal(W, 1.0)

    num = float((W * cm).sum())
    den = float((W.outer(row, col) / n).sum())
    po = num / n
    pe = den / n
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def fleiss_kappa(items: Sequence[Sequence[int]], k: int) -> float:
    """
    Fleiss kappa（多标注员）。
    items: 每个元素是一个 item 的所有标注员给的类别下标（长度都相同 N）。
    P_i = (sum_j n_ij^2 - N) / (N(N-1))
    P_bar = mean(P_i), P_e = sum_j (sum_i n_ij / (N*num_items))^2
    kappa = (P_bar - P_e) / (1 - P_e)
    """
    if not items:
        return float('nan')
    counts = np.zeros((len(items), k), dtype=np.float64)
    for i, labels_i in enumerate(items):
        for lab in labels_i:
            counts[i, lab] += 1
    N = counts[0].sum()
    if N < 2:
        return float('nan')
    P_i = (np.sum(counts ** 2, axis=1) - N) / (N * (N - 1))
    P_bar = float(np.mean(P_i))
    P_e = float(np.sum((np.sum(counts, axis=0) / (N * len(items))) ** 2))
    if abs(1.0 - P_e) < 1e-12:
        return 1.0 if P_bar >= 1.0 - 1e-12 else 0.0
    return (P_bar - P_e) / (1.0 - P_e)


def pearson_r(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """返回 (r, p值)；p 不可用时返回 nan"""
    if len(x) < 2:
        return float('nan'), float('nan')
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if np.allclose(a.std(), 0) or np.allclose(b.std(), 0):
        return float('nan'), float('nan')
    r = float(np.corrcoef(a, b)[0, 1])
    p = float('nan')
    if _sp_stats is not None:
        try:
            p = float(_sp_stats.pearsonr(a, b)[1])
        except Exception:
            p = float('nan')
    return r, p


def spearman_r(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """返回 (rho, p值)；scipy 缺失时用秩+pearson 退化实现"""
    if len(x) < 2:
        return float('nan'), float('nan')
    if _sp_stats is not None:
        try:
            res = _sp_stats.spearmanr(np.asarray(x, dtype=np.float64),
                                       np.asarray(y, dtype=np.float64))
            return float(res[0]), float(res[1])
        except Exception:
            pass
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return pearson_r(ra.tolist(), rb.tolist())


def bootstrap_kappa_ci(pairs: Sequence[Tuple[int, int]], k: int, weights: Optional[str],
                       n_boot: int, seed: int,
                       alpha: float = 0.05) -> Dict[str, Optional[float]]:
    """bootstrap 置信区间：对样本对重采样，重算 kappa"""
    if n_boot <= 0 or len(pairs) < 5:
        return {'lo': None, 'hi': None}
    rng = random.Random(seed)
    data = list(pairs)
    n = len(data)
    vals: List[float] = []
    for _ in range(n_boot):
        sample = [data[rng.randrange(n)] for _ in range(n)]
        cm = confusion_matrix(sample, k)
        v = cohen_kappa(cm, weights)
        if not math.isnan(v):
            vals.append(v)
    if len(vals) < 10:
        return {'lo': None, 'hi': None}
    vals.sort()
    lo_idx = int(math.floor(alpha / 2 * len(vals)))
    hi_idx = int(math.ceil((1 - alpha / 2) * len(vals))) - 1
    lo_idx = max(0, min(lo_idx, len(vals) - 1))
    hi_idx = max(0, min(hi_idx, len(vals) - 1))
    return {'lo': round(vals[lo_idx], 4), 'hi': round(vals[hi_idx], 4)}


# ---------------------------------------------------------------- 逐类指标


def per_class_metrics(cm: np.ndarray, labels: Sequence[str]) -> List[dict]:
    """把 A 当真值，算每类的 precision / recall / F1 / 一致率"""
    rows: List[dict] = []
    k = cm.shape[0]
    total = int(cm.sum())
    diag = int(np.trace(cm))
    for i in range(k):
        tp = int(cm[i, i])
        support = int(cm[i, :].sum())          # A 里属于 i 的数量（真值）
        pred = int(cm[:, i].sum())             # B 里被判为 i 的数量
        recall = tp / support if support else float('nan')
        precision = tp / pred if pred else float('nan')
        f1 = (2 * precision * recall / (precision + recall)
              if (precision == precision and recall == recall and (precision + recall) > 0) else float('nan'))
        rows.append({
            'class_id': i,
            'class_name': labels[i] if i < len(labels) else str(i),
            'support_A_true': support,
            'pred_B_count': pred,
            'tp': tp,
            'fn': support - tp,
            'fp': pred - tp,
            'recall': None if math.isnan(recall) else round(recall, 4),
            'precision': None if math.isnan(precision) else round(precision, 4),
            'f1': None if math.isnan(f1) else round(f1, 4),
            'self_agreement': None if support == 0 else round(tp / support, 4),
        })
    return rows


# ---------------------------------------------------------------- 阈值判定与建议


def judge_and_advise(kappa: float, per_class: List[dict], cm: np.ndarray,
                     labels: Sequence[str], n_pairs: int) -> Tuple[str, str, List[str]]:
    """
    阈值判定 + 改进建议。
    规则：
      kappa < 0.4  → 极差：细则当前不可用，建议重新标注
      kappa < 0.6  → 不合格：一致性不足，必须改细则
      0.6 <= kappa < 0.8 → 尚可：可用但需微调
      kappa >= 0.8 → 良好
    辅助诊断：
      - 边界样本比例：混淆矩阵中 |i-j|==1 的占比（相邻等级混淆 → 说明等级边界模糊）
      - 某类 recall/precision 极低 → 该类定义与其他类重叠
    """
    advices: List[str] = []
    if math.isnan(kappa):
        return 'UNKNOWN', '无法判定（有效样本对不足）', ['检查两个 csv 的 frame_idx 是否能对齐']

    total = int(cm.sum())
    off_diag = total - int(np.trace(cm))
    adjacent = 0
    k = cm.shape[0]
    for i in range(k):
        for j in range(k):
            if abs(i - j) == 1:
                adjacent += int(cm[i, j])
    adjacent_ratio = adjacent / total if total else 0.0
    disagree_ratio = off_diag / total if total else 0.0

    if kappa < KAPPA_LOW:
        verdict = 'FAIL'
        level_desc = f'极差（kappa={kappa:.3f} < {KAPPA_LOW}）：当前判定细则基本不可用'
        advices.append('【最高优先级】建议重新标注：现有细则无法支撑可复现的判定，先重写细则再标。')
    elif kappa < KAPPA_WARN:
        verdict = 'WARN'
        level_desc = f'不合格（kappa={kappa:.3f} < {KAPPA_WARN}）：一致性不足，必须修改细则后重新校准'
        advices.append('判定细则缺失/模糊：把每个类别的"几何量 + 阈值"写成可量化条目'
                       '（见 templates/判定细则模板.csv），消除主观描述。')
    elif kappa < 0.8:
        verdict = 'PASS_LOW'
        level_desc = f'尚可（kappa={kappa:.3f}）：基本可用，但建议针对薄弱类别微调细则'
        advices.append('建议按薄弱类别逐条复核细则，做一次统一校准后再正式标注。')
    else:
        verdict = 'PASS'
        level_desc = f'良好（kappa={kappa:.3f} >= 0.8）：一致性达标'
        advices.append('一致性达标，建议把当前细则固化为标准作业文件并归档。')

    if adjacent_ratio >= 0.15:
        advices.append(
            f'边界样本比例过高（相邻等级互相混淆占 {adjacent_ratio:.1%}）：'
            f'等级边界太模糊。建议增加"中间档"（如中上/中下）或允许打 0.5 分，'
            f'或把边界阈值写成具体数值（例如"鼻尖y > 肩线 + 0.12*肩宽"）。')
    if disagree_ratio >= 0.30:
        advices.append(
            f'总分歧率 {disagree_ratio:.1%} 偏高：除细则外，'
            f'建议统一标注员培训 + 提供 20~30 帧的校准集（gold set）先对齐再正式标。')

    # 逐类诊断：找出明显定义重叠的类
    weak = []
    for r in per_class:
        if r['support_A_true'] >= 3:
            rec = r['recall'] if r['recall'] is not None else 0.0
            if rec < 0.5:
                weak.append(f"{r['class_name']}(recall={rec:.2f})")
    if weak:
        advices.append(
            '以下类别 recall 偏低，说明"真值类"常被判成别的类 —— 典型原因是类别定义重叠：'
            + '、'.join(weak[:6])
            + '。建议重新定义互斥性（明确"本类成立时某几何量必须大于/小于 X"），'
              '并把易混的两类写成互斥的判定顺序。')

    return verdict, level_desc, advices


def print_verdict(verdict: str, level_desc: str, advices: List[str]) -> None:
    """醒目地打印判定结论"""
    mark = {
        'FAIL': '[!! 严重 !!]',
        'WARN': '[!! 警告 !!]',
        'PASS_LOW': '[-- 提示 --]',
        'PASS': '[ OK ]',
        'UNKNOWN': '[?? 未知 ??]',
    }.get(verdict, '[--]')
    bar = '=' * 74
    print()
    print(bar)
    print(f'  一致性判定：{mark}  {level_desc}')
    print(bar)
    if advices:
        print('改进建议：')
        for i, a in enumerate(advices, 1):
            print(f'  {i}. {a}')
    print(bar)
    print()


# ---------------------------------------------------------------- 模板生成


def write_templates(out_dir: Path, templates_dir: Path) -> List[Path]:
    """生成判定细则模板（csv + README），返回写入的文件路径列表"""
    out_dir.mkdir(parents=True, exist_ok=True)
    templates_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    header = ','.join(TEMPLATE_FIELDS)
    example = ','.join('"' + str(v).replace('"', '""') + '"' for v in TEMPLATE_EXAMPLE)
    content = header + '\n' + example + '\n'

    readme = """判定细则模板（判定标准细则文件）使用说明
======================================================================

文件：判定细则模板.csv
字段：
  条目ID              唯一编号，建议形如 R-001（与图片/帧片段命名对应）
  行为类别            15 类之一，或专注度等级（优/良/中/差）
  判定条件(几何量+阈值)  必须可量化。写清"用什么量"和"阈值是多少"，
                       不要写"低头比较明显"这类主观描述。示例：
                       "鼻尖y > 肩线中点y + 0.12*肩宽 且 头部俯仰角 > 25 度"
  边界情形处理        两个类别都像的时候怎么判（写明优先级顺序）
  排除条件            什么情况下本条不适用（遮挡、离镜、画面模糊等）
  正例示例            对应的示例图片/帧路径，供标注员比对
  反例示例            容易误判成该类但实际不该判的示例
  争议仲裁规则        两名标注员不一致时怎么裁决（第三人仲裁 / 多数决 / 保守判）
  标注员              填写本条细则实际使用的标注员
  标注日期            填写日期（YYYY-MM-DD）
  备注                其他补充信息

使用方法：
  1) 每个"行为类别 + 判定条件"写一行，形成一份可执行的细则清单。
  2) 找 2~3 名标注员，各自独立标一批校准集（建议 50~100 帧）。
  3) 用 kappa_check.py 比对各标注员的标注，kappa 目标 >= 0.6（>= 0.8 更好）。
  4) kappa 偏低时，看输出里"逐类一致率"和"改进建议"，逐条修订细则。
  5) 修订后的细则版本存档（文件名加版本号），每轮标注都记录所用的细则版本。

为什么要写这个模板：
  Cohen's kappa 低的根因通常是"判定细则缺失/模糊"。把模糊描述变成
  "几何量 + 阈值 + 排除条件 + 仲裁规则"，是提升一致性最有效的手段。
"""
    targets = [out_dir / '判定细则模板.csv', out_dir / 'README.txt',
               templates_dir / '判定细则模板.csv', templates_dir / 'README.txt']
    for t in targets:
        if t.name == '判定细则模板.csv':
            t.write_text(content, encoding='utf-8-sig')
        else:
            t.write_text(readme, encoding='utf-8')
        written.append(t)
    return written


def print_template_fields() -> None:
    """打印"判定细则文件模板的字段清单"说明"""
    print('=' * 74)
    print('判定细则文件模板 —— 字段清单')
    print('=' * 74)
    for i, f in enumerate(TEMPLATE_FIELDS, 1):
        print(f'  {i:>2}. {f}')
    print()
    print('说明：模板文件已生成到输出目录（判定细则模板.csv）与 scripts/templates/，')
    print('      README.txt 里写了每一列该怎么填、以及怎么用 kappa 反复校准细则。')
    print('=' * 74)


# ---------------------------------------------------------------- 输出


def write_confusion_csv(path: Path, cm: np.ndarray, labels: Sequence[str]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['A\\B'] + [f'{i}_{lab}' for i, lab in enumerate(labels)])
        for i in range(cm.shape[0]):
            w.writerow([f'{i}_{labels[i] if i < len(labels) else i}'] + [int(v) for v in cm[i]])


def write_per_class_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------------------------------------------------------- 主流程


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='标注一致性检验：Cohen/Fleiss kappa + 相关系数 + 逐类一致率，并生成判定细则模板',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''示例:
  python kappa_check.py --a annA.csv --b annB.csv
  python kappa_check.py --a dirA --b dirB --ci 1000
  python kappa_check.py --a dirA --b dirB --c dirC --multi
''')
    p.add_argument('--a', required=True, help='标注 A：单个 csv 文件或目录（目录里每个 csv 一个视频）')
    p.add_argument('--b', required=True, help='标注 B：单个 csv 文件或目录')
    p.add_argument('--c', default=None, help='第三个标注者（--multi 模式用），文件或目录')
    p.add_argument('--labels', default=','.join(DEFAULT_LABELS),
                   help='等级列表，逗号分隔（默认 优良中差）；也支持数字如 0,1,2,3')
    p.add_argument('--out', default=r'D:\huicha-project\data\reports\kappa',
                   help='输出目录（默认 D:\\huicha-project\\data\\reports\\kappa）')
    p.add_argument('--templates-dir', default=str(Path(__file__).resolve().parent / 'templates'),
                   help='判定细则模板存放目录（默认 脚本目录下的 templates/）')
    p.add_argument('--weighted', dest='weighted', action='store_true', default=True,
                   help='计算线性加权 kappa（默认开启）')
    p.add_argument('--no-weighted', dest='weighted', action='store_false',
                   help='关闭加权 kappa')
    p.add_argument('--ci', type=int, default=1000,
                   help='bootstrap 置信区间的重采样次数（默认 1000；设为 0 关闭）')
    p.add_argument('--multi', action='store_true', help='多人模式：额外计算 Fleiss kappa')
    p.add_argument('--seed', type=int, default=42, help='bootstrap 随机种子（默认 42）')
    return p


def main() -> None:
    args = build_parser().parse_args()
    labels = parse_labels_arg(args.labels)
    k = len(labels)
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 74)
    print('慧察课堂 —— 标注一致性检验 (kappa_check)')
    print('=' * 74)
    print(f'等级列表：{labels}（共 {k} 类）')
    print(f'加权 kappa：{"开启（线性权重）" if args.weighted else "关闭"}')
    print(f'bootstrap 置信区间：{"关闭" if args.ci <= 0 else f"{args.ci} 次"}')

    print('\n[1/5] 读取标注 ...')
    try:
        ann_a = load_annotations(args.a, labels, 'A')
        ann_b = load_annotations(args.b, labels, 'B')
    except ValueError as e:
        sys.exit(f'[错误] {e}')
    print(f'      A: {ann_a.name}  有效行 {len(ann_a.records)}  视频 {sorted(ann_a.videos)}')
    print(f'      B: {ann_b.name}  有效行 {len(ann_b.records)}  视频 {sorted(ann_b.videos)}')
    if not ann_a.has_score or not ann_b.has_score:
        print('  [提示] 至少一方没有 score 列（或全为空），将跳过连续分相关分析。')
    if ann_a.n_unparsed or ann_b.n_unparsed:
        print(f'  [提示] 跳过无法解析的行：A {ann_a.n_unparsed} 行 / B {ann_b.n_unparsed} 行')

    # ---- 对齐 ----
    keys_a = set(ann_a.records.keys())
    keys_b = set(ann_b.records.keys())
    common = sorted(keys_a & keys_b)
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)
    print(f'      对齐：共同帧 {len(common)}，仅 A 有 {len(only_a)}，仅 B 有 {len(only_b)}')
    if not common:
        sys.exit('[错误] A 与 B 没有任何可对齐的 (视频名, frame_idx)，请检查 csv 表头与视频名。')

    pairs: List[Tuple[int, int]] = []
    scores_a: List[float] = []
    scores_b: List[float] = []
    for key in common:
        la, sa = ann_a.records[key]
        lb, sb = ann_b.records[key]
        pairs.append((la, lb))
        if sa is not None and sb is not None:
            scores_a.append(sa)
            scores_b.append(sb)

    print('\n[2/5] 计算 kappa ...')
    cm = confusion_matrix(pairs, k)
    kappa_unw = cohen_kappa(cm, None)
    kappa_lin = cohen_kappa(cm, 'linear') if args.weighted else float('nan')
    main_kappa = kappa_lin if args.weighted else kappa_unw

    print('\n[3/5] 连续分相关分析 ...')
    pear_r, pear_p = pearson_r(scores_a, scores_b)
    spear_r, spear_p = spearman_r(scores_a, scores_b)

    # ---- 打印混淆矩阵 ----
    print()
    print('-' * 74)
    print('混淆矩阵（行 = 标注 A，列 = 标注 B）')
    print('-' * 74)
    head = 'A\\B'.ljust(10) + ''.join(f'{lab:>10}' for lab in labels) + f'{"合计":>10}'
    print(head)
    for i in range(k):
        row = f'{i}_{labels[i]}'.ljust(10)
        for j in range(k):
            row += f'{int(cm[i, j]):>10}'
        row += f'{int(cm[i, :].sum()):>10}'
        print(row)
    row = '合计'.ljust(10) + ''.join(f'{int(cm[:, j].sum()):>10}' for j in range(k))
    print(row + f'{int(cm.sum()):>10}')
    print()

    # ---- 逐类一致率 ----
    per_class = per_class_metrics(cm, labels)
    print('-' * 74)
    print('逐类一致率（以 A 为真值）')
    print('-' * 74)
    print(f'{"ID":<4}{"类别":<10}{"真值数":>8}{"B判为":>8}{"一致数":>8}'
          f'{"一致率":>9}{"精确率":>9}{"召回率":>9}{"F1":>8}')
    for r in per_class:
        def f(v) -> str:
            return '   n/a' if v is None else f'{v:.3f}'
        print(f'{r["class_id"]:<4}{r["class_name"]:<10}{r["support_A_true"]:>8}'
              f'{r["pred_B_count"]:>8}{r["tp"]:>8}{f(r["self_agreement"]):>9}'
              f'{f(r["precision"]):>9}{f(r["recall"]):>9}{f(r["f1"]):>8}')
    print()

    # ---- 指标汇总表 ----
    print('-' * 74)
    print('一致性指标汇总')
    print('-' * 74)
    ci_unw = bootstrap_kappa_ci(pairs, k, None, args.ci, args.seed)
    ci_lin = bootstrap_kappa_ci(pairs, k, 'linear', args.ci, args.seed) if args.weighted else {'lo': None, 'hi': None}
    fleiss = None
    if args.multi:
        ann_c = None
        if args.c:
            try:
                ann_c = load_annotations(args.c, labels, 'C')
            except ValueError as e:
                sys.exit(f'[错误] {e}')
            print(f'      C: {ann_c.name}  有效行 {len(ann_c.records)}')
        else:
            # 目录里多份 csv 自动当多标注员
            print('  [提示] --multi 未指定 --c，尝试把 --a/--b 目录下的 csv 视为多个标注员')
        fleiss = compute_fleiss_from_sources(args, labels, ann_a, ann_b, ann_c)
        if fleiss is None:
            print('  [提示] 无法构造多标注员 item 矩阵（每个 item 需 ≥2 名标注员），跳过 Fleiss kappa')
        else:
            print(f'      Fleiss kappa = {fleiss:.4f}（items={fleiss_items_count}）')

    print(f'{"指标":<26}{"值":>12}{"95% CI":>24}')
    ci_unw_s = f'[{ci_unw["lo"]:.3f}, {ci_unw["hi"]:.3f}]' if ci_unw['lo'] is not None else 'n/a'
    print(f'{"Cohen kappa (不加权)":<24}{kappa_unw:>12.4f}{ci_unw_s:>24}')
    if args.weighted:
        ci_lin_s = f'[{ci_lin["lo"]:.3f}, {ci_lin["hi"]:.3f}]' if ci_lin['lo'] is not None else 'n/a'
        print(f'{"Cohen kappa (线性加权)":<22}{kappa_lin:>12.4f}{ci_lin_s:>24}')
    if fleiss is not None:
        print(f'{"Fleiss kappa":<24}{fleiss:>12.4f}{"n/a":>24}')
    pear_s = f'p={pear_p:.2e}' if pear_p == pear_p else 'n/a'
    spear_s = f'p={spear_p:.2e}' if spear_p == spear_p else 'n/a'
    print(f'{"Pearson r (score)":<24}{pear_r:>12.4f}{pear_s:>24}')
    print(f'{"Spearman rho (score)":<22}{spear_r:>12.4f}{spear_s:>24}')
    total = int(cm.sum())
    agree = int(np.trace(cm))
    print(f'{"整体一致率 (对角线占比)":<22}{agree / total if total else float("nan"):>12.4f}{"n/a":>24}')
    print(f'{"有效对齐帧对数":<24}{len(pairs):>12d}{"n/a":>24}')

    # ---- 判定 ----
    verdict, level_desc, advices = judge_and_advise(main_kappa, per_class, cm, labels, len(pairs))
    print_verdict(verdict, level_desc, advices)

    # ---- 输出文件 ----
    print('[4/5] 写出报告文件 ...')
    write_confusion_csv(out_dir / 'confusion_matrix.csv', cm, labels)
    write_per_class_csv(out_dir / 'per_class_agreement.csv', per_class)

    summary = {
        'labels': labels,
        'n_pairs': len(pairs),
        'n_only_a': len(only_a),
        'n_only_b': len(only_b),
        'cohen_kappa_unweighted': None if math.isnan(kappa_unw) else round(kappa_unw, 6),
        'cohen_kappa_linear_weighted': None if math.isnan(kappa_lin) else round(kappa_lin, 6),
        'fleiss_kappa': None if fleiss is None else round(fleiss, 6),
        'pearson_r': None if math.isnan(pear_r) else round(pear_r, 6),
        'pearson_p': None if math.isnan(pear_p) else round(pear_p, 8),
        'spearman_rho': None if math.isnan(spear_r) else round(spear_r, 6),
        'spearman_p': None if math.isnan(spear_p) else round(spear_p, 8),
        'overall_agreement': round(agree / total, 6) if total else None,
        'bootstrap_ci_unweighted': ci_unw,
        'bootstrap_ci_weighted': ci_lin,
        'n_bootstrap': args.ci,
        'confusion_matrix': cm.tolist(),
        'per_class': per_class,
        'verdict': verdict,
        'verdict_desc': level_desc,
        'advice': advices,
        'thresholds': {'kappa_low': KAPPA_LOW, 'kappa_warn': KAPPA_WARN},
        'source_a': args.a,
        'source_b': args.b,
        'source_c': args.c,
    }
    (out_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'      写入 {out_dir / "confusion_matrix.csv"}')
    print(f'      写入 {out_dir / "per_class_agreement.csv"}')
    print(f'      写入 {out_dir / "summary.json"}')

    print('[5/5] 生成判定细则模板 ...')
    templates_dir = Path(args.templates_dir).expanduser()
    written = write_templates(out_dir, templates_dir)
    for w in written:
        print(f'      写入 {w}')
    print_template_fields()
    print('完成。')


# ---- Fleiss 的多标注员构造 ----
fleiss_items_count = 0


def compute_fleiss_from_sources(args, labels, ann_a, ann_b, ann_c) -> Optional[float]:
    """
    构造多标注员 item 矩阵并计算 Fleiss kappa。
    场景 1：给了 --c → A/B/C 三个标注员
    场景 2：没给 --c，但 --a/--b 是目录且目录里有多份 csv → 把每份 csv 当一个标注员
    场景 3：--a/--b 是单文件且没给 --c → 无法构造（只有 2 个标注员，且不是"每人一份全量"）
             返回 None
    """
    global fleiss_items_count
    k = len(labels)

    def build_from_anns(anns: List[Annotation]) -> Optional[float]:
        # item key = (video, frame_idx)，每个 item 需要所有标注员都标了
        keysets = [set(a.records.keys()) for a in anns]
        common = set.intersection(*keysets) if keysets else set()
        if not common:
            return None
        items = []
        for key in sorted(common):
            items.append([a.records[key][0] for a in anns])
        fleiss_items_count = len(items)
        return fleiss_kappa(items, k)

    if ann_c is not None:
        return build_from_anns([ann_a, ann_b, ann_c])

    # 场景 2：目录里多份 csv
    try:
        pa, pb = Path(args.a).expanduser(), Path(args.b).expanduser()
    except Exception:
        return None
    if pa.is_dir() and pb.is_dir():
        csvs_a = sorted(pa.glob('*.csv'))
        csvs_b = sorted(pb.glob('*.csv'))
        # 标注员 = 目录里的每份 csv；按"标注员"维度对齐需要每份 csv 覆盖同一批帧
        # 这里以 A 目录的第一份为主标注者，B 目录的第一份为第二标注者，
        # 其余 csv 视为额外标注者（仅当它们也覆盖同样的 frame_idx 时才纳入）
        anns = [ann_a, ann_b]
        extra_a = [read_csv_file(c, labels, video_hint=c.stem) for c in csvs_a[1:]]
        extra_b = [read_csv_file(c, labels, video_hint=c.stem) for c in csvs_b[1:]]
        for e in extra_a + extra_b:
            if e.records:
                anns.append(e)
        # 只有一个视频/标注员组时也能算
        return build_from_anns(anns)

    return None


if __name__ == '__main__':
    main()
