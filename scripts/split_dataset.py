# -*- coding: utf-8 -*-
"""
split_dataset.py —— 按人（person_id）分组切分慧察课堂行为数据集，并做数据泄漏检查

用途
    把 data/labels/behavior/{视频名}/frame_%06d.txt 的所有标注帧，
    按“人”分组（而不是按帧随机切），切分成 train/val/test 三个子集，
    并强制保证：
        1) 三个子集的 person_id 集合两两无交集（同一个人不会同时出现在 train 和 test）；
        2) 同一视频内的样本不会跨子集（避免同源相邻帧泄漏，模型学到视频背景而不是行为）；
        3) 一个样本不会同时出现在两个子集。

输入
    --data      数据根目录（默认 D:\\huicha-project\\data）
                需要存在 labels/behavior/{视频名}/frame_*.txt
                每行标注格式为 YOLO 检测格式：cls cx cy w h（归一化或像素均可，只取 cls）
    --person-map 可选，person_groups.json 路径，格式 {"样本相对路径": "person_id"}
    --out       输出目录（默认 D:\\huicha-project\\data\\splits）

输出
    out/train.txt / out/val.txt / out/test.txt  每行一个样本相对路径（正斜杠）
    out/person_groups.json                      样本相对路径 -> person_id
    out/split_report.json                        统计、类别分布、泄漏检查结论、比例

用法示例
    # 最简：默认参数
    python D:\\huicha-project\\scripts\\split_dataset.py

    # 自定义比例、按人切、指定 person map
    python D:\\huicha-project\\scripts\\split_dataset.py --ratio 7:1:2 --by person \\
        --data D:\\huicha-project\\data --out D:\\huicha-project\\data\\splits

    # 只统计不写文件
    python D:\\huicha-project\\scripts\\split_dataset.py --dry-run

    # 按视频分组（场景切分）
    python D:\\huicha-project\\scripts\\split_dataset.py --by scene
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------- 常量

#: 15 类课堂行为（顺序即训练标签号），与 backend/huicha/common/types.py 完全一致
BEHAVIORS = [
    '正常坐姿', '低头写字', '伸懒腰', '举右手低', '举左手低',
    '举右手高', '举左手高', '起立', '抬手', '右转身',
    '左转身', '右转头', '左转头', '上课睡觉', '严重低头',
]
NUM_BEHAVIORS = len(BEHAVIORS)

#: frame_%06d.txt 的帧号解析正则
FRAME_RE = re.compile(r'frame_(\d+)')

#: 路径里 person id 段的候选正则（按优先级尝试）
PERSON_PATTERNS = [
    re.compile(r'person[_-]?([A-Za-z0-9]+)'),   # person_001 / person001
    re.compile(r'(?:^|[\\/])p[_-]?(\d+)(?:[\\/]|$)'),  # p001 作为独立路径段
    re.compile(r'(?:^|[\\/])([^\\/]*人[^\\/]*)(?:[\\/]|$)'),  # 含“人”的路径段
]


# ---------------------------------------------------------------- 基础工具


def eprint(*args) -> None:
    """stderr 输出（错误信息用）"""
    print(*args, file=sys.stderr)


def parse_ratio(text: str) -> Tuple[float, float, float]:
    """
    解析 train:val:test 比例字符串。
    支持 "7:1:2" "7,1,2" "0.7,0.1,0.2" "7 1 2"（空格分隔）。
    返回归一化后的 (train, val, test) 三个浮点数。
    """
    raw = str(text).strip()
    if not raw:
        raise ValueError('比例为空')
    sep = ':' if ':' in raw else (',' if ',' in raw else None)
    parts = [p for p in re.split(r'[:,\s]+', raw) if p != '']
    if len(parts) != 3:
        raise ValueError(f'比例 "{raw}" 必须包含 3 个数字（train:val:test）')
    try:
        vals = [float(p) for p in parts]
    except ValueError:
        raise ValueError(f'比例 "{raw}" 含有非数字部分')
    if any(v < 0 for v in vals):
        raise ValueError(f'比例 "{raw}" 不能为负数')
    total = sum(vals)
    if total <= 0:
        raise ValueError(f'比例 "{raw}" 之和必须大于 0')
    return vals[0] / total, vals[1] / total, vals[2] / total


def rel_posix(path: Path, root: Path) -> str:
    """把绝对路径转成相对 root 的正斜杠字符串"""
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = Path(path.name)
    return rel.as_posix()


def parse_frame_idx(path: Path) -> Optional[int]:
    """从 frame_000123.txt 里解析帧号 123；解析不了返回 None"""
    m = FRAME_RE.search(path.name)
    if m:
        return int(m.group(1))
    nums = re.findall(r'\d+', path.stem)
    if nums:
        return int(nums[-1])
    return None


# ---------------------------------------------------------------- 样本发现


class Sample:
    """一个样本 = 一帧标注文件"""

    __slots__ = ('path', 'rel', 'video', 'frame_idx', 'label_id', 'n_objects', 'person_id')

    def __init__(self, path: Path, rel: str, video: str, frame_idx: Optional[int],
                 label_id: int, n_objects: int):
        self.path = path
        self.rel = rel
        self.video = video
        self.frame_idx = frame_idx
        self.label_id = label_id
        self.n_objects = n_objects
        self.person_id = ''


def read_label_of(path: Path) -> Tuple[int, int]:
    """
    读一个标注 txt，返回 (label_id, 目标个数)。
    多目标时取出现最多的类别；平票取最小 id。
    空文件 / 解析不了 → 返回 (-1, 0)，表示"无有效标注"。
    """
    counter: Counter = Counter()
    try:
        text = path.read_text(encoding='utf-8', errors='ignore')
    except OSError:
        return -1, 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if not parts:
            continue
        try:
            cls = int(float(parts[0]))
        except ValueError:
            continue
        counter[cls] += 1
    if not counter:
        return -1, 0
    # 出现次数最多；平票取最小 id
    best = min(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    return best[0], sum(counter.values())


def discover_samples(data_root: Path) -> List[Sample]:
    """遍历 data/labels/behavior/*/frame_*.txt 找出所有样本"""
    beh_dir = data_root / 'labels' / 'behavior'
    if not beh_dir.is_dir():
        raise FileNotFoundError(
            f'找不到行为标注目录：{beh_dir}\n'
            f'请确认 --data 指向数据根目录（其下应有 labels/behavior/<视频名>/frame_*.txt）'
        )
    samples: List[Sample] = []
    for txt in sorted(beh_dir.glob('*/frame_*.txt')):
        video = txt.parent.name
        rel = rel_posix(txt, data_root)
        label_id, n_obj = read_label_of(txt)
        samples.append(Sample(
            path=txt,
            rel=rel,
            video=video,
            frame_idx=parse_frame_idx(txt),
            label_id=label_id,
            n_objects=n_obj,
        ))
    if not samples:
        raise FileNotFoundError(
            f'在 {beh_dir} 下没有找到任何 frame_*.txt 标注文件。\n'
            f'请先运行标注/抽帧流程生成行为标注。'
        )
    return samples


# ---------------------------------------------------------------- person_id 解析


def load_person_map(path: Path) -> Dict[str, str]:
    """
    读 person_groups.json，key 归一化成 posix 小写相对路径。
    同时登记"视频名/文件名"与"纯文件名"两种短写法，便于宽容匹配。
    """
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f'person map 读取失败：{path}\n原因：{e}')
    if not isinstance(raw, dict):
        raise ValueError(f'person map 必须是 JSON 对象（dict），当前是 {type(raw).__name__}：{path}')
    out: Dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            continue
        key = k.replace('\\', '/').lstrip('./').lower()
        out[key] = str(v)
        # 同时登记不带 labels/behavior 前缀的写法
        if key.startswith('labels/behavior/'):
            out[key[len('labels/behavior/'):]] = str(v)
        # 登记 "视频名/文件名" 与 "纯文件名" 两种短写法
        if '/' in key:
            out[key.rsplit('/', 1)[1]] = str(v)
        else:
            out.setdefault(key, str(v))
    return out


def match_person_in_map(sample: Sample, pmap: Dict[str, str], data_root: Path) -> Optional[str]:
    """
    宽容匹配 person map（按优先级，先精确后模糊）：
      1) 完整相对路径（labels/behavior/vid1/frame_000001.txt）
      2) 去掉 labels/behavior/ 前缀（vid1/frame_000001.txt）
      3) "视频名/文件名" 组合
      4) 纯文件名（frame_000001.txt）—— 仅当该 basename 在 map 里只出现一次时才用；
         否则多个视频共用同名帧文件，裸 basename 会跨视频误配。
    全部小写比较。命中返回 person_id，未命中返回 None。
    """
    rel = sample.rel.lower()
    base = sample.path.name.lower()
    vid_file = f'{sample.video.lower()}/{base}'
    for c in (rel, rel.replace('labels/behavior/', ''), vid_file):
        if c in pmap:
            return pmap[c]
    # 纯 basename：只有在 map 中该 basename 是唯一短 key 时才安全使用
    if base in pmap:
        bare_keys = [k for k in pmap if '/' not in k]
        if len(bare_keys) <= 1:
            return pmap[base]
    return None


def infer_person_from_path(sample: Sample, data_root: Path) -> Optional[str]:
    """
    从路径里推断 person id：
      - 形如 person_XXX / pXXX / 含“人”的路径段
    命中返回 id，否则 None。
    """
    rel = sample.rel.replace('\\', '/')
    for pat in PERSON_PATTERNS:
        m = pat.search(rel)
        if m:
            return m.group(1)
    return None


def assign_person_ids(samples: List[Sample], data_root: Path, person_map_path: Optional[Path],
                      by: str) -> Tuple[Dict[str, str], str]:
    """
    给所有样本分配 person_id。
    返回 (person_map 字典 {rel: person_id}, 来源说明字符串)

    优先级：
      1) --by scene        → 直接用视频名当 person（场景切分）
      2) 显式 --person-map → 宽容后缀匹配
      3) 路径推断         → person_XXX / pXXX / 含“人”的段
      4) 回退             → 按视频名分组（打印警告）
    """
    pmap: Dict[str, str] = {}

    if by == 'scene':
        for s in samples:
            s.person_id = s.video
            pmap[s.rel] = s.person_id
        return pmap, '按视频(scene)分组：person_id = 视频名'

    if person_map_path is not None:
        raw_map = load_person_map(person_map_path)
        hit = 0
        for s in samples:
            pid = match_person_in_map(s, raw_map, data_root)
            if pid is None:
                pid = infer_person_from_path(s, data_root)
            if pid is None:
                pid = s.video  # 兜底：整个视频当一个人
            s.person_id = pid
            pmap[s.rel] = pid
            if pid in raw_map.values():
                hit += 1
        src = f'person map：{person_map_path}（命中 {hit}/{len(samples)} 个样本，其余按视频/路径推断）'
        return pmap, src

    # 无 person map：先试路径推断
    inferred = 0
    for s in samples:
        pid = infer_person_from_path(s, data_root)
        if pid is None:
            pid = s.video
        else:
            inferred += 1
        s.person_id = pid
        pmap[s.rel] = pid

    if inferred == 0:
        eprint('=' * 70)
        eprint('[警告] 未找到 person_id：路径里没有 person_XXX / pXXX / 含“人”的段，'
               '且未提供 --person-map。')
        eprint('       已回退到"按视频分组"（把整段视频当一个人），'
               '这样仍能保证同视频不跨集，但 train/test 的场景多样性会下降。')
        eprint('       建议：运行人脸识别管线生成 data/splits/person_groups.json 后重新切分。')
        eprint('=' * 70)
        return pmap, '回退：按视频分组（未找到 person_id）'
    return pmap, f'路径推断（命中 {inferred}/{len(samples)} 个样本，其余按视频分组）'


def locate_person_map(data_root: Path, explicit: Optional[Path]) -> Optional[Path]:
    """定位 person_groups.json：显式指定 > data/splits/ > data/labels/"""
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f'--person-map 指定的文件不存在：{explicit}')
        return explicit
    for cand in (data_root / 'splits' / 'person_groups.json',
                 data_root / 'labels' / 'person_groups.json'):
        if cand.is_file():
            return cand
    return None


# ---------------------------------------------------------------- 复合组（union-find）


class UnionFind:
    """极简 union-find，用于把可能相邻帧的 person 组粘成复合组"""

    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        # 路径压缩
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # 固定按字典序挂，保证结果可复现
        if ra <= rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


def build_composite_groups(samples: List[Sample], min_gap: int) -> Tuple[List[List[Sample]], List[dict]]:
    """
    第一步：按视频做 union-find，把"同一视频内帧号相近"的 person 粘成复合组。
    这样后续对复合组整体分配，就保证了同视频样本不跨集。

    返回 (复合组列表, 泄漏检出记录列表)
    """
    uf = UnionFind()
    for s in samples:
        uf.find(s.person_id)

    by_video: Dict[str, List[Sample]] = defaultdict(list)
    for s in samples:
        by_video[s.video].append(s)

    leaks: List[dict] = []
    for video, items in by_video.items():
        # 帧号解析不了的样本无法判相邻，先按 path 名排序兜底
        has_idx = [s for s in items if s.frame_idx is not None]
        has_idx.sort(key=lambda s: (s.frame_idx, s.rel))
        no_idx = [s for s in items if s.frame_idx is None]
        no_idx.sort(key=lambda s: s.rel)

        ordered = has_idx + no_idx
        for i in range(len(ordered) - 1):
            a, b = ordered[i], ordered[i + 1]
            gap = None
            if a.frame_idx is not None and b.frame_idx is not None:
                gap = b.frame_idx - a.frame_idx
                if gap < 0:
                    gap = -gap
            if gap is not None and gap < min_gap:
                leaks.append({
                    'video': video,
                    'a': a.rel,
                    'b': b.rel,
                    'gap': gap,
                    'person_a': a.person_id,
                    'person_b': b.person_id,
                })
                # 同视频相邻帧 → 两个 person 必须归到同一复合组
                uf.union(a.person_id, b.person_id)

    groups: Dict[str, List[Sample]] = defaultdict(list)
    for s in samples:
        groups[uf.find(s.person_id)].append(s)
    comp = list(groups.values())
    # 排序稳定：组大小降序，组内按 rel 排序
    comp.sort(key=lambda g: (-len(g), g[0].rel))
    for g in comp:
        g.sort(key=lambda s: s.rel)
    return comp, leaks


# ---------------------------------------------------------------- 贪心分配 + 类别均衡微调


def dominant_labels(group: List[Sample]) -> Counter:
    """统计一组里各类别的样本数（只统计有效 label）"""
    c: Counter = Counter()
    for s in group:
        if s.label_id >= 0:
            c[s.label_id] += 1
    return c


def greedy_assign(groups: List[List[Sample]], ratio: Tuple[float, float, float],
                  rng: random.Random) -> List[int]:
    """
    贪心分配：把组按样本数从大到小，依次分到"当前样本数/目标比例"最小的那一集。
    大组先分 → 比例接近目标；小组填缝。

    补充规则：若目标比例 > 0 的子集最终一个组都没分到，且组数足够（>= 子集数），
    则把当前最小的组从样本最多的子集"借"给它，保证每个子集非空
    （空的 val/test 在深度学习里没法做早停和评估）。
    返回长度 = 组数的子集下标列表（0=train, 1=val, 2=test）
    """
    counts = [0, 0, 0]
    assign: List[int] = [0] * len(groups)
    # groups 已按大小降序
    for gi, g in enumerate(groups):
        n = len(g)
        # "当前样本数 / 目标比例" 最小者胜出；目标比例为 0 时给一个很小的权重避免除零
        best, best_score = 0, None
        for si in range(3):
            tgt = ratio[si]
            score = (counts[si] + 0.5 * n) / (tgt if tgt > 0 else 1e-6)
            if best_score is None or score < best_score - 1e-12:
                best, best_score = si, score
        assign[gi] = best
        counts[best] += n

    # 保证目标比例 > 0 的子集非空
    ensure_nonempty(groups, assign, ratio)
    return assign


def ensure_nonempty(groups: List[List[Sample]], assign: List[int],
                     ratio: Tuple[float, float, float]) -> None:
    """
    保证目标比例 > 0 的子集至少有一个组（就地修改 assign）。
    空 val/test 在深度学习里没法做早停和评估，所以这一步在贪心之后、
    以及类别均衡微调之后都要再跑一遍（微调可能把最后一个组搬走）。
    """
    counts = [0, 0, 0]
    for gi, g in enumerate(groups):
        counts[assign[gi]] += len(g)
    needed = [si for si in range(3) if ratio[si] > 0 and counts[si] == 0]
    if not needed or len(groups) < len(needed):
        return
    for si in needed:
        donor = max(range(3), key=lambda x: (counts[x], -x))
        cand = [gi for gi in range(len(groups)) if assign[gi] == donor]
        if not cand:
            continue
        gi = min(cand, key=lambda x: (len(groups[x]), x))
        n = len(groups[gi])
        counts[donor] -= n
        counts[si] += n
        assign[gi] = si


def rebalance_by_class(groups: List[List[Sample]], assign: List[int],
                       ratio: Tuple[float, float, float]) -> Tuple[List[int], List[dict]]:
    """
    同类均衡微调（启发式）：
      1) 先统计全体样本的全局类别分布 global_dist；
      2) 统计每个组的类别构成，取该组"权重最高"的几个类别作为该组的主导类（dominant）；
      3) 对每个组计算它若放入各集合后，各主导类在该集合内的占比变化；
         若放入当前集合会让某个主导类相对全局占比明显被拉低（低于全局占比的 70%），
         而另一个集合该类"欠采样最严重"（相对全局占比缺口最大），
         则改分到那个集合。
    返回 (新分配, 调整记录)
    """
    global_counter: Counter = Counter()
    for g in groups:
        global_counter.update(dominant_labels(g))
    global_total = sum(global_counter.values())
    if global_total == 0:
        return assign, []
    global_dist = {k: v / global_total for k, v in global_counter.items()}

    # 每个集合的类别统计
    set_counter: List[Counter] = [Counter() for _ in range(3)]
    set_total = [0, 0, 0]
    for g, si in zip(groups, assign):
        set_counter[si].update(dominant_labels(g))
        set_total[si] += len(g)

    changes: List[dict] = []
    for gi, g in enumerate(groups):
        if len(g) < 2:
            continue  # 单样本组挪动收益低、风险高，跳过
        gcount = dominant_labels(g)
        if not gcount:
            continue
        g_total = sum(gcount.values())
        # 主导类：占该组 >= 25% 的类别
        dominant = [c for c, n in gcount.items() if n / g_total >= 0.25]
        if not dominant:
            continue
        cur = assign[gi]

        def deficit(si: int, cls: int) -> float:
            """该集合相对全局比例的缺口（正=欠采样）"""
            st = set_total[si]
            if st == 0:
                return 1.0
            observed = set_counter[si].get(cls, 0) / st
            return global_dist.get(cls, 0.0) - observed

        cur_def = min(deficit(cur, c) for c in dominant)
        if cur_def >= -0.0:
            continue  # 当前集合没有明显过采样，不必动
        # 找"欠采样最严重"的集合
        target = max(range(3), key=lambda si: (min(deficit(si, c) for c in dominant), -si))
        tgt_def = min(deficit(target, c) for c in dominant)
        if tgt_def <= cur_def + 0.05:
            continue  # 改善幅度太小，不折腾
        # 不能把某个子集搬空（空的 val/test 无法做评估），
        # 也不能把组搬进一个"目标比例为 0"的子集
        if set_total[cur] == len(g):
            continue
        if ratio[target] <= 0:
            continue
        # 执行迁移
        set_counter[cur].subtract(gcount)
        set_total[cur] -= len(g)
        set_counter[target].update(gcount)
        set_total[target] += len(g)
        assign[gi] = target
        changes.append({
            'group': groups[gi][0].rel,
            'size': len(g),
            'from': ['train', 'val', 'test'][cur],
            'to': ['train', 'val', 'test'][target],
            'dominant_classes': sorted(dominant),
            'reason': (f'放入 {["train","val","test"][cur]} 会使类别占比相对全局下降，'
                       f'改放入欠采样最严重的 {["train","val","test"][target]}'),
        })
    return assign, changes


# ---------------------------------------------------------------- 泄漏断言


def assert_no_leakage(assign: List[int], groups: List[List[Sample]],
                      samples: List[Sample]) -> dict:
    """
    三条断言，失败直接 sys.exit：
      1) train/val/test 的 person_id 集合两两无交集
      2) 同一视频内的样本不跨集
      3) 样本不重复（去重后总数不变）
    返回检查结论字典。
    """
    set_names = ['train', 'val', 'test']
    person_sets: List[set] = [set(), set(), set()]
    video_sets: List[set] = [set(), set(), set()]
    seen: set = set()
    dup: List[str] = []

    for g, si in zip(groups, assign):
        for s in g:
            if s.rel in seen:
                dup.append(s.rel)
            seen.add(s.rel)
            person_sets[si].add(s.person_id)
            video_sets[si].add(s.video)

    # 1) person 交集
    problems: List[str] = []
    for i in range(3):
        for j in range(i + 1, 3):
            inter = person_sets[i] & person_sets[j]
            if inter:
                problems.append(
                    f'{set_names[i]} 与 {set_names[j]} 的 person_id 交集（{len(inter)} 个）：'
                    + ', '.join(sorted(inter)[:20])
                    + (' ...' if len(inter) > 20 else '')
                )
    if problems:
        eprint('=' * 70)
        eprint('[致命错误] 数据泄漏：子集之间存在 person_id 交集')
        for p in problems:
            eprint('  - ' + p)
        eprint('=' * 70)
        sys.exit(1)

    # 2) 同视频跨集
    video_problems: List[str] = []
    for i in range(3):
        for j in range(i + 1, 3):
            inter = video_sets[i] & video_sets[j]
            if inter:
                video_problems.append(
                    f'{set_names[i]} 与 {set_names[j]} 的视频交集（{len(inter)} 个）：'
                    + ', '.join(sorted(inter)[:20])
                    + (' ...' if len(inter) > 20 else '')
                )
    if video_problems:
        eprint('=' * 70)
        eprint('[致命错误] 数据泄漏：同一视频的样本被切到了不同子集')
        for p in video_problems:
            eprint('  - ' + p)
        eprint('=' * 70)
        sys.exit(1)

    # 3) 样本重复
    if dup:
        eprint('=' * 70)
        eprint(f'[致命错误] 有 {len(dup)} 个样本出现在多个子集：')
        for d in dup[:20]:
            eprint('  - ' + d)
        eprint('=' * 70)
        sys.exit(1)

    return {
        'person_sets_disjoint': True,
        'videos_disjoint_across_splits': True,
        'no_duplicate_samples': True,
        'person_count_per_split': {set_names[i]: len(person_sets[i]) for i in range(3)},
        'video_count_per_split': {set_names[i]: len(video_sets[i]) for i in range(3)},
    }


# ---------------------------------------------------------------- 报告打印


def render_report(samples: List[Sample], split_of: Dict[str, int],
                  ratio: Tuple[float, float, float], groups: List[List[Sample]],
                  assign: List[int], leak_info: dict, check: dict,
                  person_src: str, out_dir: Path) -> dict:
    """生成统计 + 打印表格 + 返回 report 字典"""
    set_names = ['train', 'val', 'test']
    counter: List[Counter] = [Counter() for _ in range(3)]
    totals = [0, 0, 0]
    for s in samples:
        si = split_of[s.rel]
        totals[si] += 1
        if s.label_id >= 0:
            counter[si][s.label_id] += 1
    n_total = len(samples)

    # ---- 打印样本数与比例 ----
    print('=' * 74)
    print('数据切分结果')
    print('=' * 74)
    print(f'person_id 来源：{person_src}')
    print(f'总样本数：{n_total}    复合组数：{len(groups)}')
    print()
    print(f'{"子集":<8}{"样本数":>8}{"目标数":>10}{"实际比例":>10}{"目标比例":>10}{"person数":>10}')
    for i in range(3):
        tgt_n = ratio[i] * n_total
        actual = totals[i] / n_total if n_total else 0.0
        print(f'{set_names[i]:<8}{totals[i]:>8}{tgt_n:>10.1f}{actual:>10.3f}{ratio[i]:>10.3f}'
              f'{check["person_count_per_split"][set_names[i]]:>10}')
    print()

    # ---- 打印类别分布表 ----
    print('-' * 74)
    print('类别分布（行=类别，列=train/val/test；括号内为该子集内占比）')
    print('-' * 74)
    header = f'{"ID":<4}{"类别":<12}{"train":>14}{"val":>14}{"test":>14}{"全局":>10}'
    print(header)
    hist = {}
    for cid in range(NUM_BEHAVIORS):
        name = BEHAVIORS[cid]
        cells = []
        row_total = 0
        for i in range(3):
            c = counter[i].get(cid, 0)
            row_total += c
            pct = (c / totals[i] * 100.0) if totals[i] else 0.0
            cells.append(f'{c} ({pct:.1f}%)')
        g_pct = (row_total / n_total * 100.0) if n_total else 0.0
        print(f'{cid:<4}{name:<12}{cells[0]:>14}{cells[1]:>14}{cells[2]:>14}{g_pct:>9.1f}%')
        hist[BEHAVIORS[cid]] = {
            'train': counter[0].get(cid, 0),
            'val': counter[1].get(cid, 0),
            'test': counter[2].get(cid, 0),
            'total': row_total,
            'global_ratio': round(row_total / n_total, 6) if n_total else 0.0,
        }
    unlabeled = sum(1 for s in samples if s.label_id < 0)
    if unlabeled:
        print(f'（另有 {unlabeled} 个样本无有效类别标注，未计入类别表）')
    print()

    # ---- 泄漏检查结论 ----
    print('-' * 74)
    print('数据泄漏检查')
    print('-' * 74)
    print(f'同源相邻帧（帧差 < {leak_info["min_gap"]}）检出泄漏对：{leak_info["n_leaks"]} 处')
    if leak_info['n_leaks'] > 0:
        vids = sorted({l["video"] for l in leak_info['leaks_detail']})
        print(f'涉及视频（{len(vids)} 个）：' + ', '.join(vids[:20]) + (' ...' if len(vids) > 20 else ''))
        print('修复方式：把同视频内相邻帧涉及的 person 用 union-find 粘成复合组，'
              '复合组整体分配到同一子集。')
    else:
        print('未检出同源相邻帧跨集问题（该检查在复合组构建阶段已前置修复）。')
    print(f'person_id 集合两两无交集：{"通过" if check["person_sets_disjoint"] else "失败"}')
    print(f'同一视频样本不跨集：{"通过" if check["videos_disjoint_across_splits"] else "失败"}')
    print(f'无重复样本：{"通过" if check["no_duplicate_samples"] else "失败"}')
    print('=' * 74)

    report = {
        'data_root': None,
        'by': None,
        'ratio_target': {'train': round(ratio[0], 6), 'val': round(ratio[1], 6), 'test': round(ratio[2], 6)},
        'person_source': person_src,
        'min_gap': leak_info['min_gap'],
        'n_samples': n_total,
        'n_composite_groups': len(groups),
        'splits': {},
        'class_histogram': hist,
        'leak_check': {
            'adjacent_frame_leaks_found': leak_info['n_leaks'],
            'adjacent_frame_leak_detail': leak_info['leaks_detail'][:200],
            'leaked_videos': sorted({l["video"] for l in leak_info['leaks_detail']}),
            **check,
        },
        'class_balance_changes': leak_info.get('changes', []),
    }
    for i in range(3):
        report['splits'][set_names[i]] = {
            'n_samples': totals[i],
            'n_persons': check['person_count_per_split'][set_names[i]],
            'n_videos': check['video_count_per_split'][set_names[i]],
            'actual_ratio': round(totals[i] / n_total, 6) if n_total else 0.0,
        }
    return report


# ---------------------------------------------------------------- 主流程


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='按人（person_id）/按视频分组切分慧察课堂行为数据集，并做数据泄漏检查',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''示例:
  python split_dataset.py
  python split_dataset.py --ratio 7:1:2 --by person --min-gap 30
  python split_dataset.py --by scene --dry-run
''')
    p.add_argument('--data', default=r'D:\huicha-project\data', help='数据根目录（默认 D:\\huicha-project\\data）')
    p.add_argument('--ratio', default='7:1:2', help='train:val:test 比例，逗号或冒号分隔（默认 7:1:2）')
    p.add_argument('--by', choices=['person', 'scene'], default='person',
                   help='分组方式：person=按人分组（默认），scene=按视频名分组')
    p.add_argument('--out', default=r'D:\huicha-project\data\splits', help='输出目录（默认 data\\splits）')
    p.add_argument('--person-map', default=None,
                   help='person_groups.json 路径（默认 data/splits/person_groups.json，其次 data/labels/person_groups.json）')
    p.add_argument('--min-gap', type=int, default=30,
                   help='同源相邻帧泄漏检查的帧间隔 N（默认 30）；同视频内帧号差 < N 的样本不得跨集')
    p.add_argument('--seed', type=int, default=42, help='随机种子（默认 42）')
    p.add_argument('--dry-run', action='store_true', help='只统计不写文件')
    return p


def main() -> None:
    args = build_parser().parse_args()

    data_root = Path(args.data).expanduser()
    if not data_root.is_dir():
        sys.exit(f'[错误] 数据根目录不存在：{data_root}')
    out_dir = Path(args.out).expanduser()
    min_gap = max(1, int(args.min_gap))

    try:
        ratio = parse_ratio(args.ratio)
    except ValueError as e:
        sys.exit(f'[错误] {e}')

    rng = random.Random(args.seed)

    print(f'[1/6] 扫描标注文件：{data_root / "labels" / "behavior"}')
    samples = discover_samples(data_root)
    print(f'      共发现 {len(samples)} 个样本（1 个样本 = 1 帧标注文件）')

    print('[2/6] 解析 person_id ...')
    try:
        pmap_path = locate_person_map(data_root, Path(args.person_map) if args.person_map else None)
    except FileNotFoundError as e:
        sys.exit(f'[错误] {e}')
    if pmap_path:
        print(f'      使用 person map：{pmap_path}')
    else:
        print('      未找到 person_groups.json，将尝试从路径推断 person_id')
    try:
        pmap, person_src = assign_person_ids(samples, data_root, pmap_path, args.by)
    except ValueError as e:
        sys.exit(f'[错误] {e}')
    print(f'      {person_src}')
    print(f'      共 {len(set(s.person_id for s in samples))} 个不同的 person_id')

    print(f'[3/6] 同源相邻帧检查（min_gap={min_gap}）与复合组构建 ...')
    groups, leaks = build_composite_groups(samples, min_gap)
    print(f'      检出相邻帧泄漏对：{len(leaks)} 处；复合组数：{len(groups)}')
    if leaks:
        vids = sorted({l["video"] for l in leaks})
        print(f'      涉及视频：' + ', '.join(vids[:20]) + (' ...' if len(vids) > 20 else ''))
        print('      已用 union-fix 合并为复合组（复合组整体分配，同视频绝不跨集）')

    print('[4/6] 贪心分配 + 同类均衡微调 ...')
    assign = greedy_assign(groups, ratio, rng)
    assign, changes = rebalance_by_class(groups, assign, ratio)
    # 微调可能把最后一个组搬走，再兜一次底保证非空
    ensure_nonempty(groups, assign, ratio)
    if changes:
        print(f'      同类均衡微调：移动了 {len(changes)} 个复合组')
        for ch in changes[:10]:
            print(f'        - {ch["group"]} ({ch["size"]} 样本) {ch["from"]} -> {ch["to"]}：{ch["reason"]}')
    else:
        print('      同类均衡微调：无需移动任何组（类别分布已足够均衡）')

    # 展开成 样本 -> 子集
    split_of: Dict[str, int] = {}
    for g, si in zip(groups, assign):
        for s in g:
            split_of[s.rel] = si

    print('[5/6] 泄漏断言检查 ...')
    check = assert_no_leakage(assign, groups, samples)
    print('      三项断言全部通过')

    leak_info = {
        'min_gap': min_gap,
        'n_leaks': len(leaks),
        'leaks_detail': leaks,
        'changes': changes,
    }
    report = render_report(samples, split_of, ratio, groups, assign, leak_info, check, person_src, out_dir)
    report['data_root'] = str(data_root)
    report['by'] = args.by
    report['seed'] = args.seed
    report['person_map_path'] = str(pmap_path) if pmap_path else None

    print('[6/6] 写出结果 ...')
    set_names = ['train', 'val', 'test']
    lines: List[List[str]] = [[], [], []]
    for s in sorted(samples, key=lambda x: x.rel):
        lines[split_of[s.rel]].append(s.rel)

    if args.dry_run:
        print('      --dry-run 生效，不写任何文件')
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(set_names):
            f = out_dir / f'{name}.txt'
            f.write_text('\n'.join(lines[i]) + ('\n' if lines[i] else ''), encoding='utf-8')
            print(f'      写入 {f}（{len(lines[i])} 行）')
        pf = out_dir / 'person_groups.json'
        pf.write_text(json.dumps(pmap, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
        print(f'      写入 {pf}（{len(pmap)} 条映射）')
        rf = out_dir / 'split_report.json'
        rf.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'      写入 {rf}')
    print('完成。')


if __name__ == '__main__':
    main()
