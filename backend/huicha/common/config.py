# -*- coding: utf-8 -*-
"""
config.py —— 配置加载

★ 所有可调参数集中在 configs/*.yaml，代码里不出现魔法值。
  改配置 → 重启生效 → 前后端通过 /api/config 同步。
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

import yaml

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), 'configs')

#: 项目根目录（backend/ 的上一层）
#:
#: ★ 目录归属约定（别搞混）：
#:     backend/configs/    后端配置   —— 相对 backend/
#:     backend/weights/    模型权重   —— 相对 backend/
#:     data/labels/faces/  人脸库     —— 相对**项目根**
#:     data/raw_videos/    原始视频   —— 相对**项目根**
#: 历史 bug：人脸库按 backend/ 解析，结果指到 backend/data/labels/faces，
#:   与 scripts/_CONVENTIONS.md 第 1 节的约定不一致，登记的人脸找不到。
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

_CACHE: Dict[str, Dict[str, Any]] = {}


def load(name: str, reload: bool = False) -> Dict[str, Any]:
    """
    读取一个 yaml 配置。

    :param name: 文件名（不带 .yaml）
    """
    if not reload and name in _CACHE:
        return _CACHE[name]
    path = os.path.join(CONFIG_DIR, f'{name}.yaml')
    if not os.path.exists(path):
        raise FileNotFoundError(f'配置文件不存在: {path}')
    with open(path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    _CACHE[name] = data
    return data


def get(name: str, dotted: str, default: Any = None) -> Any:
    """
    按点号路径取值：get('calib', 'state.smooth_alpha', 0.5)
    """
    node: Any = load(name)
    for part in dotted.split('.'):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return default
    return node


def all_thresholds() -> Dict[str, Any]:
    """
    汇总所有阈值，供前端 /api/config 使用。
    ★ 前端启动时拉这份数据覆盖本地默认值，
      保证「设置页改阈值 → 画面判定同步生效」且前后端只有一份真源。
    """
    calib = load('calib')
    attn = load('attention')
    dflt = load('default')
    return {
        'gazeGate': calib.get('gaze_gate', 38.2),
        'peepGate': calib.get('peep_gate', -42.0),
        'attentionGate': calib.get('attention_gate', 0.45),
        'lowDuration': calib.get('low_duration', 6),
        'depthCorrection': calib.get('depth_correction', 1.0),
        'faceDistanceGate': calib.get('face_distance_gate', 0.45),
        'faceGeometryGate': calib.get('face_geometry_gate', 0.15),
        'smoothAlpha': calib.get('state', {}).get('smooth_alpha', 0.5),
        'maxIncrement': calib.get('state', {}).get('max_increment', 1.0),
        'reidTimeout': calib.get('state', {}).get('reid_timeout', 5.0),
        'decayHalfLife': calib.get('state', {}).get('decay_half_life', 2.0),
        'membership': attn.get('membership'),
        'anglePoints': attn.get('angle_points'),
        'levelThresholds': attn.get('level_thresholds'),
        'interval': dflt.get('interval'),
        'runtime': dflt.get('runtime'),
        'calibrationStatus': calib.get('calibration', {}).get('status', 'PENDING'),
    }


def save_calib(values: Dict[str, Any]) -> None:
    """
    保存阈值（设置页提交时调用）。

    :param values: 形如 {'gaze_gate': 38.2, 'state.smooth_alpha': 0.5}
    """
    path = os.path.join(CONFIG_DIR, 'calib.yaml')
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read()

    import re
    for key, val in values.items():
        if '.' in key:
            head, tail = key.split('.', 1)
            raw = re.sub(rf'(?m)^(\s*{re.escape(tail)}\s*:\s*).*$',
                         rf'\g<1>{val}', raw)
        else:
            raw = re.sub(rf'(?m)^({re.escape(key)}\s*:\s*).*$',
                         rf'\g<1>{val}', raw)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(raw)
    _CACHE.pop('calib', None)


def save_behavior_flag(enabled: bool) -> None:
    """
    持久化 12 类实验模型开关（设置页提交时调用）。

    只替换 behavior.yaml 中 experiment12_enabled 的取值，保留注释与其余内容；
    写回后清缓存，保证后续 get('behavior', ...) 读到新值。
    """
    import re
    path = os.path.join(CONFIG_DIR, 'behavior.yaml')
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read()
    val = 'true' if enabled else 'false'
    raw = re.sub(r'(?m)^(experiment12_enabled\s*:\s*).*$', rf'\g<1>{val}', raw)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(raw)
    _CACHE.pop('behavior', None)
