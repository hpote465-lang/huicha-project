# -*- coding: utf-8 -*-
"""
facebank.py —— 人脸库管理

人脸库就是「文件夹即身份」：
    data/labels/faces/
        张思远/encoding.json     ← 该人的多张特征（每行一个向量）
        李思彤/encoding.json

新增学生 = 新增目录，不需要改任何代码。

两种特征并存，**靠维度区分**，不要混写：
    128 维 —— dlib / face_recognition 的 128 维人脸嵌入（正式方案）
    136 维 —— 由 68 点关键点归一化得到的几何描述子（无依赖兜底方案）
写入时把实际维度记在 encoding.json 的顶层结构里：

    {"dim": 128, "encodings": [[...], [...]]}

旧格式（纯二维数组）也兼容读取。
"""
from __future__ import annotations

import json
import os
import shutil
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: dlib 人脸嵌入维度
DIM_DLIB = 128
#: 几何描述子维度（68 点 × 2 坐标）
DIM_GEOM = 136


class FaceBank:
    """人脸库的读写"""

    def __init__(self, root: str):
        self.root = root

    # ------------------------------------------------------------ 定位
    def _abs_root(self) -> str:
        """人脸库根目录（相对路径按**项目根**解析，见 config.PROJECT_ROOT）"""
        if os.path.isabs(self.root):
            return self.root
        from ..common.config import PROJECT_ROOT
        return os.path.join(PROJECT_ROOT, self.root)

    def _dir_of(self, name: str) -> str:
        return os.path.join(self._abs_root(), name)

    def _file_of(self, name: str) -> str:
        return os.path.join(self._dir_of(name), 'encoding.json')

    # ------------------------------------------------------------ 查询
    def exists(self) -> bool:
        return os.path.isdir(self._abs_root())

    def list_identities(self) -> List[Dict]:
        """
        列出所有身份。

        :return: [{'name','count','dim','updated'}]
        """
        root = self._abs_root()
        if not os.path.isdir(root):
            return []
        out: List[Dict] = []
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            if not os.path.isdir(d):
                continue
            f = os.path.join(d, 'encoding.json')
            count, dim, updated = 0, 0, 0.0
            if os.path.exists(f):
                updated = os.path.getmtime(f)
                try:
                    with open(f, 'r', encoding='utf-8') as fp:
                        data = json.load(fp)
                    if isinstance(data, dict):
                        dim = int(data.get('dim', 0))
                        vecs = data.get('encodings', [])
                    else:
                        vecs = data
                    count = len(vecs)
                    if not dim and count:
                        dim = len(vecs[0])
                except Exception:
                    pass
            out.append({'name': name, 'count': count, 'dim': dim,
                        'updated': updated})
        return out

    def load(self) -> Tuple[List[str], List[np.ndarray], int]:
        """
        载入全部特征。

        :return: (姓名列表, 特征列表, 维度)
        """
        names: List[str] = []
        vecs: List[np.ndarray] = []
        dim = 0
        root = self._abs_root()
        if not os.path.isdir(root):
            return names, vecs, dim
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            f = os.path.join(d, 'encoding.json')
            if not os.path.isdir(d) or not os.path.exists(f):
                continue
            try:
                with open(f, 'r', encoding='utf-8') as fp:
                    data = json.load(fp)
            except Exception:
                continue
            if isinstance(data, dict):
                raw = data.get('encodings', [])
            else:
                raw = data
            for v in raw:
                arr = np.asarray(v, dtype=np.float32).ravel()
                if arr.size not in (DIM_DLIB, DIM_GEOM):
                    continue
                if dim == 0:
                    dim = int(arr.size)
                elif int(arr.size) != dim:
                    # 不同维度的特征不能混在一库里比对
                    continue
                names.append(name)
                vecs.append(arr)
        return names, vecs, dim

    # ------------------------------------------------------------ 写入
    def add(self, name: str, encodings: Sequence[Sequence[float]]) -> int:
        """
        登记（或追加）一个身份的特征。

        :param name:       姓名，同时作为目录名
        :param encodings: 一个或多个特征向量
        :return: 该身份当前累计的特征条数
        """
        name = (name or '').strip()
        if not name:
            raise ValueError('姓名不能为空')
        if '/' in name or '\\' in name or name in ('.', '..'):
            raise ValueError(f'姓名含非法字符：{name}')

        arrs: List[List[float]] = []
        for v in encodings:
            a = np.asarray(v, dtype=np.float32).ravel()
            if a.size not in (DIM_DLIB, DIM_GEOM):
                raise ValueError(
                    f'特征维度必须是 {DIM_DLIB}（dlib）或 {DIM_GEOM}（几何），'
                    f'实际收到 {a.size}')
            arrs.append([round(float(x), 6) for x in a])
        if not arrs:
            raise ValueError('没有可写入的特征向量')

        d = self._dir_of(name)
        os.makedirs(d, exist_ok=True)
        f = self._file_of(name)
        old: List[List[float]] = []
        dim = len(arrs[0])
        if os.path.exists(f):
            try:
                with open(f, 'r', encoding='utf-8') as fp:
                    data = json.load(fp)
                if isinstance(data, dict):
                    old = data.get('encodings', [])
                    dim = int(data.get('dim', dim))
                else:
                    old = data
            except Exception:
                old = []
        # 维度不一致时不能混写：旧的是 128 维、新的是 136 维 → 拒绝
        if old and len(old[0]) != len(arrs[0]):
            raise ValueError(
                f'该身份已存在 {len(old[0])} 维特征，不能混入 '
                f'{len(arrs[0])} 维特征。请先删除重建。')
        payload = {'dim': dim, 'encodings': old + arrs,
                   'updated': time.strftime('%Y-%m-%d %H:%M:%S')}
        with open(f, 'w', encoding='utf-8') as fp:
            json.dump(payload, fp, ensure_ascii=False, indent=2)
        return len(payload['encodings'])

    def delete(self, name: str) -> bool:
        """删除一个身份（连同目录）。不存在返回 False"""
        d = self._dir_of(name)
        if not os.path.isdir(d):
            return False
        shutil.rmtree(d)
        return True

    def stats(self) -> Dict:
        """人脸库概览"""
        ids = self.list_identities()
        names, vecs, dim = self.load()
        return {
            'root': self._abs_root(),
            'exists': self.exists(),
            'identities': len(ids),
            'encodings': len(vecs),
            'dim': dim,
            'mode': ('dlib' if dim == DIM_DLIB
                     else ('geometry' if dim == DIM_GEOM else 'none')),
        }
