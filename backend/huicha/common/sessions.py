# -*- coding: utf-8 -*-
"""
sessions.py —— 匿名会话持久化

为什么需要：
    看板的数据只存在于 Runtime 的内存里，点「停止」或换一个视频就全部清空，
    一节课结束后拿不到任何汇总。本模块在会话结束时把**纯聚合**结果落盘，
    之后可以通过 /api/sessions 回看。

隐私边界（与 configs/privacy.yaml 一致）：
    - 只保存计数、时长、均值等聚合量；
    - 轨迹只以 ID-xx 形式出现，且 track_scope=current_video_only，
      跨会话的 ID-xx 不代表同一个人；
    - 不保存姓名、不保存图像、不保存关键点、不保存事件明细里的任何身份字段。
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

_ID_RE = re.compile(r'^\d{8}-\d{6}-\d{3}$')   # 20261208-214033-123
_FORBIDDEN_KEYS = {'name', 'face', 'encoding', 'image', 'frame_jpeg', 'kp136'}


def _assert_anonymous(payload: Dict[str, Any]) -> None:
    """最后一道闸：任何带身份/图像字段的会话记录都拒绝落盘。"""
    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in _FORBIDDEN_KEYS:
                    raise ValueError(f'匿名会话记录不允许包含字段: {k}')
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)
    walk(payload)


class SessionStore:
    """会话汇总的读写。目录不存在或不可写时静默降级为只读/不可用，不影响主链路。"""

    def __init__(self, directory: str) -> None:
        self.dir = os.path.abspath(directory)
        self.enabled = True
        try:
            os.makedirs(self.dir, exist_ok=True)
        except OSError:
            self.enabled = False

    # ------------------------------------------------------------ 写
    def save(self, summary: Dict[str, Any]) -> Optional[str]:
        """保存一份会话汇总，返回会话 id；失败返回 None（由调用方记录日志，不抛）。"""
        if not self.enabled:
            return None
        try:
            _assert_anonymous(summary)
            session_id = time.strftime('%Y%m%d-%H%M%S') + f'-{int(time.time() * 1000) % 1000:03d}'
            summary = dict(summary)
            summary['id'] = session_id
            path = self._path(session_id)
            tmp = path + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as fp:
                json.dump(summary, fp, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
            return session_id
        except (OSError, ValueError, TypeError) as e:
            print(f'[sessions] 保存会话失败: {e!r}')
            return None

    # ------------------------------------------------------------ 读
    def list(self, limit: int = 100) -> List[Dict[str, Any]]:
        """按时间倒序列出会话摘要（不含 attendance 明细，列表更轻）。"""
        if not self.enabled or not os.path.isdir(self.dir):
            return []
        items = []
        for name in os.listdir(self.dir):
            if not name.endswith('.json'):
                continue
            data = self._read(name[:-5])
            if data:
                items.append({k: v for k, v in data.items() if k != 'attendance'})
        items.sort(key=lambda d: d.get('id', ''), reverse=True)
        return items[:max(1, int(limit))]

    def get(self, session_id: str) -> Optional[Dict[str, Any]]:
        if not _ID_RE.match(session_id or ''):
            return None
        return self._read(session_id)

    def delete(self, session_id: str) -> bool:
        if not _ID_RE.match(session_id or ''):
            return False
        path = self._path(session_id)
        if not os.path.isfile(path):
            return False
        try:
            os.remove(path)
            return True
        except OSError:
            return False

    # ------------------------------------------------------------ 内部
    def _path(self, session_id: str) -> str:
        return os.path.join(self.dir, f'{session_id}.json')

    def _read(self, session_id: str) -> Optional[Dict[str, Any]]:
        if not _ID_RE.match(session_id):
            return None
        try:
            with open(self._path(session_id), 'r', encoding='utf-8') as fp:
                data = json.load(fp)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None
