# -*- coding: utf-8 -*-
"""匿名会话存储：读写、删除、路径校验和身份字段闸门。"""
import json

from huicha.common.sessions import SessionStore


def valid_summary():
    return {
        'schema_version': 1,
        'started_at': 100.0,
        'ended_at': 110.0,
        'source': 'upload',
        'anonymous': True,
        'attention_calibrated': False,
        'frames': 3,
        'behaviors': [{'id': 1, 'label': '低头写字', 'count': 2}],
        'attendance': [{'track_id': 'ID-01', 'frames': 3, 'attention_avg': 0.5}],
    }


def test_save_get_list_delete_roundtrip(tmp_path):
    store = SessionStore(str(tmp_path / 'sessions'))
    session_id = store.save(valid_summary())
    assert session_id is not None

    saved = store.get(session_id)
    assert saved['id'] == session_id
    assert saved['attendance'][0]['track_id'] == 'ID-01'
    assert 'name' not in json.dumps(saved, ensure_ascii=False)

    listed = store.list()
    assert len(listed) == 1
    assert listed[0]['id'] == session_id
    assert 'attendance' not in listed[0]  # 列表保持轻量

    assert store.delete(session_id) is True
    assert store.get(session_id) is None
    assert store.delete(session_id) is False


def test_rejects_identity_image_and_keypoint_fields(tmp_path):
    store = SessionStore(str(tmp_path / 'sessions'))
    for key in ('name', 'face', 'encoding', 'image', 'frame_jpeg', 'kp136'):
        payload = valid_summary()
        payload['attendance'][0][key] = 'forbidden'
        assert store.save(payload) is None
    assert store.list() == []


def test_invalid_ids_cannot_escape_store(tmp_path):
    store = SessionStore(str(tmp_path / 'sessions'))
    assert store.get('../secret') is None
    assert store.get('20261208-214033') is None  # 缺少毫秒段
    assert store.delete('../../x') is False
