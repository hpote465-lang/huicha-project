# -*- coding: utf-8 -*-
"""在线接口的匿名口径、CSV 导出和会话持久化回归测试。"""
import csv
import io
import json
import time

import pytest
from fastapi.testclient import TestClient

import server
from huicha.common.sessions import SessionStore


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path):
    """每个测试使用独立会话目录，不启动真实模型/视频线程。"""
    server.RUNTIME.stop()
    server.RUNTIME.pipeline.reset()
    server.RUNTIME.reset_stats()
    server.RUNTIME.sessions = SessionStore(str(tmp_path / 'sessions'))
    server.RUNTIME.session_id = None
    server.RUNTIME._session_saved = False
    server.RUNTIME.error = ''
    server.RUNTIME.source = 'upload'
    with server.RUNTIME.latest_lock:
        server.RUNTIME.latest = None
    yield
    server.RUNTIME.stop()


@pytest.fixture
def client():
    return TestClient(server.app)


def populate_attendance():
    p = server.RUNTIME.pipeline
    p.attendance = {'ID-01': 12, 'ID-02': 4}
    p.attendance_att = {'ID-01': 6.0, 'ID-02': 1.0}


def read_csv(response):
    assert response.status_code == 200
    return list(csv.reader(io.StringIO(response.content.decode('utf-8-sig'))))


def test_roster_identity_api_is_closed_in_anonymous_mode(client):
    for response in (
        client.get('/api/roster'),
        client.post('/api/roster', json={'name': '不应登记', 'encodings': [[0.0] * 128]}),
        client.delete('/api/roster/ID-01'),
    ):
        assert response.status_code == 403
        assert '匿名模式' in response.json()['detail']


def test_health_and_attendance_have_no_identity(client):
    populate_attendance()
    health = client.get('/api/health').json()
    assert health['backend'] == 'rtmw_onnx'
    assert health['face_mode'] == 'disabled'
    assert health['liveness_enabled'] is False

    rows = client.get('/api/attendance').json()['attendance']
    assert rows[0]['track_id'] == 'ID-01'
    assert all('name' not in row for row in rows)


def test_report_csv_is_anonymous_and_does_not_crash(client):
    populate_attendance()
    rows = read_csv(client.get('/api/report.csv'))
    assert rows[0] == ['目标ID', '观测帧数', '平均专注度(未标定)', '到课状态']
    assert '姓名' not in rows[0]
    assert rows[1] == ['ID-01', '12', '0.5000', '到课']


def test_event_csv_has_no_name_column_or_value(client):
    with server.RUNTIME.latest_lock:
        server.RUNTIME.latest = {'events': [{
            't': 1.25, 'name': '绝不能导出', 'track_id': 'ID-01',
            'label': 'gaze', 'value': 40,
        }]}
    rows = read_csv(client.get('/api/export.csv'))
    assert rows[0] == ['时刻', '目标ID', '事件类型', '证据值']
    assert rows[1][1] == 'ID-01'
    assert '绝不能导出' not in response_text(rows)


def response_text(rows):
    return json.dumps(rows, ensure_ascii=False)


def test_stop_persists_one_anonymous_session_and_api_reads_it(client):
    populate_attendance()
    runtime = server.RUNTIME
    runtime.frames = 3
    runtime.present_counts = [4, 4, 5]
    runtime.started_at = time.time() - 2.0
    runtime.pipeline.beh_count[1] = 2
    runtime.pipeline.beh_count[7] = 1

    runtime.stop()
    runtime.stop()  # 幂等：重复停止不生成第二份
    assert runtime.session_id is not None

    listed = client.get('/api/sessions').json()['sessions']
    assert len(listed) == 1
    session_id = listed[0]['id']
    detail = client.get(f'/api/sessions/{session_id}').json()
    assert detail['frames'] == 3
    assert detail['present'] == {'min': 4, 'median': 4.0, 'max': 5, 'unique_tracks': 2}
    assert detail['attention_calibrated'] is False
    assert {b['id']: b['count'] for b in detail['behaviors']} == {1: 2, 7: 1}
    assert all('name' not in row for row in detail['attendance'])

    assert client.get('/api/sessions/not-a-session').status_code == 404
    assert client.delete(f'/api/sessions/{session_id}').status_code == 200
    assert client.get(f'/api/sessions/{session_id}').status_code == 404
