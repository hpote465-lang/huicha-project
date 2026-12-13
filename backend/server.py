# -*- coding: utf-8 -*-
"""
server.py —— 慧察演示服务后端

职责：
  1. 提供 REST 接口（启动/停止/上传/配置/人脸库/摄像头/报告）
  2. 通过 WebSocket 向前端逐帧推送结果
  3. 托管前端静态文件（构建后的 dist/）

★ 推送的数据结构与前端 src/data/store.js 完全一致，
  因此前端换成真数据时**一行都不用改**。

运行：
    pip install fastapi uvicorn numpy opencv-python pyyaml
    python backend/server.py --port 8000

    前端开发模式（vite 代理 /api 与 /ws 到本服务）：
        cd frontend && npm run dev
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import io
import json
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from fastapi import (FastAPI, HTTPException, Request,
                         WebSocket, WebSocketDisconnect)
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    FASTAPI_OK = True
except ImportError:
    FASTAPI_OK = False

from huicha.common import config as cfg
from huicha.common.sessions import SessionStore
from huicha.common.types import BEHAVIORS, LEVELS
from huicha.perception.facebank import FaceBank
from huicha.pipeline import Pipeline

#: 前端构建产物目录
DIST_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'frontend', 'dist')
DEFAULT_VIDEO = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'data', 'raw_videos', 'classroom_cn.mp4')
#: 匿名会话汇总目录；测试可用环境变量改到临时目录，避免污染真实历史。
SESSIONS_DIR = os.environ.get('HUICHA_SESSIONS_DIR', os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'sessions'))


# ==================================================================
# 运行时
# ==================================================================
class Runtime:
    """演示会话的运行时状态"""

    def __init__(self) -> None:
        self.pipeline = Pipeline()
        self.running = False
        self.source = 'upload'
        self.model = 'rtmw-dw-l-m'
        self.precision = 'onnx-fp32'
        self.thread: Optional[threading.Thread] = None
        self.stop_flag = threading.Event()
        self.latest: Optional[Dict[str, Any]] = None
        self.latest_lock = threading.Lock()
        self.started_at = time.time()
        self.video_path: Optional[str] = DEFAULT_VIDEO if os.path.exists(DEFAULT_VIDEO) else None
        self.camera_index = 0
        self.error = ''
        self.frames = 0
        self.sessions = SessionStore(SESSIONS_DIR)
        self.session_id: Optional[str] = None
        self._session_saved = False
        self._session_lock = threading.Lock()
        # 专注度统计（供 /api/report 用）
        self.att_sum = 0.0
        self.att_n = 0
        self.att_min = 1.0
        self.att_max = 0.0
        self.level_hist = [0, 0, 0, 0]
        self.present_counts: List[int] = []
        #: 四档等级阈值（启动时取一次，不要每帧都读 yaml）
        self.level_thresholds = cfg.all_thresholds().get('levelThresholds') or [
            [0.72, 0], [0.45, 1], [0.28, 2], [0.0, 3]]

    # ------------------------------------------------------------ 推帧
    def publish(self, payload: Dict[str, Any]) -> None:
        with self.latest_lock:
            self.latest = payload
        self.frames += 1
        # 累计专注度统计：每帧取在场学生的平均分
        people = payload.get('people') or []
        present_people = [p for p in people if p.get('present')]
        self.present_counts.append(len(present_people))
        vals = [float(p.get('attention', 0.0)) for p in present_people]
        if vals:
            avg = sum(vals) / len(vals)
            self.att_sum += avg
            self.att_n += 1
            self.att_min = min(self.att_min, avg)
            self.att_max = max(self.att_max, avg)
            for p in people:
                if not p.get('present'):
                    continue
                lv = self._level_of(float(p.get('attention', 0.0)))
                self.level_hist[lv] += 1

    def publish_result(self, res, frame) -> None:
        """Publish real frame + anonymous detections to the dashboard."""
        import cv2
        payload = res.to_dict()
        if frame is not None:
            height, width = frame.shape[:2]
            preview = frame
            if width > 960:
                scale = 960.0 / width
                preview = cv2.resize(frame, (960, int(height * scale)))
            ok, encoded = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 72])
            if ok:
                payload['frame_jpeg'] = ('data:image/jpeg;base64,' +
                    base64.b64encode(encoded.tobytes()).decode('ascii'))
                payload['frame_width'] = int(width)
                payload['frame_height'] = int(height)
        payload['backend'] = getattr(self.pipeline.backend, 'name', 'unknown')
        payload['behavior_ready'] = bool(self.pipeline.behavior.ready)
        payload['behavior_smooth_window'] = self.pipeline.behavior_smoother.window
        payload['experiment12_enabled'] = bool(self.pipeline.exp_enabled)
        payload['behavior_exp_ready'] = bool(self.pipeline.behavior_exp.ready)
        payload['attention_calibrated'] = False
        self.publish(payload)

    def _level_of(self, v: float) -> int:
        """专注度 → 四档等级（与 attention.yaml 的 level_thresholds 一致）"""
        for thr, lvl in self.level_thresholds:
            if v >= float(thr):
                return int(lvl)
        return 3

    def get_latest(self) -> Optional[Dict[str, Any]]:
        with self.latest_lock:
            return self.latest

    def reset_stats(self) -> None:
        self.frames = 0
        self.att_sum = 0.0
        self.att_n = 0
        self.att_min = 1.0
        self.att_max = 0.0
        self.level_hist = [0, 0, 0, 0]
        self.present_counts = []

    # ------------------------------------------------------------ 跑视频
    def start(self, source: str = 'mock',
              video_path: Optional[str] = None,
              camera_index: int = 0) -> None:
        self.stop()
        self.source = source
        self.video_path = video_path
        self.camera_index = int(camera_index)
        self.pipeline.reset()
        self.reset_stats()
        self._session_saved = False
        self.session_id = None
        with self.latest_lock:
            self.latest = None
        self.error = ''
        self.stop_flag.clear()
        self.running = True
        self.started_at = time.time()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_flag.set()
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=3.0)
        self.thread = None
        self._save_session()

    def _save_session(self) -> Optional[str]:
        """会话结束/切换时保存匿名聚合汇总；每段会话只保存一次。"""
        with self._session_lock:
            if self._session_saved:
                return self.session_id
            self._session_saved = True
            if not self.frames or not self.pipeline.anonymous:
                return None
            import statistics
            ended_at = time.time()
            duration = max(0.0, ended_at - self.started_at)
            counts = self.present_counts
            att_avg = self.att_sum / self.att_n if self.att_n else 0.0
            summary = {
                'schema_version': 1,
                'started_at': self.started_at,
                'ended_at': ended_at,
                'duration_s': round(duration, 3),
                'source': self.source,
                'backend': getattr(self.pipeline.backend, 'name', 'unknown'),
                'anonymous': True,
                'track_scope': 'current_video_only',
                'frames': int(self.frames),
                'stream_time_s': round(self.pipeline.stream_time, 3),
                'processed_fps': round(self.frames / duration, 3) if duration else 0.0,
                'attention_calibrated': False,
                'present': {
                    'min': min(counts) if counts else 0,
                    'median': float(statistics.median(counts)) if counts else 0.0,
                    'max': max(counts) if counts else 0,
                    'unique_tracks': len(self.pipeline.attendance),
                },
                'attention': {
                    'avg': round(att_avg, 4),
                    'min': round(self.att_min, 4) if self.att_n else 0.0,
                    'max': round(self.att_max, 4) if self.att_n else 0.0,
                    'samples': int(self.att_n),
                },
                'behaviors': [
                    {'id': i, 'label': BEHAVIORS[i], 'count': int(count)}
                    for i, count in enumerate(self.pipeline.beh_count) if count
                ],
                'experiment12_enabled': bool(self.pipeline.exp_enabled),
                'behaviors_exp': ([
                    {'id': i, 'label': BEHAVIORS[i], 'count': int(count)}
                    for i, count in enumerate(self.pipeline.beh_count_exp) if count
                ] if self.pipeline.exp_enabled else []),
                'attendance': self.pipeline.attendance_rows(),
                'error': self.error,
            }
            self.session_id = self.sessions.save(summary)
            if self.session_id:
                print(f'[sessions] 已保存匿名会话 {self.session_id}')
            return self.session_id

    def _worker(self) -> None:
        """后台线程：跑管线并把结果塞进 latest"""
        try:
            if self.source == 'upload' and self.video_path \
                    and os.path.exists(self.video_path):
                stride = int(cfg.get('default', 'video_frame_stride', 10))
                for res in self.pipeline.run_video(self.video_path, frame_stride=stride):
                    if self.stop_flag.is_set():
                        break
                    self.publish_result(res, self.pipeline.last_frame)
                    time.sleep(1.0 / 15.0)
            elif self.source == 'camera':
                self._worker_camera()
            else:
                raise RuntimeError('没有可用真实视频源；匿名实时模式不会生成 Mock 人物')
        except Exception as e:                                    # noqa: BLE001
            self.error = f'运行异常：{e!r}'
            print(f'[pipeline] 运行异常: {e!r}')
        finally:
            self.running = False
            self._save_session()

    def _worker_camera(self) -> None:
        """摄像头实时输入"""
        import cv2
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error = (f'无法打开摄像头（设备号 {self.camera_index}）。'
                          '请检查设备是否被占用、或改用上传视频模式。')
            print(f'[camera] {self.error}')
            return
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            while not self.stop_flag.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.error = '摄像头读取失败（可能被其他程序占用）'
                    break
                res = self.pipeline.process_frame(frame)
                self.publish_result(res, frame)
                time.sleep(1.0 / 15.0)
        finally:
            cap.release()


RUNTIME = Runtime()


# ==================================================================
# 工具
# ==================================================================
async def read_payload(request: Request) -> Dict[str, Any]:
    """
    同时兼容 JSON body 与表单 body。

    前端设置页用 JSON、控制条用 Form，两种都得认。
    """
    ctype = (request.headers.get('content-type') or '').lower()
    if 'application/json' in ctype:
        try:
            data = await request.json()
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    if 'multipart/form-data' in ctype:
        return await read_multipart(request)
    try:
        form = await request.form()
        return {k: v for k, v in form.items()}
    except Exception:
        return {}


async def read_multipart(request: Request) -> Dict[str, Any]:
    """
    解析 multipart/form-data，**不依赖 python-multipart**。

    ★ 为什么不用 FastAPI 的 File() / Form()：
      那两个参数在**注册路由时**就会去 import python-multipart，
      机器上没装这个包 → 整个服务直接起不来，连普通接口都用不了。
      而本机 pip 走不通代理，装不上。
      所以这里用标准库的 cgi.FieldStorage 自己解析：
      文本字段拿到 str，文件字段拿到 {'filename', 'content'}（bytes）。
    """
    ctype = request.headers.get('content-type') or ''
    raw = await request.body()
    env = {
        'REQUEST_METHOD': 'POST',
        'CONTENT_TYPE': ctype,
        'CONTENT_LENGTH': str(len(raw)),
    }
    try:
        import cgi
    except ImportError:
        cgi = None                                     # Python 3.13+ 移除了 cgi
    if cgi is not None:
        try:
            fs = cgi.FieldStorage(fp=io.BytesIO(raw),
                                  headers=request.headers, environ=env)
            out: Dict[str, Any] = {}
            for key in fs.keys():
                item = fs[key]
                if isinstance(item, list):
                    item = item[0]
                if getattr(item, 'filename', None):
                    out[key] = {'filename': item.filename,
                                'content': item.file.read()}
                else:
                    out[key] = item.value
            return out
        except Exception:
            pass
    # 回退：交给 starlette（需要 python-multipart）
    try:
        form = await request.form()
        out2: Dict[str, Any] = {}
        for k, v in form.items():
            out2[k] = v
        return out2
    except Exception:
        return {}


def _csv_bytes(header: List[str], rows: List[List[Any]]) -> bytes:
    """生成带 UTF-8 BOM 的 CSV（Excel 直开不乱码）"""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    for r in rows:
        w.writerow(r)
    return buf.getvalue().encode('utf-8-sig')


def _csv_response(data: bytes, filename: str) -> Response:
    return Response(
        content=data,
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )


# ==================================================================
# 应用
# ==================================================================
if FASTAPI_OK:
    app = FastAPI(title='慧察演示服务', version='1.1')
    app.add_middleware(
        CORSMiddleware,
        allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])

    # ---------------------------------------------------------- 页面
    @app.get('/')
    async def index():
        """优先托管构建后的前端；没有构建产物时给出提示"""
        dist_index = os.path.join(DIST_DIR, 'index.html')
        if os.path.exists(dist_index):
            return FileResponse(dist_index)
        return {
            'ok': True,
            'message': '前端尚未构建。开发模式请用 npm run dev（Vite 会代理 /api 与 /ws 到本服务）；'
                       '或执行 npm run build 后刷新本页面。',
            'api': '/docs',
            'health': '/api/health',
        }

    # ---------------------------------------------------------- 健康检查
    @app.get('/api/health')
    async def health():
        return {'ok': True, 'running': RUNTIME.running,
                'elapsed': round(time.time() - RUNTIME.started_at, 1),
                'frames': RUNTIME.frames,
                'source': RUNTIME.source,
                'error': RUNTIME.error,
                **RUNTIME.pipeline.snapshot()}

    # ---------------------------------------------------------- 启停
    @app.post('/api/start')
    async def start(request: Request):
        """
        启动分析。

        body: {"source": "mock|upload|camera", "model": "...", "precision": "...",
               "camera_index": 0}
        """
        payload = await read_payload(request)
        source = str(payload.get('source') or 'upload')
        model = str(payload.get('model') or RUNTIME.model)
        precision = str(payload.get('precision') or RUNTIME.precision)
        cam = int(payload.get('camera_index') or 0)
        RUNTIME.model = model
        RUNTIME.precision = precision
        if source == 'mock':
            source = 'upload'  # 兼容旧前端按钮，但实际运行真实课堂视频
        if source == 'upload' and not RUNTIME.video_path:
            raise HTTPException(400, '没有真实课堂视频，请先上传')
        if source == 'upload' and not os.path.isabs(RUNTIME.video_path):
            RUNTIME.video_path = os.path.abspath(RUNTIME.video_path)
        RUNTIME.start(source=source, video_path=RUNTIME.video_path,
                      camera_index=cam)
        return {'ok': True, 'source': source, 'model': model,
                'precision': precision, 'camera_index': cam}

    @app.post('/api/stop')
    async def stop():
        RUNTIME.stop()
        return {'ok': True}

    # ---------------------------------------------------------- 上传视频
    @app.post('/api/upload')
    async def upload(request: Request):
        """上传课堂视频并立即开始分析"""
        form = await read_multipart(request)
        f = form.get('file') or form.get('video')
        if not isinstance(f, dict) or 'content' not in f:
            raise HTTPException(400, '没有收到文件（表单字段名应为 file）')
        name = os.path.basename(str(f.get('filename') or 'video.mp4'))
        if not name:
            name = 'video.mp4'
        os.makedirs('uploads', exist_ok=True)
        dst = os.path.abspath(os.path.join('uploads', name))
        with open(dst, 'wb') as fp:
            fp.write(f['content'])
        RUNTIME.video_path = dst
        RUNTIME.start(source='upload', video_path=dst)
        return {'ok': True, 'path': dst, 'size': os.path.getsize(dst)}

    # ---------------------------------------------------------- 摄像头
    @app.post('/api/camera')
    async def camera(request: Request):
        """开启本机摄像头实时输入"""
        payload = await read_payload(request)
        idx = int(payload.get('device', payload.get('camera_index', 0)))
        RUNTIME.start(source='camera', camera_index=idx)
        return {'ok': True, 'source': 'camera', 'device': idx}

    @app.post('/api/camera/stop')
    async def camera_stop():
        RUNTIME.stop()
        return {'ok': True}

    @app.get('/api/camera/devices')
    async def camera_devices():
        """枚举可用摄像头（用 OpenCV 逐个试开）"""
        import cv2
        found: List[Dict[str, Any]] = []
        for i in range(6):
            cap = cv2.VideoCapture(i)
            ok = cap.isOpened()
            if ok:
                found.append({'index': i,
                              'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                              'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})
            cap.release()
        return {'devices': found}

    # ---------------------------------------------------------- 数据查询
    @app.get('/api/events')
    async def events():
        snap = RUNTIME.get_latest() or {}
        return {'events': snap.get('events', [])}

    @app.get('/api/attendance')
    async def attendance():
        """出勤明细（每行一个人）"""
        return {'attendance': RUNTIME.pipeline.attendance_rows()}

    @app.get('/api/behaviors')
    async def behaviors():
        """行为累计占比（行为统计页用）；实验路单独输出，不混入主统计"""
        cnt = RUNTIME.pipeline.beh_count
        total = sum(cnt) or 1
        cnt_exp = RUNTIME.pipeline.beh_count_exp
        total_exp = sum(cnt_exp) or 1
        return {
            'behaviors': [{'id': i, 'name': BEHAVIORS[i],
                           'count': cnt[i], 'pct': cnt[i] / total * 100}
                          for i in range(len(cnt))],
            'experiment12_enabled': bool(RUNTIME.pipeline.exp_enabled),
            'behaviors_exp': ([{'id': i, 'name': BEHAVIORS[i],
                                'count': cnt_exp[i],
                                'pct': cnt_exp[i] / total_exp * 100}
                               for i in range(len(cnt_exp))]
                              if RUNTIME.pipeline.exp_enabled else []),
        }

    # ---------------------------------------------------------- 行为模型开关
    @app.get('/api/behavior-model')
    async def behavior_model_get():
        """12 类实验模型开关状态与精度限定（设置页用）"""
        return {
            'enabled': bool(RUNTIME.pipeline.exp_enabled),
            'ready': bool(RUNTIME.pipeline.behavior_exp.ready),
            'class_ids': list(RUNTIME.pipeline.behavior_exp.class_ids),
            'proxy_labels': bool(cfg.get('behavior_experiment12',
                                         'proxy_labels', True)),
            'test_macro_f1': cfg.get('behavior_experiment12', 'test_macro_f1'),
            'note': '代理标签训练，未达部署精度；3 类主模型输出不受此开关影响',
        }

    @app.post('/api/behavior-model')
    async def behavior_model_set(request: Request):
        """
        切换 12 类实验模型开关：即时生效 + 持久化到 behavior.yaml。

        body: {"enabled": true|false}
        开 = 3 类主模型 + 12 类实验模型双路并行；关 = 仅 3 类主模型。
        """
        payload = await read_payload(request)
        raw = (payload or {}).get('enabled')
        if raw is None:
            raise HTTPException(400, '缺少 enabled 字段')
        if isinstance(raw, str):
            enabled = raw.strip().lower() in ('1', 'true', 'on', 'yes')
        else:
            enabled = bool(raw)
        cfg.save_behavior_flag(enabled)
        RUNTIME.pipeline.set_experiment12(enabled)
        return {'ok': True, 'enabled': enabled,
                'ready': bool(RUNTIME.pipeline.behavior_exp.ready)}

    @app.get('/api/persons')
    async def persons():
        snap = RUNTIME.get_latest() or {}
        return {'persons': snap.get('people', [])}

    # ---------------------------------------------------------- 配置
    @app.get('/api/config')
    async def get_config():
        """前端启动时拉取，覆盖本地默认值"""
        return cfg.all_thresholds()

    @app.post('/api/config')
    async def set_config(request: Request):
        """设置页保存阈值 —— 写到 configs/calib.yaml"""
        payload = await read_payload(request)
        mapping = {
            'gazeGate': 'gaze_gate',
            'peepGate': 'peep_gate',
            'attentionGate': 'attention_gate',
            'lowDuration': 'low_duration',
            'depthCorrection': 'depth_correction',
            'faceDistanceGate': 'face_distance_gate',
            'faceGeometryGate': 'face_geometry_gate',
            'smoothAlpha': 'state.smooth_alpha',
            'maxIncrement': 'state.max_increment',
            'reidTimeout': 'state.reid_timeout',
        }
        values: Dict[str, Any] = {}
        for k, v in (payload or {}).items():
            key = mapping.get(k)
            if key:
                values[key] = v
        if not values:
            return {'ok': True, 'updated': {}, 'message': '没有可更新的字段'}
        cfg.save_calib(values)
        # 让运行中的实例用上新阈值
        RUNTIME.pipeline.dispersion.gaze_gate = float(
            cfg.get('calib', 'gaze_gate', 38.2))
        RUNTIME.pipeline.dispersion.attention_gate = float(
            cfg.get('calib', 'attention_gate', 0.45))
        RUNTIME.pipeline.dispersion.low_duration = float(
            cfg.get('calib', 'low_duration', 6))
        RUNTIME.pipeline.pose.depth_correction = float(
            cfg.get('calib', 'depth_correction', 1.0))
        RUNTIME.pipeline.face.distance_gate = float(
            cfg.get('calib', 'face_distance_gate', 0.45))
        RUNTIME.pipeline.face.geometry_gate = float(
            cfg.get('calib', 'face_geometry_gate', 0.15))
        return {'ok': True, 'updated': values}

    @app.post('/api/settings')
    async def set_settings(request: Request):
        """
        /api/config 的别名。

        ★ 前端设置页早期注释里写的是 /api/settings，
          后端实际是 /api/config —— 两边对不上，保存按钮就一直是空操作。
          这里保留别名，两个路径都能用。
        """
        return await set_config(request)

    # ---------------------------------------------------------- 人脸库（匿名模式下关闭）
    def _identity_disabled():
        """匿名模式下人脸库接口一律 403：不实例化 FaceIdentifier，也不允许登记身份。"""
        if RUNTIME.pipeline.anonymous:
            raise HTTPException(
                403, '系统运行于匿名模式，人脸库/身份登记功能已关闭（privacy.yaml: anonymous=true）。'
                     '如需启用，请由管理员修改配置并重启服务。')
        return None

    @app.get('/api/roster')
    async def roster_list():
        """人脸库列表 + 概览（匿名模式返回 403）"""
        _identity_disabled()
        bank = FaceBank(cfg.get('face', 'facebank', 'data/labels/faces'))
        return {'identities': bank.list_identities(), 'stats': bank.stats()}

    @app.post('/api/roster')
    async def roster_add(request: Request):
        """
        登记人脸（匿名模式返回 403）。

        两种方式：
          1) multipart：name + file（jpg/png 人脸照片）
             需要 face_recognition；没装会返回 501 并说明原因。
          2) JSON：{"name": "张三", "encodings": [[128 个数], ...]}
             或 {"name": "张三", "keypoints": [[136*3 个数], ...]}（几何描述子）
        """
        _identity_disabled()
        ctype = (request.headers.get('content-type') or '').lower()
        bank = FaceBank(cfg.get('face', 'facebank', 'data/labels/faces'))

        if 'multipart/form-data' in ctype:
            form = await read_multipart(request)
            who = str(form.get('name') or '').strip()
            f = form.get('file')
            if not who:
                raise HTTPException(400, '缺少姓名（name）')
            if not isinstance(f, dict) or 'content' not in f:
                raise HTTPException(400, '没有收到图片（表单字段名应为 file）')
            try:
                import cv2
                import numpy as np
            except Exception:
                raise HTTPException(500, '缺少 opencv，无法处理上传的图片')
            buf = np.frombuffer(f['content'], dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img is None:
                raise HTTPException(400, '无法解码上传的图片（请上传 jpg/png）')
            try:
                import face_recognition
            except Exception:
                raise HTTPException(
                    501, '服务器未安装 face_recognition，无法从照片提取人脸特征。'
                         '请改用 JSON 方式提交已算好的特征向量，'
                         '或在服务器执行 pip install face_recognition')
            locs = face_recognition.face_locations(img)
            if not locs:
                raise HTTPException(400, '图片里没有检测到人脸')
            encs = face_recognition.face_encodings(img, locs)
            if not encs:
                raise HTTPException(400, '人脸特征提取失败')
            try:
                count = bank.add(who, [np.asarray(e).tolist() for e in encs])
            except ValueError as e:
                raise HTTPException(400, str(e))
            RUNTIME.pipeline.face.reload_bank()
            return {'ok': True, 'name': who, 'count': count,
                    'faces_in_image': len(encs)}

        payload = await read_payload(request)
        who = str(payload.get('name') or '').strip()
        if not who:
            raise HTTPException(400, '缺少姓名（name）')
        encs = payload.get('encodings')
        kps = payload.get('keypoints')
        if kps and not encs:
            # 由 136 点关键点算几何描述子
            from huicha.perception.face import _face_describer
            out = []
            for kp in kps:
                arr = np.asarray(kp, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[0] < 136:
                    raise HTTPException(400, 'keypoints 每项必须是 [136,3] 的数组')
                out.append(_face_describer(arr[:136, :2]).tolist())
            encs = out
        if not encs:
            raise HTTPException(
                400, '没有可登记的特征。请提供 encodings（128 维）或 keypoints（[136,3]）')
        try:
            count = bank.add(who, encs)
        except ValueError as e:
            raise HTTPException(400, str(e))
        RUNTIME.pipeline.face.reload_bank()
        return {'ok': True, 'name': who, 'count': count}

    @app.delete('/api/roster/{who}')
    async def roster_delete(who: str):
        """删除一个身份（匿名模式返回 403）"""
        _identity_disabled()
        bank = FaceBank(cfg.get('face', 'facebank', 'data/labels/faces'))
        if not bank.delete(who):
            raise HTTPException(404, f'人脸库中没有「{who}」')
        RUNTIME.pipeline.face.reload_bank()
        return {'ok': True, 'deleted': who}

    # ---------------------------------------------------------- 匿名历史会话
    @app.get('/api/sessions')
    async def sessions_list():
        """已结束的匿名会话汇总（倒序，不含逐帧图像/关键点/姓名）。"""
        return {'sessions': RUNTIME.sessions.list()}

    @app.get('/api/sessions/{session_id}')
    async def session_detail(session_id: str):
        data = RUNTIME.sessions.get(session_id)
        if data is None:
            raise HTTPException(404, '会话不存在或编号无效')
        return data

    @app.delete('/api/sessions/{session_id}')
    async def session_delete(session_id: str):
        if not RUNTIME.sessions.delete(session_id):
            raise HTTPException(404, '会话不存在或编号无效')
        return {'ok': True, 'deleted': session_id}

    # ---------------------------------------------------------- 报告
    @app.get('/api/report')
    async def report():
        """本次会话的综合报告（前端「导出报表」用）"""
        snap = RUNTIME.get_latest() or {}
        att = RUNTIME.att_sum / RUNTIME.att_n if RUNTIME.att_n else 0.0
        cnt = RUNTIME.pipeline.beh_count
        total = sum(cnt) or 1
        return {
            'session': {
                'started_at': RUNTIME.started_at,
                'elapsed_s': round(time.time() - RUNTIME.started_at, 1),
                'frames': RUNTIME.frames,
                'fps': RUNTIME.pipeline.snapshot()['fps'],
                'source': RUNTIME.source,
                'model': RUNTIME.model,
                'precision': RUNTIME.precision,
                'video': RUNTIME.video_path,
                'error': RUNTIME.error,
            },
            'backend': RUNTIME.pipeline.snapshot(),
            'attention': {
                'avg': round(att, 4),
                'min': round(RUNTIME.att_min, 4) if RUNTIME.att_n else 0.0,
                'max': round(RUNTIME.att_max, 4) if RUNTIME.att_n else 0.0,
                'level_hist': [{'level': LEVELS[i], 'count': RUNTIME.level_hist[i]}
                               for i in range(len(LEVELS))],
                'samples': RUNTIME.att_n,
            },
            'behaviors': [{'id': i, 'name': BEHAVIORS[i], 'count': cnt[i],
                           'pct': round(cnt[i] / total * 100, 2)}
                          for i in range(len(cnt))],
            'experiment12_enabled': bool(RUNTIME.pipeline.exp_enabled),
            'behaviors_exp': ([{'id': i, 'name': BEHAVIORS[i],
                                'count': RUNTIME.pipeline.beh_count_exp[i],
                                'pct': round(RUNTIME.pipeline.beh_count_exp[i]
                                             / (sum(RUNTIME.pipeline.beh_count_exp) or 1)
                                             * 100, 2)}
                               for i in range(len(RUNTIME.pipeline.beh_count_exp))]
                              if RUNTIME.pipeline.exp_enabled else []),
            'attendance': RUNTIME.pipeline.attendance_rows(),
            'events': snap.get('events', []),
            'config': cfg.all_thresholds(),
        }

    @app.get('/api/report.csv')
    async def report_csv():
        """匿名到课明细 CSV：一条临时轨迹一行（无姓名列）"""
        rows = RUNTIME.pipeline.attendance_rows()
        header = ['目标ID', '观测帧数', '平均专注度(未标定)', '到课状态']
        data = [[r['track_id'], r['frames'],
                 f"{r['attention_avg']:.4f}", '到课'] for r in rows]
        return _csv_response(_csv_bytes(header, data), 'huicha_report.csv')

    # ---------------------------------------------------------- 导出
    @app.get('/api/export.csv')
    async def export_csv():
        """注意力分散事件 CSV（带 UTF-8 BOM，Excel 直开不乱码；匿名，无姓名列）"""
        snap = RUNTIME.get_latest() or {}
        header = ['时刻', '目标ID', '事件类型', '证据值']
        rows = [[e.get('t', ''), e.get('track_id', ''),
                 e.get('label', ''), e.get('value', '')]
                for e in snap.get('events', [])]
        return _csv_response(_csv_bytes(header, rows), 'huicha_events.csv')

    # ---------------------------------------------------------- WebSocket
    @app.websocket('/ws')
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        last_sent = -1
        try:
            while True:
                payload = RUNTIME.get_latest()
                if payload and int(payload.get('frame_id', 0)) != last_sent:
                    await ws.send_text(json.dumps(payload, ensure_ascii=False))
                    last_sent = int(payload.get('frame_id', 0))
                elif payload is None and last_sent < 0:
                    await ws.send_text(json.dumps({
                        'frame_id': 0, 'people': [], 'history': [],
                        'behCount': [], 'events': [], 'fps': 0, 'present': 0
                    }, ensure_ascii=False))
                    last_sent = 0
                await asyncio.sleep(0.05)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    # ---------------------------------------------------------- 静态资源
    if os.path.isdir(os.path.join(DIST_DIR, 'assets')):
        app.mount('/assets', StaticFiles(directory=os.path.join(DIST_DIR, 'assets')),
                  name='assets')

    @app.get('/{full_path:path}')
    async def spa_fallback(full_path: str):
        """
        单页应用兜底：静态文件存在就返回它，否则返回 index.html。

        ★ 必须放在**所有** API 路由之后注册，
          否则它会把 /api/... 全吃掉。
        """
        if full_path.startswith('api/') or full_path in ('api', 'ws'):
            raise HTTPException(404, '接口不存在')
        safe = os.path.normpath(full_path).lstrip('.\\')
        target = os.path.join(DIST_DIR, safe)
        if safe and os.path.isfile(target) and \
                os.path.abspath(target).startswith(os.path.abspath(DIST_DIR)):
            return FileResponse(target)
        index = os.path.join(DIST_DIR, 'index.html')
        if os.path.exists(index):
            return FileResponse(index)
        raise HTTPException(404, '前端尚未构建，请执行 npm run build')


# ==================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description='慧察演示服务')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--autostart', action='store_true', help='启动后自动开始演示模式')
    ap.add_argument('--source', default='mock',
                    choices=['mock', 'upload', 'camera'],
                    help='自动启动时的数据源')
    a = ap.parse_args()

    if not FASTAPI_OK:
        print('缺少依赖，请先执行：pip install fastapi uvicorn')
        return
    if a.autostart:
        RUNTIME.start(source=a.source)

    import uvicorn
    print(f'慧察演示服务启动中…  http://{a.host}:{a.port}')
    print(f'  接口文档: http://{a.host}:{a.port}/docs')
    uvicorn.run(app, host=a.host, port=a.port, log_level='info')


if __name__ == '__main__':
    main()
