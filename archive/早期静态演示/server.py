# -*- coding: utf-8 -*-
"""
慧察 · 演示系统后端
------------------------------------------------------------------
职责：
  1. 托管前端静态文件（demo/web/）
  2. 提供 REST 接口：启动/停止分析、导出报表、查询事件与点名
  3. 通过 WebSocket 向前端推送逐帧结果（结构与前端 mock 完全一致）

★ 关键约定：推送的数据结构必须与 demo/web/mock.js 中的 MOCK.state 同构，
  前端渲染函数因此无需区分数据来源，接真模型时前端零改动。

运行：
  pip install fastapi uvicorn
  python -m huicha.cli demo --port 8000
  或  python demo/server.py --port 8000
"""
import asyncio
import csv
import io
import json
import os
import time
from typing import Any, Dict, List, Optional

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')

try:
    from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    FASTAPI_OK = True
except ImportError:                                    # 依赖缺失时仍可预览
    FASTAPI_OK = False


# ===================================================================
# 运行时状态
# ===================================================================
class Runtime:
    """演示会话的运行时状态；真实接入时把 pipeline 换成 huicha.demo.pipeline"""

    def __init__(self):
        self.running = False
        self.source = 'mock'
        self.model = 'rtmpose-m'
        self.precision = 'fp16'
        self.frame_id = 0
        self.clients: List[WebSocket] = []
        self.events: List[Dict[str, Any]] = []
        self.attendance: Dict[str, Dict[str, Any]] = {}
        self.history: List[Dict[str, float]] = []
        self.beh_count = [0] * 15
        self.started_at = time.time()

    # ---- 真实实现应替换此处 ----
    def step(self) -> Dict[str, Any]:
        """推进一帧并返回本帧结果（真实实现：调 pipeline.process_frame）"""
        self.frame_id += 1
        return {}

    def snapshot(self) -> Dict[str, Any]:
        return {
            'frame_id': self.frame_id,
            'fps': 15.0,
            'present': len(self.attendance),
            'people': [],
            'history': self.history,
            'behCount': self.beh_count,
            'events': self.events[:14],
        }


RUNTIME = Runtime()


# ===================================================================
# 应用
# ===================================================================
if FASTAPI_OK:
    app = FastAPI(title='慧察演示服务', version='1.0')
    app.mount('/static', StaticFiles(directory=WEB_DIR), name='static')

    @app.get('/')
    async def index():
        return FileResponse(os.path.join(WEB_DIR, 'index.html'))

    @app.get('/api/health')
    async def health():
        return {'ok': True, 'running': RUNTIME.running,
                'frame_id': RUNTIME.frame_id, 'elapsed': time.time() - RUNTIME.started_at}

    @app.post('/api/start')
    async def start(source: str = Form('mock'), model: str = Form('rtmpose-m'),
                    precision: str = Form('fp16')):
        RUNTIME.running = True
        RUNTIME.source = source
        RUNTIME.model = model
        RUNTIME.precision = precision
        RUNTIME.started_at = time.time()
        return {'ok': True, 'source': source, 'model': model, 'precision': precision}

    @app.post('/api/stop')
    async def stop():
        RUNTIME.running = False
        return {'ok': True}

    @app.post('/api/upload')
    async def upload(file: UploadFile = File(...)):
        """上传课堂视频，落盘到临时目录并启动分析"""
        os.makedirs('uploads', exist_ok=True)
        dst = os.path.join('uploads', os.path.basename(file.filename or 'video.mp4'))
        with open(dst, 'wb') as f:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        RUNTIME.source = 'upload'
        RUNTIME.running = True
        return {'ok': True, 'path': dst, 'size': os.path.getsize(dst)}

    @app.get('/api/events')
    async def events():
        return {'events': RUNTIME.events}

    @app.get('/api/attendance')
    async def attendance():
        return {'attendance': RUNTIME.attendance}

    @app.get('/api/export.csv')
    async def export_csv():
        """导出注意力分散事件 CSV（带 UTF-8 BOM，Excel 直接打开不乱码）"""
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(['时刻', '姓名', '目标ID', '事件类型', '证据值'])
        for e in RUNTIME.events:
            w.writerow([e.get('t', ''), e.get('name', ''), e.get('id', ''),
                        e.get('label', ''), e.get('value', '')])
        data = buf.getvalue().encode('utf-8-sig')
        return StreamingResponse(
            io.BytesIO(data),
            media_type='text/csv; charset=utf-8',
            headers={'Content-Disposition': 'attachment; filename="huicha_events.csv"'})

    @app.websocket('/ws')
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        RUNTIME.clients.append(ws)
        try:
            while True:
                if RUNTIME.running:
                    payload = RUNTIME.snapshot()
                    await ws.send_text(json.dumps(payload, ensure_ascii=False))
                await asyncio.sleep(1.0 / 15.0)      # 目标推送频率 15 Hz
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            if ws in RUNTIME.clients:
                RUNTIME.clients.remove(ws)

else:                                                  # pragma: no cover
    app = None


def main():
    import argparse
    ap = argparse.ArgumentParser(description='慧察演示系统')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    a = ap.parse_args()
    if not FASTAPI_OK:
        print('未安装 fastapi / uvicorn，请先执行：')
        print('    pip install fastapi uvicorn')
        print('或直接双击 demo/preview.html 查看离线预览版。')
        return
    import uvicorn
    print(f'慧察演示系统启动中…  http://{a.host}:{a.port}')
    uvicorn.run(app, host=a.host, port=a.port, log_level='info')


if __name__ == '__main__':
    main()
