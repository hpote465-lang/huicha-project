# -*- coding: utf-8 -*-
"""
integration_check.py —— 前后端联调自测

对着真实跑起来的服务逐个打接口，验证：
    1. 健康检查与启停
    2. WebSocket 能持续推帧
    3. 配置读写往返一致
    4. 人脸库登记 / 列表 / 删除
    5. 报告与 CSV 导出
    6. 上传视频能跑起来
    7. 前端 dist 是否已构建

用法：
    D:\\yolo_env\\Scripts\\python.exe tools\\integration_check.py --base http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.parse

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST_INDEX = os.path.join(ROOT, 'frontend', 'dist', 'index.html')

PASS, FAIL = 'OK  ', 'FAIL'
results: list = []


def check(name: str, ok: bool, detail: str = '') -> bool:
    results.append((name, ok, detail))
    print(f'  [{PASS if ok else FAIL}] {name:28s} {detail}')
    return ok


def req(method: str, url: str, **kw):
    import urllib.request
    data = kw.get('data')
    headers = kw.get('headers', {})
    if isinstance(data, dict):
        data = json.dumps(data, ensure_ascii=False).encode('utf-8')
        headers = {**headers, 'Content-Type': 'application/json; charset=utf-8'}
    r = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(r, timeout=30) as resp:
        body = resp.read()
        try:
            return resp.status, json.loads(body.decode('utf-8'))
        except Exception:
            return resp.status, body


def _ws_first_message(ws_url: str, timeout: float = 10.0) -> dict:
    """
    不依赖 websocket-client 的最小 WebSocket 客户端。

    ★ 为什么自己写：机器上 pip 走不通代理，装不了 websocket-client，
      而「WS 能不能推帧」是联调里必须验的一项。
      服务端发来的帧是不掩码的，解帧只要几十行。
    """
    import base64
    import socket
    import struct
    from urllib.parse import urlparse

    u = urlparse(ws_url)
    host = u.hostname or '127.0.0.1'
    port = u.port or 80
    path = u.path or '/'
    if u.query:
        path += '?' + u.query

    sock = socket.create_connection((host, port), timeout=timeout)
    try:
        key = base64.b64encode(os.urandom(16)).decode('ascii')
        handshake = (
            f'GET {path} HTTP/1.1\r\n'
            f'Host: {host}:{port}\r\n'
            'Upgrade: websocket\r\n'
            'Connection: Upgrade\r\n'
            f'Sec-WebSocket-Key: {key}\r\n'
            'Sec-WebSocket-Version: 13\r\n\r\n')
        sock.sendall(handshake.encode('ascii'))

        buf = b''
        while b'\r\n\r\n' not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise RuntimeError('握手期间连接被关闭')
            buf += chunk
        head, rest = buf.split(b'\r\n\r\n', 1)
        if b'101' not in head.split(b'\r\n')[0]:
            raise RuntimeError(f'握手失败：{head.splitlines()[0]!r}')

        # ---- 解帧 ----
        while True:
            while len(rest) < 2:
                rest += sock.recv(4096)
            b0, b1 = rest[0], rest[1]
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            ln = b1 & 0x7F
            off = 2
            if ln == 126:
                while len(rest) < 4:
                    rest += sock.recv(4096)
                ln = struct.unpack('>H', rest[2:4])[0]
                off = 4
            elif ln == 127:
                while len(rest) < 10:
                    rest += sock.recv(4096)
                ln = struct.unpack('>Q', rest[2:10])[0]
                off = 10
            mask = b''
            if masked:
                while len(rest) < off + 4:
                    rest += sock.recv(4096)
                mask = rest[off:off + 4]
                off += 4
            while len(rest) < off + ln:
                rest += sock.recv(4096)
            payload = rest[off:off + ln]
            rest = rest[off + ln:]
            if masked:
                payload = bytes(payload[i] ^ mask[i % 4] for i in range(len(payload)))
            if opcode == 0x8:                       # close
                raise RuntimeError('服务端关闭了连接')
            if opcode in (0x1, 0x2):                # text / binary
                return json.loads(payload.decode('utf-8'))
    finally:
        sock.close()


def main() -> int:
    ap = argparse.ArgumentParser(description='慧察前后端联调自测')
    ap.add_argument('--base', default='http://127.0.0.1:8000', help='后端地址')
    ap.add_argument('--skip-upload', action='store_true', help='跳过上传视频测试')
    args = ap.parse_args()
    base = args.base.rstrip('/')

    print('=' * 66)
    print(f'慧察联调自测  →  {base}')
    print('=' * 66)

    # ---------------- 1. 健康检查 ----------------
    print('\n[1] 健康检查与启停')
    try:
        st, h = req('GET', f'{base}/api/health')
        check('GET /api/health', st == 200 and h.get('ok'),
              f'status={st} running={h.get("running")}')
    except Exception as e:
        check('GET /api/health', False, f'连不上：{e!r}')
        print('\n后端没起来，先启动服务再跑本脚本。')
        return 1

    st, r = req('POST', f'{base}/api/start', data={'source': 'mock'})
    check('POST /api/start', st == 200 and r.get('ok'), f'source={r.get("source")}')
    time.sleep(1.5)
    st, h = req('GET', f'{base}/api/health')
    check('开始后有帧产出', h.get('frames', 0) > 0, f'frames={h.get("frames")}')

    # ---------------- 2. WebSocket ----------------
    print('\n[2] WebSocket 推帧')
    try:
        msg = _ws_first_message(base.replace('http', 'ws') + '/ws')
        check('WS /ws 首帧', 'people' in msg,
              f"frame_id={msg.get('frame_id')} present={msg.get('present')}")
    except Exception as e:
        check('WS /ws 首帧', False, f'{e!r}')

    # ---------------- 3. 配置往返 ----------------
    print('\n[3] 配置读写')
    st, c = req('GET', f'{base}/api/config')
    check('GET /api/config', st == 200 and 'gazeGate' in c,
          f"gazeGate={c.get('gazeGate')} attentionGate={c.get('attentionGate')}")
    old = c.get('gazeGate')
    new = 41.25
    st, r = req('POST', f'{base}/api/config', data={'gazeGate': new})
    check('POST /api/config', st == 200 and r.get('ok'),
          f'updated={r.get("updated")}')
    st, c2 = req('GET', f'{base}/api/config')
    check('配置写入生效', abs(float(c2.get('gazeGate')) - new) < 1e-6,
          f'{old} → {c2.get("gazeGate")}')
    req('POST', f'{base}/api/config', data={'gazeGate': old})   # 还原
    st, r = req('POST', f'{base}/api/settings', data={'attentionGate': c.get('attentionGate')})
    check('POST /api/settings（别名）', st == 200 and r.get('ok'), '')

    # ---------------- 4. 人脸库 ----------------
    print('\n[4] 人脸库')
    st, ro = req('GET', f'{base}/api/roster')
    check('GET /api/roster', st == 200 and 'identities' in ro,
          f"身份数={ro.get('stats', {}).get('identities')}")
    enc = [0.0] * 136
    st, r = req('POST', f'{base}/api/roster',
                data={'name': '__联调测试__', 'encodings': [enc]})
    check('POST /api/roster 登记', st == 200 and r.get('ok'),
          f'count={r.get("count")}')
    st, ro = req('GET', f'{base}/api/roster')
    check('登记后能查到',
          any(i['name'] == '__联调测试__' for i in ro.get('identities', [])), '')
    st, r = req('DELETE', f'{base}/api/roster/'
                + urllib.parse.quote('__联调测试__'))
    check('DELETE /api/roster 删除', st == 200 and r.get('ok'), '')

    # ---------------- 5. 报告导出 ----------------
    print('\n[5] 报告与导出')
    st, rep = req('GET', f'{base}/api/report')
    check('GET /api/report', st == 200 and 'session' in rep,
          f"帧数={rep.get('session', {}).get('frames')} "
          f"平均专注度={rep.get('attention', {}).get('avg')}")
    st, body = req('GET', f'{base}/api/report.csv')
    has_bom = body[:3] == b'\xef\xbb\xbf'
    check('GET /api/report.csv', st == 200 and len(body) > 0,
          f'{len(body)} 字节，UTF-8 BOM={has_bom}')
    st, body = req('GET', f'{base}/api/export.csv')
    check('GET /api/export.csv', st == 200 and len(body) > 0,
          f'{len(body)} 字节')

    # ---------------- 6. 上传视频 ----------------
    if not args.skip_upload:
        print('\n[6] 上传视频')
        clip = os.path.join(ROOT, 'data', 'raw_videos', '_selftest',
                            'selftest_clip.mp4')
        if not os.path.exists(clip):
            check('上传视频', False, f'找不到自测视频 {clip}')
        else:
            try:
                import requests
                with open(clip, 'rb') as f:
                    resp = requests.post(f'{base}/api/upload',
                                         files={'file': ('clip.mp4', f, 'video/mp4')},
                                         timeout=120)
                j = resp.json()
                check('POST /api/upload', resp.status_code == 200 and j.get('ok'),
                      f"path={j.get('path')} size={j.get('size')}")
            except ImportError:
                check('POST /api/upload', False, '没装 requests，跳过')
            except Exception as e:
                check('POST /api/upload', False, f'{e!r}')

    # ---------------- 7. 前端产物 ----------------
    print('\n[7] 前端构建产物')
    check('frontend/dist/index.html 存在', os.path.exists(DIST_INDEX),
          DIST_INDEX if os.path.exists(DIST_INDEX) else '未构建：npm run build')

    # ---------------- 汇总 ----------------
    print('\n' + '=' * 66)
    bad = [n for n, ok, _ in results if not ok]
    print(f'共 {len(results)} 项，通过 {len(results) - len(bad)} 项，'
          f'失败 {len(bad)} 项')
    if bad:
        for n in bad:
            print(f'  ✗ {n}')
    print('=' * 66)
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
