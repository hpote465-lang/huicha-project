import json, socket, time
s = socket.create_connection(("localhost", 8000), timeout=10)
key = "dGhlIHNhbXBsZSBub25jZQ=="
s.send(("GET /ws HTTP/1.1\r\nHost: localhost:8000\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n" % key).encode())
buf = b""
while b"\r\n\r\n" not in buf:
    buf += s.recv(4096)
print(buf.decode(errors="replace").split("\r\n")[0])
data = buf.split(b"\r\n\r\n",1)[1]
for _ in range(3):
    try:
        chunk = s.recv(65536)
    except Exception as e:
        print("recv err", e); break
    if not chunk: break
    # 简单解析：跳过 2 字节帧头，mask 位为 0（服务端不掩码）
    if len(chunk) > 2:
        payload = chunk[2:]
        try:
            d = json.loads(payload.decode("utf-8"))
            print("fps=", d.get("fps"), "frame_id=", d.get("frame_id"), "present=", d.get("present"),
                  "people=", len(d.get("people") or []))
            print("people[0] keys:", list((d.get("people") or [{}])[0].keys()))
        except Exception as e:
            print("parse err", e, payload[:120])
