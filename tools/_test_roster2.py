import json, urllib.request, urllib.error
def post_json(path, obj):
    body = json.dumps(obj).encode("utf-8")
    req = urllib.request.Request("http://localhost:8000" + path, data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        return 200, urllib.request.urlopen(req).read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()

print("chinese name:", post_json("/api/roster", {"name": "测试同学", "encodings": [[0.01]*128]}))

# multipart 人脸照片（后端没装 face_recognition -> 期望 501）
import uuid
bnd = "----b" + uuid.uuid4().hex
img = bytes([0xFF,0xD8,0xFF,0xE0]) + b"\x00"*100
parts = []
parts.append(("--" + bnd + "\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\n张三\r\n").encode("utf-8"))
parts.append(("--" + bnd + "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n").encode())
parts.append(img + b"\r\n")
parts.append(("--" + bnd + "--\r\n").encode())
body = b"".join(parts)
req = urllib.request.Request("http://localhost:8000/api/roster", data=body,
    headers={"Content-Type": "multipart/form-data; boundary=" + bnd})
try:
    print("multipart:", 200, urllib.request.urlopen(req).read().decode())
except urllib.error.HTTPError as e:
    print("multipart:", e.code, e.read().decode()[:300])
