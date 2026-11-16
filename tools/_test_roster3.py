import urllib.request, urllib.error, uuid, io
# 造一张真 PNG（1x1 白点），用 zlib 手写，标准库足够
import zlib, struct
def chunk(t, d):
    c = t + d
    return struct.pack(">I", len(d)) + c + struct.pack(">I", zlib.crc32(c) & 0xffffffff)
w = h = 8
raw = b"".join(b"\x00" + bytes([200,200,200])*w for _ in range(h))
png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
       + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))

bnd = "----b" + uuid.uuid4().hex
body = b"".join([
  ("--%s\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\n%s\r\n" % (bnd, "张三")).encode("utf-8"),
  ("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n" % bnd).encode(),
  png + b"\r\n",
  ("--%s--\r\n" % bnd).encode()
])
req = urllib.request.Request("http://localhost:8000/api/roster", data=body,
    headers={"Content-Type": "multipart/form-data; boundary=" + bnd})
try:
    print("multipart:", 200, urllib.request.urlopen(req).read().decode())
except urllib.error.HTTPError as e:
    print("multipart:", e.code, e.read().decode()[:400])

# 删除测试身份
for n in ["ceshi", "张三", "测试同学"]:
    r = urllib.request.Request("http://localhost:8000/api/roster/" + urllib.request.quote(n), method="DELETE")
    try:
        print("del", n, urllib.request.urlopen(r).read().decode())
    except urllib.error.HTTPError as e:
        print("del", n, e.code)
