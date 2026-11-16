import json, urllib.request
enc = [0.01]*128
body = json.dumps({"name": "ceshi", "encodings": [enc]}).encode("utf-8")
req = urllib.request.Request("http://localhost:8000/api/roster", data=body,
                             headers={"Content-Type": "application/json"})
try:
    print(urllib.request.urlopen(req).read().decode())
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read().decode())
