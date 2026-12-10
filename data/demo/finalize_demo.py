# 用人工选中的样本编号导出真实课堂图 + 标注，生成看板演示回放数据
import io, json, sys, zipfile
from pathlib import Path
from PIL import Image

BASE = Path(r"D:\huicha-project\data\demo")
ZIP = BASE / "SCB_BowTurnHead_20250509.zip"
OUT_IMG = Path(r"D:\huicha-project\.git\ui-design-runs\前端页面优化-20261201-202828-41f3\console\assets\demo")
OUT_IMG.mkdir(parents=True, exist_ok=True)
meta = json.loads((BASE / "_sample" / "sample-meta.json").read_text(encoding="utf-8"))
for m in json.loads((BASE / "_sample2" / "sample-meta.json").read_text(encoding="utf-8")):
    m2 = dict(m); m2['idx'] = m['idx'] + 1000
    meta.append(m2)
meta = {m['idx']: m for m in meta}
selected = [int(x) for x in sys.argv[1:]]
assert selected, "usage: finalize_demo.py <idx...>"

z = zipfile.ZipFile(ZIP)
data, copied = [], []
for i in selected:
    m = meta[i]
    im = Image.open(io.BytesIO(z.read(m['zip_image']))).convert('RGB')
    w0, h0 = im.size
    im.thumbnail((1280, 1280))
    fname = f"scb-{len(data)+1:02d}.jpg"
    im.save(OUT_IMG / fname, quality=86)
    boxes = []
    bow = turn = 0
    if m['zip_label']:
        for line in z.read(m['zip_label']).decode('utf-8', 'ignore').splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            c = int(p[0]); cx, cy, bw, bh = map(float, p[1:5])
            bw = min(max(bw, 0.0), 1.0); bh = min(max(bh, 0.0), 1.0)
            x = max(0.0, cx - bw / 2); y = max(0.0, cy - bh / 2)
            if x + bw > 1: bw = 1 - x
            if y + bh > 1: bh = 1 - y
            if bw <= 0.005 or bh <= 0.005:
                continue
            boxes.append({'c': c, 'x': round(x * 1000, 1), 'y': round(y * 562, 1),
                          'w': round(bw * 1000, 1), 'h': round(bh * 562, 1)})
            if c == 0: bow += 1
            else: turn += 1
    data.append({'file': fname, 'src': m['zip_image'], 'w': w0, 'h': h0,
                 'bow': bow, 'turn': turn, 'boxes': boxes})
    copied.append({'file': fname, 'source_zip_entry': m['zip_image'],
                   'dataset': 'SCB_BowTurnHead_20250509', 'classes': ['BowHead', 'TurnHead'],
                   'bow_head': bow, 'turn_head': turn})
    print(f"{fname} <- {m['zip_image']}  bow={bow} turn={turn}", flush=True)

js = ("// SCB-Dataset 真实课堂回放（Whiffe/SCB-dataset，仅学术非商用）\n"
      "// 坐标已归一化到 viewBox 1000x562；c: 0=低头 1=转头；标注只覆盖这两类行为\n"
      "window.__DEMO_DATA__ = " + json.dumps(data, ensure_ascii=False) + ";\n")
(OUT_IMG / 'demo-data.js').write_text(js, encoding='utf-8')
(BASE / 'manifest.json').write_text(json.dumps({
    'dataset': 'SCB-Dataset / SCB_BowTurnHead_20250509',
    'repo': 'https://github.com/Whiffe/SCB-dataset',
    'license': '学术研究/个人学习/非商用，需引用 arXiv:2304.02488',
    'note': '该包只标注 BowHead/TurnHead 两类行为，人数统计不可由标注推出；专注度数值仍为演示算法输出',
    'images': copied}, ensure_ascii=False, indent=1), encoding='utf-8')
print(f"\nOK {len(data)} images -> {OUT_IMG}")
print("demo-data.js:", (OUT_IMG / 'demo-data.js').stat().st_size, "bytes")
