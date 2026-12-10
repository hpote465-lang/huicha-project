# 从 SCB_BowTurnHead 压缩包抽样，生成联络表供人工筛选真实大学课堂全景图
import io, json, random, sys, zipfile
from pathlib import Path
from PIL import Image, ImageDraw

ZIP = Path(r"D:\huicha-project\data\demo\SCB_BowTurnHead_20250509.zip")
OUT = Path(r"D:\huicha-project\data\demo\_sample2")
OUT.mkdir(parents=True, exist_ok=True)
N = 48

z = zipfile.ZipFile(ZIP)
names = z.namelist()
imgs = [n for n in names if n.lower().endswith(('.jpg', '.jpeg', '.png')) and '/images/' in n]
print("total images:", len(imgs))
print("sample paths:", imgs[:2])

pairs = []
for n in imgs:
    stem = n.rsplit('.', 1)[0]
    lab = stem.replace('/images/', '/labels/') + '.txt'
    pairs.append((n, lab if lab in names else None))

random.Random(23).shuffle(pairs)
pick = pairs[:N]

sheet_cols, thumb = 6, 300
rows = (len(pick) + sheet_cols - 1) // sheet_cols
sheet = Image.new('RGB', (sheet_cols * thumb, rows * (thumb + 22)), (12, 18, 26))
dr = ImageDraw.Draw(sheet)
meta = []
for i, (img_path, lab_path) in enumerate(pick):
    im = Image.open(io.BytesIO(z.read(img_path))).convert('RGB')
    w, h = im.size
    im.thumbnail((thumb, thumb))
    x, y = (i % sheet_cols) * thumb, (i // sheet_cols) * (thumb + 22)
    sheet.paste(im, (x, y))
    counts = {'BowHead': 0, 'TurnHead': 0}
    total = 0
    if lab_path:
        for line in z.read(lab_path).decode('utf-8', 'ignore').splitlines():
            p = line.split()
            if len(p) >= 5:
                total += 1
                counts['BowHead' if p[0] == '0' else 'TurnHead'] += 1
    dr.text((x + 4, y + thumb + 4), f"#{i}  {total}p  B{counts['BowHead']} T{counts['TurnHead']}", fill=(230, 240, 250))
    meta.append({'idx': i, 'zip_image': img_path, 'zip_label': lab_path,
                 'w': w, 'h': h, 'persons': total, **counts})
    print(f"#{i} {img_path} {w}x{h} persons={total} {counts}", flush=True)

sheet.save(OUT / 'contact-sheet.jpg', quality=88)
(OUT / 'sample-meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
print("sheet:", OUT / 'contact-sheet.jpg')
