# -*- coding: utf-8 -*-
"""
把 demo/web 下的三个文件内联打包成单个 preview.html
用途：双击即可打开，无需 Python / Node / 网络，答辩现场断网也能演示
"""
import io, os, re

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'preview.html')


def read(name):
    with io.open(os.path.join(WEB, name), 'r', encoding='utf-8') as f:
        return f.read()


css = read('style.css')
mock = read('mock.js')
app = read('app.js')
html = read('index.html')

# 1) 内联 CSS
html = html.replace('<link rel="stylesheet" href="style.css" />',
                    '<style>\n' + css + '\n</style>')
# 2) 内联 JS
html = html.replace('<script src="mock.js"></script>\n<script src="app.js"></script>',
                    '<script>\n' + mock + '\n' + app + '\n</script>')
# 3) 内联 favicon，消除 404
html = html.replace(
    '<title>',
    '<link rel="icon" href="data:image/svg+xml,'
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
    "%3Ctext y='26' font-size='26'%3E%E2%9C%A6%3C/text%3E%3C/svg%3E\" />\n    <title>")

# 4) 标注这是离线预览版
html = html.replace(
    '<title>慧察 · 课堂行为智能感知平台</title>',
    '<title>慧察 · 课堂行为智能感知平台（离线预览版）</title>')

with io.open(OUT, 'w', encoding='utf-8') as f:
    f.write(html)

print('SAVED:', OUT, '%.1f KB' % (os.path.getsize(OUT) / 1024))
