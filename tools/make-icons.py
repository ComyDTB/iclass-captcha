# 從 tools/icon-source.png（設計稿）切出 extension/icons/ 的四種尺寸：
#   python -I tools/make-icons.py [預覽圖路徑]
# 設計稿四周有白底和光暈，這裡找出圓角方塊的範圍、裁成正方形、再套圓角遮罩。
import os, sys
from PIL import Image, ImageDraw

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, '..', 'extension', 'icons')
src = Image.open(os.path.join(here, 'icon-source.png')).convert('RGB')

# 圓角方塊比背景「更藍」：B - R 夠大的點才算
px = src.load()
W, H = src.size
xs, ys = [], []
for y in range(0, H, 2):
    for x in range(0, W, 2):
        r, g, b = px[x, y]
        if b - r > 40:
            xs.append(x); ys.append(y)
x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
side = max(x1 - x0, y1 - y0)
cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
inset = int(side * 0.012)
side -= 2 * inset
box = (cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side)
icon = src.crop(box).convert('RGBA')

S = 1024
icon = icon.resize((S, S), Image.LANCZOS)
mask = Image.new('L', (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle((0, 0, S - 1, S - 1), radius=int(S * 0.23), fill=255)
icon.putalpha(mask)

for n in (16, 32, 48, 128):
    icon.resize((n, n), Image.LANCZOS).save(os.path.join(out, 'icon%d.png' % n))
    print('wrote icon%d.png' % n)
if len(sys.argv) > 1:
    bg = Image.new('RGBA', (256, 256), (40, 40, 40, 255))
    bg.alpha_composite(icon.resize((256, 256), Image.LANCZOS))
    bg.convert('RGB').save(sys.argv[1])
