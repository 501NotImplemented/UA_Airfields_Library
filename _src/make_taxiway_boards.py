"""UA_Airfields_Library: жовтий щит позначення РД ("РД-1", "РД-2", ...) на двох білих кілках (Коломия, фото
2026-11-29_12-37-01, 14-35-01). Щит 0.50 x 0.60 м, низ на 0.45 м, два кілки по краях, верх майже врівень зі щитом (+1 см) (уточнення користувача); напис з обох боків.
Курс об'єкта в WED - напрям руху пілота, що читає щит (лице дивиться назустріч, на -курс).
Запуск: python make_taxiway_boards.py  -> objects/signs/taxiway_<N>_board.obj (N = 1..4) + textures/taxiway_boards.png (1024 x 512)."""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
from xpobj import Mesh, write_obj8

from library_paths import object_path, texture_path
TEX = '../../textures/taxiway_boards.png'
N = 4                                     # РД-1 .. РД-4, по клітинці 256 x 256 у верхньому ряду
W, H, Z0, T = 0.50, 0.60, 0.45, 0.012     # щит: ширина, висота, низ, товщина
PX, PW, PH = W / 2 + 0.02, 0.035, Z0 + H + 0.01   # кілки: x осі, переріз, висота (майже врівень зі щитом, +1 см)

rng = np.random.default_rng(7)
a = np.zeros((512, 1024, 3), np.float32)
font = ImageFont.truetype(r'C:\Windows\Fonts\arialbd.ttf', 120)
for k in range(N):
    x0 = k * 256
    cell = np.array([236, 200, 40], np.float32) + rng.normal(0, 4, (256, 256, 1))
    n = np.asarray(Image.fromarray((rng.random((32, 32)) * 255).astype(np.uint8)).resize((256, 256), Image.BICUBIC), np.float32) / 255 - 0.5
    cell *= (1 + 0.10 * n)[..., None]                                     # вицвіла фарба / тканина
    im = Image.fromarray(cell.clip(0, 255).astype(np.uint8)); g = ImageDraw.Draw(im)
    txt = 'РД-%d' % (k + 1)
    bb = g.textbbox((0, 0), txt, font=font); tw, th = bb[2] - bb[0], bb[3] - bb[1]
    s = min(200 / tw, 1.0)
    f2 = ImageFont.truetype(r'C:\Windows\Fonts\arialbd.ttf', int(120 * s))
    bb = g.textbbox((0, 0), txt, font=f2); tw, th = bb[2] - bb[0], bb[3] - bb[1]
    g.text(((213 - tw) / 2 - bb[0], (256 - th) / 2 - bb[1]), txt, font=f2, fill=(24, 22, 20))
    im = im.filter(ImageFilter.GaussianBlur(0.6))                          # мальований від руки, не друк
    a[:256, x0:x0 + 256] = np.asarray(im, np.float32)
a[256:, :256] = (238, 238, 232)                                             # білий кілок
a[256:, 256:512] = (200, 168, 34)                                           # торці щита
a[256:, 512:] = 90
def nz(w, h, s, seed):                                                     # плавний шум -1..1, s - розмір плями (x, y)
    r = np.random.default_rng(seed); q = r.normal(size=(max(int(h / s[1]), 2), max(int(w / s[0]), 2))).astype(np.float32); q = np.asarray(Image.fromarray(q).resize((w, h), Image.BICUBIC)); return q / (q.std() + 1e-6)


# знос: вицвітання й патьоки згори, бруд від бризок знизу, сколи до ґрунту по краях, іржа з кріплень
for k in range(N):
    c = a[:256, k * 256:k * 256 + 256]; yy, xx = np.mgrid[0:256, 0:256] / 256.; big, mid, fine = nz(256, 256, (70, 70), 40 + k), nz(256, 256, (16, 16), 50 + k), nz(256, 256, (3, 3), 60 + k); run = nz(256, 256, (5, 120), 70 + k); edge = np.clip(1 - np.minimum(np.minimum(xx, .832 - xx), np.minimum(yy, 1 - yy)) / .05, 0, 1)
    c *= (1 + .05 * big + .03 * mid)[..., None]
    for m, col in ((np.clip(run - .6, 0, 1) * .22, (120, 104, 66)), (np.clip((yy - .72) * 1.3 + .10 * mid, 0, .42), (118, 104, 82)), (np.clip(fine + .5 * mid - 2.5 + 1.5 * edge, 0, 1) * .85, (118, 96, 74)), (np.clip(1 - np.hypot((np.minimum(xx, .832 - xx) - .035) * 9, np.maximum(np.minimum(yy, 1 - yy) - .08, 0) * 6 + .02), 0, 1) * np.clip(.35 + .3 * run, 0, .7), (112, 62, 32))): c += (np.array(col, np.float32) - c) * m[..., None]
for x0, col in ((0, (128, 116, 96)), (256, (110, 74, 40))):
    c = a[256:, x0:x0 + 256]; m = np.clip(nz(256, 256, (10, 40), 80 + x0) * .16 + nz(256, 256, (3, 3), 81 + x0) * .06 + .10, 0, .55)[..., None]; c += (np.array(col, np.float32) - c) * m
img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
img.save(texture_path(os.path.basename(TEX)))

uv = lambda px, py: (px / 1024.0, 1.0 - py / 512.0)
for k in range(N):
    m = Mesh()
    x0 = k * 256
    fu = lambda x, z, mirror=False: uv(x0 + ((W / 2 - x) if mirror else (x + W / 2)) / W * 213, 256 - (z - Z0) / H * 256)
    y = T / 2
    # лице на -Y (до пілота, що їде за курсом), читається зліва направо
    p = [(-W / 2, -y, Z0), (W / 2, -y, Z0), (W / 2, -y, Z0 + H), (-W / 2, -y, Z0 + H)]
    m.quad(*p, *[fu(q[0], q[2]) for q in p])
    # тил на +Y - теж читається (дзеркальні U)
    p = [(W / 2, y, Z0), (-W / 2, y, Z0), (-W / 2, y, Z0 + H), (W / 2, y, Z0 + H)]
    m.quad(*p, *[fu(q[0], q[2], True) for q in p])
    m.box(-W / 2, W / 2, -y, y, Z0, Z0 + H, lambda f, q: uv(262 + (q[0] + W / 2) / W * 240, 506 - (q[2] - Z0) / H * 244), faces='ewtb')
    for px in (-PX, PX):                                                    # два кілки по краях щита
        m.box(px - PW / 2, px + PW / 2, -PW / 2, PW / 2, 0.0, PH, lambda f, q, c=px: uv(60 + 90 * (c > 0) + (q[0] - c + q[1]) * 1200, 506 - q[2] / PH * 244), faces='nsewt')
    nv, nt = write_obj8(object_path('signs/taxiway_%d_board.obj' % (k + 1)), [(m, 0, 1500)], TEX)
    print('taxiway_%d_board.obj' % (k + 1), nv, nt)
