"""Як-42Д на стоянці в лівреї «Львівських авіаліній»: aircraft/yak42_lviv (білий, знак авіакомпанії на кілі, синій напис LVIV AIRLINES, прапорець України).

Основа: «Yak42» автора manilov.ap, CC BY 4.0, https://sketchfab.com/3d-models/yak42-4c6e519522a74c069c0e7084d063a479
Зміни: прибрано ліврею, реєстрацію й написи джерела (з його текстур лишено тільки лінії швів як рельєф), спрощено, текстури перепечено,
нова ліврея за фото UR-42369 і UR-42403 з Commons (категорія Yakovlev Yak-42 of Lviv Airlines), без реєстрації.
Осі: x праворуч, y ніс, z вгору; центр довжини й розмаху в нулі, колеса на z = 0.
Запуск: 1) python make_yak42.py prep робоча_тека модель.glb   2) blender ... prep_glb.py -- робоча_тека/prep.json
        3) blender ... aircraft_bake.py -- робоча_тека/cfg.json   4) python make_yak42.py paint робоча_тека [тека виводу]"""
import json
import os
import sys

ARGS = sys.argv[1:]; sys.argv = [sys.argv[0]] + ARGS[3 if ARGS[0] == 'prep' else 2:]
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sf_aircraft as A

TURN, SCALE = 228.5, 1.                                                                   # у джерелі літак стоїть навскіс: ніс на -x -y
SKIN = (0, 1, 2, 3, 4, 5, 6, 8, 9, 13)                                                   # текстури обшивки (фюзеляж, кіль, стабілізатор, крило, гондоли, пілони, керма)
GLASS = ('kabina-FACES_0', 'fuzel-FACES_0')


def relief(a, win=False):
    """лінії швів джерела -> рельєф (фарба 1 у кодуванні sf_aircraft); написи, смуги й знаки зникають, бо ширші за шов"""
    L = a.mean(2).astype(np.float32); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)); bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k)
    md = cv2.medianBlur(a.clip(0, 255).astype(np.uint8), 9).astype(np.float32); big = np.zeros(L.shape, bool)       # межі смуг і плям лівреї - не шви
    for ax in (0, 1): big |= np.abs(np.diff(md, axis=ax, prepend=np.take(md, [0], ax))).max(2) > 30
    bh[cv2.dilate(big.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 0
    if win: bh[136:151] = 0; bh[362:379] = 0                                               # обведення синьої смуги джерела
    d = 1 - np.clip(bh / 60, 0, 1) * .45; B = (d * 128)[..., None]; out = np.concatenate([B, B * .1, B], 2)
    if win:                                                                               # бірюзові ілюмінатори джерела стають темним склом
        teal = (a[..., 1] > a[..., 0] + 40) & (a[..., 2] > a[..., 0] + 40); teal = cv2.dilate(teal.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0; out[teal] = (34, 38, 44)
    if win: out[150:192, :162] = (128, 13, 128); out[322:362, :162] = (128, 13, 128)          # напис YAK-42 і прапор джерела
    return out


def prep(work, glb):
    b = open(glb, 'rb').read(); n = int.from_bytes(b[12:16], 'little'); J = json.loads(b[20:20 + n]); fs = A.images(glb, work); src = {}
    for m in J['materials']:
        t = m.get('pbrMetallicRoughness', {}).get('baseColorTexture')
        if t is not None: src[m['name']] = J['textures'][t['index']]['source']
    rep = {}; skin = []
    for name, i in src.items():
        if i in SKIN:
            f = os.path.join(work, 'skin_%d.png' % i)
            if not os.path.exists(f): A.write(relief(A.arr(fs[i]), i == 0), f)
            rep[name] = os.path.abspath(f); skin.append(name)
    other = [m['name'] for m in J['materials'] if m['name'] not in skin and m['name'] not in GLASS]
    print('обшивка', len(skin), 'інше', len(other))
    A.config(work, glb, rep, [], turn=TURN, scale=SCALE, glass=[[g, 60] for g in GLASS], far=7500, cage=.03, ray=.08,
             parts=[['skin', skin, 24000, 1], ['misc', other, 9000, .45]])


WIN = tuple(v / 50 - 19 for v in (692, 731, 769, 810, 850, 890, 930, 970, 1011, 1051, 1092, 1131, 1171, 1211, 1291, 1330, 1370, 1410, 1451, 1490))      # осі ілюмінаторів джерела, висота 4.14
BLUE = (16, 24, 118)
MARK = ([(212, 180), (285, 138), (350, 122), (800, 388), (290, 685), (200, 690), (170, 742), (42, 575), (35, 520), (58, 400), (80, 320), (245, 235), (175, 490), (200, 520), (500, 330), (370, 230), (275, 190)],
        [(170, 742), (205, 712), (290, 706), (430, 676), (560, 620), (700, 545), (765, 510), (700, 660), (620, 810), (540, 910), (455, 960), (540, 850), (595, 700), (600, 655), (480, 705), (340, 757), (212, 775)])      # знак із фото кіля UR-42369


def logo(px=1000):
    im = Image.new('RGBA', (px, px)); d = ImageDraw.Draw(im); c = px / 2
    for r, col in ((.5, (20, 78, 150)), (.482, (240, 241, 238)), (.462, (242, 166, 4))): d.ellipse([c - r * px, c - r * px, c + r * px, c + r * px], fill=col + (255,))
    for q in MARK: d.polygon([(c + (x - 400) / 1000 * px * .95, c + (y - 540) / 1400 * px * .95) for x, y in q], fill=(16, 92, 178, 255))
    return im


def text(s, font, col, wide=1., px=300):
    f = ImageFont.truetype('C:/Windows/Fonts/' + font, px); b = f.getbbox(s); im = Image.new('RGBA', (b[2] - b[0] + 20, b[3] - b[1] + 20), col + (0,)); ImageDraw.Draw(im).text((10 - b[0], 10 - b[1]), s, font=f, fill=col + (255,)); return im.resize((int(im.width * wide), im.height))


def inside(p, u, v):
    """опуклий многокутник p (за годинниковою стрілкою в осях u, v)"""
    m = np.ones(u.shape, bool)
    for (a, b), (c, d) in zip(p, p[1:] + p[:1]): m &= (c - a) * (v - b) - (d - b) * (u - a) <= 0
    return m


def paint(work):
    B = A.Baked(work); y, h, ax = B.y, B.z, B.ax; s = B.skin
    old = s & (y > -14.9) & (y < -11.9) & (h > 6.5) & (h < 8.6) & (ax < .6); B.d = np.clip(B.d / np.median(B.d[s]), .4, 1.6); B.d[s] = 1 - (1 - np.minimum(B.d[s], 1)) * .42; B.d[old] = np.maximum(B.d[old], .99)                          # залишки знака джерела на кілі
    navy = B.cover & ~s & (B.base[..., 2] > 55) & (B.base[..., 0] < 62) & (B.base[..., 2] > B.base[..., 0] * 1.4) & (h > 3); s |= navy; B.up |= navy; B.d[navy] = 1       # синя фарба джерела на пілонах
    ring = np.min([np.hypot(y - c, h - 4.14) for c in WIN], 0); peep = np.min([np.hypot(y - c, h - 4.16) for c in (12.66, 6.13)], 0); side0 = B.cover & (ax > 1.2) & (ax < 2.05) & (np.abs(B.nx) > .6) & (y > -6) & (y < 13.2)
    raw = side0 & ~s & (np.abs(h - 4.14) < .3); s |= raw; B.up |= raw; near = side0 & (ring < .32); B.d[raw | near] = 1; pane = side0 & (ring < .165); peep = side0 & (peep < .085)          # ілюмінатори джерела мали 4 px: намальовано наново
    top = s & (h > 9.0) & (ax > .45); nac = s & (ax > 1.95) & (h > 3.15) & (h < 5.6) & (y < -4) & (y > -9.2); wing = s & (ax > 1.7) & (h < 3.15) & (y > -8.5) & (y < 5.5) & ~nac & ((ax > 2.05) | (np.abs(B.nz) > .8))
    fin = s & (ax < .75) & (h > 5.6) & (y < -9) & ~top; fus = s & ~top & ~nac & ~wing & ~fin; side = fus & (np.abs(B.nx) > .25)
    t = np.broadcast_to(np.array((236, 237, 235), np.float32), B.base.shape).copy(); metal = np.zeros(s.shape, bool)
    t[wing] = (168, 172, 175); t[wing & (B.nz < -.3)] = (196, 198, 199); t[top] = (174, 178, 181)
    def steel(m, c): t[m] = c; metal[m] = True
    steel((wing | top) & (B.ny > .5), (168, 171, 174)); steel(fin & (B.ny > .35) & (h > 6.6) & (h < 9.3) & (y < -10.4), (150, 153, 156))
    steel(nac & (y < -6.95), (86, 82, 78)); steel(nac & (y > -4.62), (176, 178, 180)); steel(s & (y < -12.75) & (h < 4.5) & (h > 3.1), (86, 82, 78)); steel(s & (ax < 1.2) & (h > 5.4) & (y > -4.95) & (B.ny > .4), (176, 178, 180))
    q = inside([(-12.55, 6.72), (-10.62, 7.0), (-10.5, 6.6), (-12.2, 6.25)], y, h); steel(fin & (np.abs(B.nx) > .3) & q, (64, 66, 70))
    for cx, cz, y0 in ((0, 6.35, -8), (3.07, 3.98, -7)):                                   # бронзове нутро повітрозабірників
        dx, dz = ax - cx, h - cz; steel(s & (y > y0) & (y < -4.45) & (np.hypot(dx, dz) < 1.0) & (dx * B.nx * np.sign(B.x) + dz * B.nz < -.3 * np.hypot(dx, dz)) & (h > (5.4 if not cx else 3)), (132, 104, 66))
    t[(wing & (ax > 16.72)) | (top & (ax > 4.95))] = (196, 34, 28); t[fus & (h < 2.1) & (B.nz < -.5)] = (206, 208, 206)
    B.rivets(side, y, [v + d for v in np.arange(-13, 16, 1.0) for d in (-.03, .03)], np.arctan2(B.x, h - 3.5) * 1.9, .08, .006, .22)
    B.seam(side0, np.abs(ring - .20), .008, .6)
    for cy, cz, hw, hh in ((12.64, 3.86, .42, .74), (6.14, 3.86, .40, .72), (2.02, 4.02, .28, .47)): q = np.hypot(np.maximum(np.abs(y - cy) - hw + .1, 0), np.maximum(np.abs(h - cz) - hh + .1, 0)) - .1; B.seam(side0 & (np.minimum(hw - np.abs(y - cy), hh - np.abs(h - cz)) < .15), np.abs(q), .010, .9)
    A.save_nml(B, 'yak42', 150, steel=metal | (B.cover & ~s & (B.mr[..., 0] > 128)))
    rgb = B.skin_rgb(t, .8, .03); up = fus | navy; F = Image.FLIP_LEFT_RIGHT
    pale = B.cover & ~s & (rgb[..., 2] > rgb[..., 0] + 14) & (rgb.mean(2) > 90); rgb[pale] = rgb[pale].mean(1, keepdims=True) * (.98, .99, 1.)      # блакитні стійки джерела - сірі
    rgb[pane] = (38, 44, 56); rgb[peep] = (38, 44, 56)
    n = [A.side_decal(B, rgb, text('LVIV AIRLINES', 'arialbi.ttf', BLUE, 1.32).transpose(F), 6.1, 4.80, .47, up), A.side_decal(B, rgb, A.flag(), 11.66, 4.63, .40, up),
         A.side_decal(B, rgb, text('YAK-42D', 'arial.ttf', (24, 30, 84), 1.15).transpose(F), 14.25, 3.38, .20, up), A.side_decal(B, rgb, logo().transpose(F), -13.55, 7.65, 2.05, fin)]
    print('знаки, px', n); A.save(B, 'yak42_lviv', rgb, 4096, .35)
    z = A.level(dict(np.load(os.path.join(work, 'bake', 'mesh.npz'))), 8.); A.mesh_out(z, B.N, [('yak42_lviv',) * 2], 'yak42_NML', 400, 5500)


if __name__ == '__main__':
    if ARGS[0] == 'prep': prep(*ARGS[1:3])
    else: paint(ARGS[1])
