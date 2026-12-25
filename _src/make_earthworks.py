"""Аркові укриття літаків АУ-11, АУ-13 і земляні вали, спільний атлас earthworks.

Укриття. Підлога АУ-13 12.8 x 28 м, АУ-11 10.8 x 20 м (книга «Rote Plätze» за robdebie; 358 м2 і ворота 0.5 м - Defence Express).
Решту розмірів АУ-13 (стіна зі сходинками, стулки, прибудова, газовідвід, обрис насипу) знято з креслення 2А13 у статті
Defence Express, масштаб за шириною підлоги; АУ-11 - те саме, зменшене за шириною арки, без карниза над воротами.
Припущення: висота газовідводу, товщина ґрунту над аркою, кольори воріт (за фото, без номерів).
Вали. Обвалування складу ПММ 1.1 м заввишки, 0.5 м угорі; П-подібні вали стоянок 3 м - типові, не з конкретного поля.
Осі: x схід, y північ, z вгору; в'їзд з півдня (-y), тобто у WED heading об'єкта + 180 = куди виїжджає літак.
Запуск: python make_earthworks.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

from library_paths import object_path, texture_path
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

S, SH, FOLD = 2048, 4096, 17.0                                                         # трава: 17 м на регіон, далі дзеркально
REGION = {'grass': (0, 0, 1024, 1024), 'ribs': (1024, 0, 1024, 1024),
          'gateL': (0, 2048, 1024, 1024), 'gateR': (1024, 2048, 1024, 1024), 'blocks': (0, 3072, 2048, 1024), 'soot': (0, 1024, 512, 512), 'lamp': (512, 1024, 128, 64), 'cable': (640, 1024, 128, 64), 'floor': (1024, 1024, 512, 512), 'concrete': (1536, 1024, 512, 512),
          'steel': (0, 1536, 256, 256), 'black': (256, 1536, 256, 256),
          'plaster': (512, 1088, 512, 448), 'door': (512, 1536, 512, 512), 'portal': (1024, 1536, 1024, 512)}         # три регіони командного пункту, make_command_post.py
rng = np.random.default_rng(213)
atlas, relief, gloss = np.full((SH, S, 3), 60.0), np.zeros((SH, S)), np.full((SH, S), 25.0)


def put(name, colour, height=0.0, gl=25.0):
    x0, y0, w, h = REGION[name]
    atlas[y0:y0 + h, x0:x0 + w] = colour; relief[y0:y0 + h, x0:x0 + w] = height; gloss[y0:y0 + h, x0:x0 + w] = gl


def mix(a, b, t): return a * (1 - t[..., None]) + np.asarray(b, float) * t[..., None]


def textures():
    n = lambda h, w, *s: noise(rng, h, w, *s)
    # трава: зелена з сухими плямами, дрібні пучки
    h, w = 1024, 1024
    tuft = n(h, w, 1.6) * .6 + n(h, w, .8) * .5; dry = np.clip(n(h, w, 70) * .35 + n(h, w, 18) * .25 + .42, 0, 1)
    c = mix(np.full((h, w, 3), (84., 94., 50.)), (134, 124, 78), dry) + tuft[..., None] * np.array((11, 11, 7)) + (n(h, w, 8) * 4)[..., None]
    soil = np.clip(n(h, w, 12) + n(h, w, 4) * .5 - 2.0, 0, .7); put('grass', mix(c, (106, 88, 66), soil), tuft * .8, 12)
    # блоки ФБС 2.4 x 0.6 м, 17 x 8.5 м на регіон
    h, w = 1024, 2048; ppm = w / 17; y, x = np.mgrid[0:h, 0:w]; z = (h - 1 - y) / ppm; row = (z // .6).astype(int)
    u = x / ppm + (row % 2) * 1.2; col = (u // 2.4).astype(int)
    edge = np.minimum(np.minimum(z % .6, .6 - z % .6), np.minimum(u % 2.4, 2.4 - u % 2.4))
    tone = rng.normal(0, 9, (20, 12))[row, col]
    c = np.array((146., 143., 133.)) + (tone + n(h, w, 1) * 4 + n(h, w, 2.5) * 3 + n(h, w, 38) * 7 + n(h, w, 60, 6) * 5)[..., None]
    c = mix(c, (86, 90, 64), np.clip(n(h, w, 30) * .5 + n(h, w, 7) * .3 - .60, 0, .5)); joint = np.clip(1 - edge * ppm / 2.6, 0, 1)
    run = np.clip(n(1, w, 1, 5)[0] * .5 + n(1, w, 1, 26)[0] * .6 - .35, 0, 1)[None] * np.exp(-((z * 1.0) % 2.4) / 1.6 * 0 - (8.5 - z) / 3.4); c = mix(c, (92, 88, 78), np.clip(run * .55, 0, .5))   # потьоки зверху
    chip = np.clip(n(h, w, 4) * .6 + n(h, w, 9) * .5 - 1.25 + joint * .55, 0, .8); c = mix(c, (112, 106, 94), chip); hook = (np.abs(u % 2.4 - .5) < .05) & (np.abs(z % .6 - .56) < .05) | (np.abs(u % 2.4 - 1.9) < .05) & (np.abs(z % .6 - .56) < .05); c = mix(c, (80, 60, 46), hook * .7)
    c = mix(c, (66, 63, 56), joint * .8); put('blocks', c, -joint * 2.0 - chip * 1.2 + n(h, w, 2) * .16, 22)
    # стулка воріт 7.1 x 7.8 м: вицвілий камуфляж, зварені листи з бортами, болти, подряпини, іржа й потьоки від швів
    h = w = 1024; y, x = np.mgrid[0:h, 0:w]; big = noise(rng, h, 2 * w, 150, 120); mid = noise(rng, h, 2 * w, 48)
    for k, name in enumerate(('gateL', 'gateR')):
        b, q = big[:, k * w:(k + 1) * w] + .22 * mid[:, k * w:(k + 1) * w], n(h, w, 3) * .03; soft = lambda lim: np.clip((b + q - lim) / .05 + .5, 0, 1)
        c = mix(np.full((h, w, 3), (128., 122., 84.)), (92, 99, 66), soft(-.35)); c = mix(c, (66, 74, 55), soft(.75)); fade = np.clip(n(h, w, 90) * .4 + n(h, w, 22, 60) * .25 + .25, 0, .6); c = mix(c, (150, 146, 118), fade * .5)
        rows, cols = [1, 205, 410, 615, 820, 1022], [2, 206, 410, 614, 818, 1021]; seam = np.zeros((h, w)); bolt = np.zeros((h, w)); run = np.zeros((h, w))
        for f in rows: seam = np.maximum(seam, np.clip(2.6 - np.abs(y - f), 0, 1))
        for f in cols: seam = np.maximum(seam, np.clip(2.6 - np.abs(x - f), 0, 1))
        for f in rows:
            s = np.clip(n(1, w, 1, 3)[0] * .6 + n(1, w, 1, 16)[0] * .6 - .50, 0, 1.2)[None]; d = (y - f) / h; run += s * np.where(d >= 0, np.exp(-np.clip(d, 0, 1) / (.03 + .10 * s)), 0)
            for e in (-9, 9): bolt = np.maximum(bolt, np.clip(3.2 - np.hypot((x + 12) % 51 - 25, y - f - e), 0, 1))
        for f in cols:
            for e in (-9, 9): bolt = np.maximum(bolt, np.clip(3.2 - np.hypot(x - f - e, (y + 12) % 51 - 25), 0, 1))
        buckle = n(h, w, 60) * .9; spot = np.clip(n(h, w, 9) * .5 + n(h, w, 3) * .4 - 1.25, 0, 1) * 1.3; low = np.clip((y / h - .86) / .14, 0, 1) ** 1.6 * (.55 + .35 * n(h, w, 20)); rust = np.clip(np.clip(run, 0, 1) * .62 + spot + np.clip(low, 0, .8), 0, .92)
        tint = np.array((112., 68., 42.)) + (n(h, w, 2.5) * 11 + n(h, w, 14) * 9)[..., None]; c = c + (n(h, w, 1) * 3 + buckle * 4)[..., None]; c = c * (1 - rust[..., None]) + tint * rust[..., None]
        dirt = np.clip((y / h - .70) / .30, 0, 1) * .35; c = mix(c, (104, 92, 72), dirt * np.clip(.6 + n(h, w, 30) * .4, 0, 1)); c = mix(c, (44, 40, 33), seam * .6); c = mix(c, (74, 66, 52), bolt * .45)
        put(name, c, -seam * 1.6 + bolt * 1.6 + buckle * 1.6, 62 - rust * 42)
    # арка зсередини: гофровані елементи по 1 м, вздовж u 28 м
    rib = (x / w * 28) % 1; shape = np.clip(1 - np.abs(rib - .5) / .16, 0, 1)
    h, w = 1024, 1024; y, x = np.mgrid[0:h, 0:w]; rib = (x / w * 28) % 1; shape = np.clip(1 - np.abs(rib - .5) / .16, 0, 1)
    c = np.array((128., 122., 112.)) + (n(h, w, 1) * 4 + n(h, w, 18) * 8)[..., None]
    c = mix(c, (104, 64, 44), np.clip(n(h, w, 14) * .4 + n(h, w, 60, 4) * .4 + .25, 0, .85)); c *= (.72 + .30 * shape)[..., None]; put('ribs', c, shape * 4, 35)
    h = w = 512
    joint = np.clip(1.6 - np.minimum(np.arange(w) % 128, 128 - np.arange(w) % 128), 0, 1)[None] + np.zeros((h, 1))
    c = np.array((128., 126., 119.)) + (n(h, w, 1) * 4 + n(h, w, 30) * 8)[..., None]
    put('floor', mix(mix(c, (52, 50, 48), np.clip(n(h, w, 22) - 1.1, 0, .6)), (60, 58, 54), joint), -joint, 40)
    put('concrete', np.array((142., 139., 130.)) + (n(h, w, 1) * 5 + n(h, w, 24) * 8 + n(h, w, 40, 4) * 5)[..., None], 0, 22)
    h = w = 256
    put('steel', mix(np.full((h, w, 3), (84., 80., 72.)) + (n(h, w, 1) * 4)[..., None], (112, 64, 40), np.clip(n(h, w, 9) * .5 + .3, 0, .9)), 0, 45)
    put('black', (16, 15, 14), 0, 10)
    h = w = 512; v = np.arange(h)[:, None] / h; c = np.array((112., 108., 100.)) + (n(h, w, 1) * 5 + n(h, w, 24) * 8)[..., None]           # закопчений бетон газовідводу, темніший угорі
    put('soot', mix(c, (24, 22, 20), np.clip(.78 - v * .45 + n(h, w, 30) * .22 + n(h, w, 6) * .06, .1, .93)), n(h, w, 3) * .2, 14)
    h, w = 64, 128; y, x = np.mgrid[0:h, 0:w]; c = np.full((h, w, 3), (112., 116., 112.)); c = mix(c, (206, 204, 190), ((np.abs(x - 64) < 50) & (np.abs(y - 32) < 20)) * 1.0); put('lamp', c + (n(h, w, 2) * 4)[..., None], 0, 120)
    put('cable', np.array((46., 46., 45.)) + (n(h, w, 2) * 5)[..., None], 0, 40)
    command_post(n)
    Image.fromarray(atlas.clip(0, 255).astype(np.uint8)).save(texture_path('earthworks.png'), optimize=True)
    Image.fromarray(normal_map(relief, gloss), 'RGBA').resize((S // 2, SH // 2), Image.BOX).save(texture_path('earthworks_NML.png'), optimize=True)


def command_post(n):
    """портал 12 x 6 м (монолітний бетон зі слідами опалубки), тиньк 5 x 4,4 м з оголеною цеглою, герметичні двері 1 x 2 м"""
    h, w = 512, 1024; y, x = np.mgrid[0:h, 0:w]; z = (h - 1 - y) / 85.3; b = z % .25; plank = np.clip(1 - np.minimum(b, .25 - b) * 85.3 / 1.1, 0, 1); cut = np.clip(1 - np.abs((x / 85.3 + (z // .25 % 2) * 1.1) % 2.2 - 1.1) * 85.3 / 1.0, 0, 1) * .7
    c = np.array((150., 147., 137.)) + (rng.normal(0, 4, (30,))[(z // .25).astype(int)] + n(h, w, 1) * 4 + n(h, w, 3) * 4 + n(h, w, 40) * 9 + n(h, w, 5, 40) * 3)[..., None]
    run = np.clip(n(1, w, 1, 4)[0] * .5 + n(1, w, 1, 20)[0] * .7 - .25, 0, 1)[None]; c = mix(c, (84, 82, 72), np.clip(run * np.exp(-np.abs(4.4 - z) / 1.5) * .8, 0, .65)); c = mix(c, (84, 90, 62), np.clip((n(h, w, 26) * .5 + n(h, w, 7) * .35 - .35) * np.clip(1.5 - z * .9, .12, 1), 0, .6))
    damp = np.clip(1 - z / (.55 + .25 * n(1, w, 1, 50)[0][None]), 0, 1); c = mix(c, (92, 86, 72), damp * .55); chip = np.clip(n(h, w, 5) * .6 + n(h, w, 14) * .6 - 1.75, 0, .8); c = mix(c, (112, 106, 96), chip); c = mix(c, (104, 100, 90), np.clip(plank * .34 + cut * .3, 0, .5)); put('portal', c, -plank * .7 - chip * 1.6 + n(h, w, 2) * .2, 20)
    h, w = 448, 512; y, x = np.mgrid[0:h, 0:w]; z = (h - 1 - y) / 102; q = x / 102; row = (z // .077).astype(int); u = q + (row % 2) * .13; J = np.minimum(np.minimum(z % .077, .077 - z % .077), np.minimum(u % .26, .26 - u % .26)) * 102 < .9
    brick = np.array((146., 78., 56.)) + (rng.normal(0, 13, (70, 24))[row, (u // .26).astype(int)] + n(h, w, 1) * 7)[..., None]; brick[J] = (164, 156, 142)
    c = np.array((196., 193., 182.)) + (n(h, w, 1) * 3 + n(h, w, 30) * 7 + n(h, w, 50, 4) * 5)[..., None]; c = mix(c, (120, 116, 102), np.clip(n(1, w, 1, 6)[0][None] * .5 * np.exp(-(4.4 - z) / 1.6) + np.clip(.7 - z, 0, 1) * .6 + n(h, w, 18) * .12, 0, .7)); gone = np.clip((n(h, w, 16) * .6 + n(h, w, 4) * .25 + np.clip(.45 - z, 0, 1) * 1.1 - 1.05) * 5, 0, 1)
    crack = np.clip(1 - np.abs(n(h, w, 34) + n(h, w, 6) * .12) * 26, 0, 1) * (n(h, w, 60) > .2); c = mix(c, (112, 106, 94), crack * .6); rim = np.clip(gone * (1 - gone) * 4, 0, 1); c = c * (1 - gone[..., None]) + brick * gone[..., None]; c = mix(c, (110, 104, 92), rim * .5); put('plaster', c, (1 - gone) * 2.2 - J * gone * 1.2, 20)
    h = w = 512; y, x = np.mgrid[0:h, 0:w]; u, v = x / w, (h - 1 - y) / h; c = np.array((104., 112., 98.)) + (n(h, w, 1) * 3 + n(h, w, 50) * 6)[..., None]; rim = np.clip(1 - np.abs(np.maximum(np.abs(u - .5) / .46, np.abs(v - .5) / .475) - .93) / .012, 0, 1)
    weld = np.maximum.reduce([np.clip(1 - np.abs(v - k) / .004, 0, 1) for k in (.27, .5, .73)]); edge = np.clip(np.maximum(np.abs(u - .5), np.abs(v - .5)) * 2 - .90, 0, .1) * 7; rust = np.clip(np.clip(n(h, w, 10) * .5 + n(h, w, 3) * .35 - .95 + edge * .9 + rim * .25 + np.clip(.12 - v, 0, 1) * 5, 0, 1) + np.clip(n(1, w, 1, 4)[0][None] - .9, 0, 1) * .35 * (v < .72), 0, .85)
    c = mix(c, (60, 64, 56), np.clip(rim + weld, 0, 1) * .5); c = mix(c, (112, 66, 42), rust); put('door', c, -rim * 1.5 + weld * 1.2 - rust * .5, 55 - rust * 35)


def uv(name, u, v):
    x0, y0, w, h = REGION[name]; u, v = min(max(u, 0), 1), min(max(v, 0), 1)
    return (x0 + 2 + u * (w - 4)) / S, 1 - (y0 + h - 2 - v * (h - 4)) / SH


def fold(a): a = abs(a) / FOLD % 2; return a if a <= 1 else 2 - a


def grass(a, b): return uv('grass', fold(a), fold(b))


def face(m, pts, uvs, facing):
    """Чотирикутник або трикутник лицем у бік facing, хоч би в якому порядку дано точки."""
    p = [np.asarray(q, float) for q in pts]; n = np.cross(p[1] - p[0], p[2] - p[0])
    if np.linalg.norm(n) < 1e-9 and len(p) == 4: n = np.cross(p[2] - p[0], p[3] - p[0])
    if np.dot(n, facing) < 0: p, uvs = p[::-1], uvs[::-1]
    for i in range(1, len(p) - 1): m.tri(p[0], p[i], p[i + 1], uvs[0], uvs[i], uvs[i + 1])


def surface(m, grid, tex, close=False):
    """Згладжена поверхня grid[ряд][стовпець] лицем угору; tex(i, j, точка) -> uv. close: останній ряд = перший."""
    g = np.asarray(grid, float); nr = np.zeros_like(g)
    for i in range(g.shape[0] - 1):
        for j in range(g.shape[1] - 1):
            n = np.cross(g[i + 1, j + 1] - g[i, j], g[i + 1, j] - g[i, j + 1]); n = -n if n[2] < 0 else n
            for a, b in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)): nr[a, b] += n
    if close: nr[0] = nr[-1] = nr[0] + nr[-1]
    nr /= np.maximum(np.linalg.norm(nr, axis=2, keepdims=True), 1e-9)
    for i in range(g.shape[0] - 1):
        for j in range(g.shape[1] - 1):
            q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                n = np.cross(g[t[1]] - g[t[0]], g[t[2]] - g[t[0]])
                if np.linalg.norm(n) < 1e-7: continue
                if np.dot(n, nr[t[0]] + nr[t[1]] + nr[t[2]]) < 0: t = t[::-1]
                m.tris.append(tuple((g[a], nr[a], tex(a[0], a[1], g[a])) for a in t))


def box(m, x0, x1, y0, y1, z0, z1, name='concrete', size=8.0, faces='nsewt'):
    def tex(f, p):
        a, b = {'n': (p[0], p[2]), 's': (p[0], p[2]), 'e': (p[1], p[2]), 'w': (p[1], p[2])}.get(f, (p[0], p[1]))
        tri = lambda q: abs((q / size) % 2 - 1)
        return uv(name, tri(a), tri(b))
    m.box(x0, x1, y0, y1, z0, z1, tex, faces)


BLOCK = lambda a, z: uv('blocks', abs(a) / 17, z / 8.5)
GATE = [(1.6, 7.7), (5.2, 5.9), (6.65, 3.85), (7.0, 0.08)]                  # обрис стулки від осі, за кресленням


def soil(grid, ay, b, k, gap=.75):
    """Насип ближнього рівня: грубу сітку згущено до gap м і згладжено за прибудовою, тож на схилах немає зламів, а підошва рівна."""
    g = np.array(grid, float); y = g[:, 0, 1]; ys = np.r_[np.linspace(y[0], ay, 9)[:-1], np.linspace(ay, y[-1], int((y[-1] - ay) / gap))]   # рівний крок, інакше згладжування лишає складки
    g = np.array([[[np.interp(v, y, g[:, j, c]) for c in (0, 2)] for j in range(g.shape[1])] for v in ys]); t = np.linspace(0, 1, int(33 * k / gap)) * (g.shape[1] - 1); i = np.minimum(t.astype(int), g.shape[1] - 2); f = (t - i)[None, :, None]
    g = g[:, i] * (1 - f) + g[:, i + 1] * f; s = g.copy(); q = np.clip((ys - ay - .8) / 3.0, 0, 1); q = (q * q * (3 - 2 * q))[:, None, None]
    for _ in range(14):
        for ax in (0, 1):                                                    # крайні ряди лишаються на місці
            z = s.copy(); lo = [slice(None)] * 3; mid, hi = lo.copy(), lo.copy(); lo[ax], mid[ax], hi[ax] = slice(0, -2), slice(1, -1), slice(2, None); z[tuple(mid)] = (s[tuple(lo)] + 2 * s[tuple(mid)] + s[tuple(hi)]) / 4; s = z
    g = g * (1 - q) + s * q; x, z = g[..., 0], g[..., 1]; Y = np.repeat(ys[:, None], x.shape[1], 1)
    z += q[..., 0] * np.clip(z / 2.5, 0, 1) * (.10 * np.sin(.50 * x + 1.1) * np.sin(.40 * Y) + .025 * np.sin(1.1 * x + .8 * Y))
    out = (x > 10.6 * k - .1) & (np.abs(Y - b - 4 * k) < 2 * k + .5 + (x - 10.6 * k) * .9); z[out] = -.3      # перед газовідводом ґрунт вибрано між крилами
    x = x * (1 - .34 * np.clip((Y - b) / (11.7 * k), 0, 1) ** 2.4)          # кути тильного схилу заокруглено
    return np.stack([x, Y, z], 2)


def turf(m, grid, tex):
    """Дерн: tex дає метри; трикутники розрізано по лініях дзеркального повтору, щоб трава на них не змазувалася."""
    w = Mesh(); surface(w, grid, tex); parts = [list(t) for t in w.tris]
    for c in (0, 1):
        out = []
        for P in parts:
            v = [q[2][c] / FOLD for q in P]; cut = math.floor(min(v) + 1e-6) + 1
            if max(v) <= cut + 1e-6: out.append(P); continue
            for s in (-1, 1):
                R = []
                for a, b, d, e in zip(P, P[1:] + P[:1], v, v[1:] + v[:1]):
                    if (d - cut) * s >= 0: R.append(a)
                    if (d - cut) * (e - cut) < -1e-12: f = (cut - d) / (e - d); R.append(tuple(np.asarray(a[i]) * (1 - f) + np.asarray(b[i]) * f for i in range(3)))
                if len(R) > 2: out.append(R)
        parts = out
    for P in parts:
        P = [(p, n / np.linalg.norm(n), grass(*u)) for p, n, u in P]
        for i in range(1, len(P) - 1):
            if np.linalg.norm(np.cross(P[i][0] - P[0][0], P[i + 1][0] - P[0][0])) > 1e-5: m.tris.append((P[0], P[i], P[i + 1]))


def shelter(k, length, gates, cornice, near):
    m = Mesh(); r, t = 6.4 * k, .6; na = 40 if near else 12
    arc = [(r * math.cos(a), r * math.sin(a)) for a in np.linspace(0, math.pi / 2, na // 2 + 1)]
    inner = lambda z: np.interp(z, [p[1] for p in arc], [p[0] for p in arc]) if z < r else 0.0
    step, run, side = .6 * k, .77 * k, 14.7 * k                              # ряд блоків, уступ, край прибудови праворуч
    wl = [(16.8 * k - run * i) for i in range(14)]; wr = [side if i < 7 else min(w, side) for i, w in enumerate(wl)]
    top = 14 * step
    cuts = sorted({round(v, 5) for v in [i * step for i in range(15)] + [p[1] for p in arc]})
    for z0, z1 in zip(cuts, cuts[1:]):                                       # лице стіни з вирізом під арку
        i = min(int((z0 + z1) / 2 / step), 13)
        for s, w in ((-1, wl[i]), (1, wr[i])):
            q = [(s * inner(z0), z0), (s * w, z0), (s * w, z1), (s * inner(z1), z1)]
            face(m, [(x, 0, z) for x, z in q], [BLOCK(x / k, z / k) for x, z in q], (0, -1, 0))
    for i in range(14):
        z0, z1 = i * step, (i + 1) * step
        hole = r if z0 < r else 0.0                                          # тил (видно над насипом), арку не закриває
        for s, w in ((-1, wl[i]), (1, wr[i])):
            if w > hole: face(m, [(s * w, t, z0), (s * hole, t, z0), (s * hole, t, z1), (s * w, t, z1)], [BLOCK(a / k, b / k) for a, b in ((w, z0), (hole, z0), (hole, z1), (w, z1))], (0, 1, 0))
        for s, w in ((-1, wl), (1, wr)):
            nxt = w[i + 1] if i < 13 else 0
            face(m, [(s * w[i], 0, z0), (s * w[i], t, z0), (s * w[i], t, z1), (s * w[i], 0, z1)], [BLOCK(0, z0 / k), BLOCK(.6, z0 / k), BLOCK(.6, z1 / k), BLOCK(0, z1 / k)], (s, 0, 0))
            if w[i] - nxt > 1e-6:
                face(m, [(s * nxt, 0, z1), (s * w[i], 0, z1), (s * w[i], t, z1), (s * nxt, t, z1)], [uv('concrete', 0, 0), uv('concrete', (w[i] - nxt) / 8, 0), uv('concrete', (w[i] - nxt) / 8, .1), uv('concrete', 0, .1)], (0, 0, 1))
    if cornice: box(m, -6.0 * k, 6.0 * k, -.55, t, top, top + .5, faces='nsewtb')
    if near:                                                                 # арка зсередини, підлога, задня стіна
        for (x0, z0), (x1, z1), v0, v1 in [(arc[i], arc[i + 1], i / (len(arc) - 1), (i + 1) / (len(arc) - 1)) for i in range(len(arc) - 1)]:
            for s in (-1, 1):
                pts = [(s * x0, 0, z0), (s * x0, length, z0), (s * x1, length, z1), (s * x1, 0, z1)]; e = length / 28
                tex = [uv('ribs', 0, v0), uv('ribs', e, v0), uv('ribs', e, v1), uv('ribs', 0, v1)]
                for tri in ((0, 1, 2), (0, 2, 3)):
                    ns = [-np.array((pts[a][0], 0, pts[a][2])) / r for a in tri]; p = [np.array(pts[a], float) for a in tri]
                    order = (0, 1, 2) if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), ns[0]) > 0 else (0, 2, 1)
                    m.tris.append(tuple((p[o], ns[o], tex[tri[o]]) for o in order))
        n = 4
        for i in range(n):
            y0, y1 = length * i / n, length * (i + 1) / n
            face(m, [(-r, y0, .03), (r, y0, .03), (r, y1, .03), (-r, y1, .03)], [uv('floor', 0, i % 2), uv('floor', 1, i % 2), uv('floor', 1, 1 - i % 2), uv('floor', 0, 1 - i % 2)], (0, 0, 1))
        gx, gz, gd = 2.1 * k, 3 * k, 3.2; cut = sorted({round(p[1], 5) for p in arc} | {round(gz, 5)})          # задня стіна з прорізом газовідводу
        for z0, z1 in zip(cut, cut[1:]):
            h0 = gx if z1 <= gz + 1e-4 else 0.0; x0, x1 = inner(z0), inner(z1)
            for s in (-1, 1): face(m, [(s * h0, length, z0), (s * x0, length, z0), (s * x1, length, z1), (s * h0, length, z1)], [uv('soot', a / 8, b / 8) for a, b in ((h0, z0), (x0, z0), (x1, z1), (h0, z1))], (0, -1, 0))
        yb = length + gd; q4 = [uv('soot', *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))]
        for s in (-1, 1): face(m, [(s * gx, length, .03), (s * gx, yb, .03), (s * gx, yb, gz), (s * gx, length, gz)], q4, (-s, 0, 0))
        face(m, [(-gx, length, gz), (gx, length, gz), (gx, yb, gz), (-gx, yb, gz)], [uv('soot', *q) for q in ((0, .8), (1, .8), (1, 1), (0, 1))], (0, 0, -1))
        face(m, [(-gx, length, .03), (gx, length, .03), (gx, yb, .03), (-gx, yb, .03)], q4, (0, 0, 1)); face(m, [(-gx, yb, .03), (gx, yb, .03), (gx, yb, gz), (-gx, yb, gz)], [uv('soot', *q) for q in ((0, .7), (1, .7), (1, 1), (0, 1))], (0, -1, 0))
        fr = .16
        for a, b, c, d in ((-gx - fr, -gx, 0, gz + fr), (gx, gx + fr, 0, gz + fr), (-gx, gx, gz, gz + fr)): box(m, a, b, length - .07, length, c, d, 'steel', 2, 'sewtb')      # сталева рама прорізу
        for i in range(1, 8): x = -gx + 2 * gx * i / 8; box(m, x - .03, x + .03, length + .30, length + .36, .03, gz, 'steel', 2, 'sewn')                              # решітка
        for z in (gz / 3, gz * 2 / 3): box(m, -gx, gx, length + .28, length + .32, z - .03, z + .03, 'steel', 2, 'stb')
        for s in (-1, 1):                                                    # світильники й кабель уздовж арки
            zl = 4.2 * k; xl = inner(zl) - .10; nx = -s
            for j in range(int(length // 4)):
                y = 2.2 + j * 4.0; x0, x1 = sorted((s * xl, s * (xl - .16))); box(m, x0, x1, y - .55, y + .55, zl - .10, zl + .10, 'steel', 2, 'nstbew')
                xf = s * (xl - .165); face(m, [(xf, y - .52, zl - .085), (xf, y + .52, zl - .085), (xf, y + .52, zl + .085), (xf, y - .52, zl + .085)], [uv('lamp', *q) for q in ((0, 0), (1, 0), (1, 1), (0, 1))], (nx, 0, 0))
            for zz in (3.7 * k, 3.8 * k): xc = inner(zz) - .02; x0, x1 = sorted((s * xc, s * (xc - .05))); box(m, x0, x1, .3, length - .05, zz - .02, zz + .02, 'cable', 8, 'ewtb')
        for s in (-1, 1): box(m, *sorted((s * (r - .25), s * (r - .02))), .1, length, .03, .33, 'concrete', 8, 'ewst')                                                    # бетонний відбійник уздовж арки
    elif gates != 'closed':
        half = [(x, .05, z) for x, z in arc]
        for a, b in zip(half, half[1:]):
            for s in (-1, 1): face(m, [(0, .05, 0), (s * a[0], .05, a[2]), (s * b[0], .05, b[2])], [uv('black', .5, .5)] * 3, (0, -1, 0))
    # прибудова праворуч: бічна стіна з двома дверима і крило, що тримає насип
    ay, ah = 7.4 * k, 7 * step
    face(m, [(side, t, 0), (side, ay, 0), (side, ay, ah), (side, t, ah)], [BLOCK(0, 0), BLOCK(7.4, 0), BLOCK(7.4, 4.2), BLOCK(0, 4.2)], (1, 0, 0))
    for d in (1.6, 5.0): face(m, [(side + .03, d * k, 0), (side + .03, (d + 1.1) * k, 0), (side + .03, (d + 1.1) * k, 2.1), (side + .03, d * k, 2.1)], [uv('steel', 0, 0), uv('steel', .5, 0), uv('steel', .5, 1), uv('steel', 0, 1)], (1, 0, 0))
    for i in range(5):
        x0, x1 = side + (i * .62 - .02) * k, side + (i + 1) * .62 * k
        box(m, x0, x1, ay - .3, ay + .3, 0, ah - i * step * 1.25, 'blocks', 17)
    # насип: ряди вздовж y, профіль від осі в обидва боки
    H = 7.9 * k; b = length
    rows = [(.3, H, 1, 0), (ay * .5, H, 1, 0), (ay, H, 1, 0), (ay + 2 * k, H, 1, 1)]   # y, висота, ширина, 0 = прибудова / 1 = схил
    rows += [(y, H, 1, 1) for y in (b * .45, *((17.0, b * .75) if b > 20 else (b * .65,)))] + [(b * .85, H, .94, 1), (b, H * .97, .80, 1), (b + 3 * k, H * .74, .72, 1), (b + 6 * k, H * .46, .72, 1), (b + 9 * k, H * .20, .66, 1), (b + 11.7 * k, -.3, .50, 1)]
    left = [(0, 1), (3.2, 1), (6.2, .985), (8.9, .70), (11.6, .44), (14.3, .19), (16.8, None)]
    right = [(0, 1), (3.2, 1), (6.2, .985), (8.9, .70), (11.6, .44), (14.0, .20), (16.4, None)]
    annex = [(0, 1), (3.2, 1), (6.2, .985), (8.6, .75), (11.0, .515), (14.7, .50), (14.7, .50)]
    grid = []
    for y, hh, w, slope in rows:
        line = []
        for s, prof in ((-1, left), (1, right if slope else annex)):
            part = []
            for j, (x, f) in enumerate(prof):
                free = 0 if near or y < ay + .1 or hh < 0 or f is None or j == 0 and s > 0 else (.20 * math.sin(.55 * s * x + 1.1) * math.sin(.42 * y) + .10 * math.sin(1.3 * x + y))
                width = w if s > 0 or y <= b else max(w, .80) * (1 if y < b + 8 * k else .85)
                part.append((s * x * k * (1 if j < 2 else width), y, -.3 if f is None else max(hh * f + free, -.3)))
            line += part[:0:-1] if s < 0 else part
        grid.append(line)
    if near: turf(m, soil(grid, ay, b, k), lambda i, j, p: (.83 * p[0] + .55 * p[1] + 1.3 * math.sin(.21 * p[1]) + 61, .83 * p[1] - .55 * p[0] + 1.1 * math.sin(.27 * p[0] + 1) + 83))
    else: surface(m, grid, lambda i, j, p: grass(p[0], p[1]))
    # вихід газовідводу праворуч ззаду
    y0, y1, xe, hz = b + 2.0 * k, b + 6.0 * k, 10.6 * k, 3.4 * k
    box(m, 3 * k, xe, y0, y1, 0, hz)
    face(m, [(xe + .03, y0 + .4, 0), (xe + .03, y1 - .4, 0), (xe + .03, y1 - .4, hz - .5), (xe + .03, y0 + .4, hz - .5)], [uv('black', .5, .5)] * 4, (1, 0, 0))
    if near:
        for yy, d in ((y0, -1), (y1, 1)):
            a, c = np.array((xe, yy)), np.array((xe + 2.0 * k, yy + d * 1.8 * k))
            for nrm in ((0, 1, 0), (0, -1, 0)):
                off = .15 * nrm[1]
                face(m, [(a[0], a[1] + off, 0), (c[0], c[1] + off, 0), (c[0], c[1] + off, 1.3 * k), (a[0], a[1] + off, hz)], [BLOCK(0, 0), BLOCK(2.7, 0), BLOCK(2.7, 1.3), BLOCK(0, 3.4)], nrm)
            face(m, [(c[0], c[1] - .15, 0), (c[0], c[1] + .15, 0), (c[0], c[1] + .15, 1.3 * k), (c[0], c[1] - .15, 1.3 * k)], [uv('concrete', .1, .1)] * 4, (1, 0, 0))
            face(m, [(a[0], a[1] - .15, hz), (a[0], a[1] + .15, hz), (c[0], c[1] + .15, 1.3 * k), (c[0], c[1] - .15, 1.3 * k)], [uv('concrete', .1, .1)] * 4, (0, 0, 1))
    # ворота
    if gates != 'none':
        shift = {'closed': .02, 'open': 6.7 * k}[gates]; yb, yf = -.18, -.68
        for s in (-1, 1):
            P = [(0, .08)] + [(0, GATE[0][1])] + GATE; P = [(x * k, z * k) for x, z in P]
            X = lambda x: s * (x + shift); leaf = 'gateR' if s > 0 else 'gateL'; T = lambda x, z: uv(leaf, x / k / 7.1 if s > 0 else 1 - x / k / 7.1, z / k / 7.8)
            for y, f in ((yf, (0, -1, 0)), (yb, (0, 1, 0))):
                for a, c in zip(P[1:], P[2:]): face(m, [(X(0), y, P[0][1]), (X(a[0]), y, a[1]), (X(c[0]), y, c[1])], [T(*P[0]), T(*a), T(*c)], f)
            mid = np.mean(P, 0)
            for a, c in zip(P, P[1:] + P[:1]):
                nx, nz = c[1] - a[1], a[0] - c[0]
                if nx * (a[0] - mid[0]) + nz * (a[1] - mid[1]) < 0: nx, nz = -nx, -nz
                face(m, [(X(a[0]), yf, a[1]), (X(a[0]), yb, a[1]), (X(c[0]), yb, c[1]), (X(c[0]), yf, c[1])], [uv('steel', 0, .1), uv('steel', .1, .1), uv('steel', .1, .9), uv('steel', 0, .9)], (s * nx, 0, nz))
            if near:
                xc = 3.6 * k; x0, x1 = sorted((X(xc - .25), X(xc + .25)))     # підкіс і візок
                tri = [(yf, .25), (yf - 1.15, .25), (yf - 1.15, .6), (yf, 2.5 * k)]
                for x, f in ((x0, (-1, 0, 0)), (x1, (1, 0, 0))): face(m, [(x, a, c) for a, c in tri], [T(xc + .1 * a, c) for a, c in tri], f)
                face(m, [(x0, yf - 1.15, .6), (x1, yf - 1.15, .6), (x1, yf, 2.5 * k), (x0, yf, 2.5 * k)], [T(xc - .25, .6), T(xc + .25, .6), T(xc + .25, 2.5), T(xc - .25, 2.5)], (0, -1, .5))
                face(m, [(x0, yf - 1.15, .25), (x1, yf - 1.15, .25), (x1, yf - 1.15, .6), (x0, yf - 1.15, .6)], [T(xc - .25, .25), T(xc + .25, .25), T(xc + .25, .6), T(xc - .25, .6)], (0, -1, 0))
                for xw in (1.0, 3.6, 6.2):                                   # візки: щока й два ролики на рейці
                    box(m, *sorted((X((xw - .42) * k), X((xw + .42) * k))), yf - .10, yf, .20, .50, 'steel', 2)
                    for e in (-.25, .25):
                        cx = X((xw + e) * k); ring = [(cx + .16 * math.cos(q), .22 + .16 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 17)]
                        for (a, b), (c, d) in zip(ring, ring[1:]):
                            face(m, [(cx, yf - .20, .22), (a, yf - .20, b), (c, yf - .20, d)], [uv('steel', .5, .5), uv('steel', .5 + (a - cx) * 2, b), uv('steel', .5 + (c - cx) * 2, d)], (0, -1, 0)); face(m, [(a, yf - .20, b), (a, yf - .10, b), (c, yf - .10, d), (c, yf - .20, d)], [uv('steel', 0, .1), uv('steel', .2, .1), uv('steel', .2, .2), uv('steel', 0, .2)], (a + c - 2 * cx, 0, b + d - .44))
                for zz in (.9, 2.5, 4.1): zz *= k; xe = np.interp(zz, [p[1] for p in GATE[::-1]], [p[0] for p in GATE[::-1]]) * k - .15; box(m, *sorted((X(.12), X(xe))), yf - .06, yf, zz - .06, zz + .06, 'steel', 2, 'sewtb')       # горизонтальні пояси
    if near:
        for y in (-.30, -.56): box(m, -14 * k, 14 * k, y - .04, y + .04, 0, .06, 'steel', 4)
    return m


def bank(path, h, crest, base, closed, near):
    """Земляний вал уздовж ламаної path з заокругленими кутами; відкритий вал сходить на землю з торців."""
    p = np.array(path, float); n = len(p); R = base * .55; line = []
    for i in range(n):
        if not closed and i in (0, n - 1): line.append(p[i]); continue
        a, c = p[i - 1] - p[i], p[(i + 1) % n] - p[i]; a /= np.linalg.norm(a); c /= np.linalg.norm(c)
        for t in np.linspace(0, 1, 5 if near else 3): line.append((1 - t) ** 2 * (p[i] + a * R) + 2 * t * (1 - t) * p[i] + t * t * (p[i] + c * R))
    if closed: line.append(line[0])
    line = np.array(line); gap = 2.5 if near else 12.0; pts = [line[0]]
    for a, c in zip(line, line[1:]):
        m_ = max(1, round(np.linalg.norm(c - a) / gap)); pts += [a + (c - a) * j / m_ for j in range(1, m_ + 1)]
    pts = np.array(pts)
    if not closed:                                                           # торці: додаткові точки схилу
        for end in (0, 1):
            q = pts if end == 0 else pts[::-1]; d = (q[0] - q[1]) / np.linalg.norm(q[0] - q[1])
            q = np.vstack([q[0] + d * (base - crest) / 2, q[0] + d * (base - crest) / 4, q]); pts = q if end == 0 else q[::-1]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    unit = s[-1] / max(1, round(s[-1] / (2 * FOLD))) / 2 if closed else FOLD    # замкнений вал: дзеркальний тайл сходиться
    knots = np.arange(unit, s[-1] - .3, unit); s2 = np.unique(np.round(np.r_[s, knots], 4)); pts = np.stack([np.interp(s2, s, pts[:, 0]), np.interp(s2, s, pts[:, 1])], 1)
    d = np.gradient(pts, axis=0)
    if closed: d[0] = d[-1] = pts[1] - pts[-2]
    d /= np.linalg.norm(d, axis=1, keepdims=True); nr = np.stack([-d[:, 1], d[:, 0]], 1)
    prof = [(-base / 2, -.15), (-(base + crest) / 4, h * .53), (-crest / 2, h), (crest / 2, h), ((base + crest) / 4, h * .53), (base / 2, -.15)]
    if h < 2:                                                                # обвалування ПММ: трапеція 1:1,5 з рівним гребенем, точки біля брівки не дають згладити її в дугу
        k = .10; half = [(-base / 2, -.15), (-(base + crest) / 4, h * .5), (-crest / 2 - 1.5 * k, h - k), (-crest / 2, h), (-crest / 2 + k, h)]; prof = (half + [(-o, z) for o, z in half[::-1]]) if near else half[::2][:2] + [half[3], (-half[3][0], h), *[(-o, z) for o, z in half[::2][:2][::-1]]]
    grid = []; tail = (base - crest) / 2
    for i, (q, nn) in enumerate(zip(pts, nr)):
        f = 1.0 if closed else min(1, min(s2[i], s2[-1] - s2[i]) / tail)
        a = 2 * math.pi * s2[i] / s2[-1]; w_ = round(s2[-1] / 11)
        wob = h * (.035 * math.sin(w_ * a) + .025 * math.sin((2 * w_ + 1) * a + 1))
        grid.append([(*(q + nn * math.copysign(crest / 2 + (abs(o) - crest / 2) * f, o)), z if z < 0 else max(z * f + wob * f, -.15 + .1 * (f > 0))) for o, z in prof])
    m = Mesh(); across = np.r_[0, np.cumsum([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(prof, prof[1:])])]
    surface(m, grid, lambda i, j, p_: grass(s2[i] / unit * FOLD, across[j]), closed)
    return m


def ramp(near):
    """З'їзд через обвалування bund_*: нуль - вісь валу, ззовні (південь) ухил 1:4,2, усередину 1:3,3; плити 3,5 м, узбіччя під дерном"""
    H, WD, B = 1.24, 1.75, .45; key = [(-5.9, -.06), (-5.5, .02), (-.75, H - .04), (-.3, H), (.3, H), (.75, H - .05), (4.6, .02), (5.0, -.06)]; m = Mesh()
    ys = np.unique(np.round(np.r_[[k[0] for k in key], np.linspace(-5.5, 4.6, 11)] if near else [k[0] for k in key[::7]] + [-5.5, -.5, .5, 4.6], 3)); zs = np.interp(ys, [k[0] for k in key], [k[1] for k in key])
    for s in (-1, 1):
        cols = (0, .5, 1) if near else (0, 1); side = lambda z: B + 1.5 * max(z, 0) + .25
        rows = [[(s * (WD - .03 + (B if c else 0) * min(c * 2, 1) + (side(z) - B) * max(c * 2 - 1, 0)), y, z - .03 if c < 1 else -.15) for c in cols] for y, z in zip(ys, zs)]
        if near: surface(m, rows, lambda i, j, p: grass(p[1], math.hypot(p[0], p[2])))
        else: surface(m, rows, lambda i, j, p: grass(p[1], abs(p[0])))
    surface(m, [[(-WD, y, z), (0, y, z + .02), (WD, y, z)] for y, z in zip(ys, zs)], lambda i, j, p: uv('floor', (p[1] + 6) / 12, (p[0] + 1.8) / 7))
    if near:
        for s in (-1, 1):
            for (y0, z0), (y1, z1) in zip(zip(ys, zs), zip(ys[1:], zs[1:])): face(m, [(s * WD, y0, z0), (s * WD, y1, z1), (s * WD, y1, z1 - .08), (s * WD, y0, z0 - .08)], [uv('concrete', t, .5) for t in (.1, .3, .3, .1)], (s, 0, 0))
    return m


def save(name, make, middle, far):
    near, light = make(True), make(False)
    write_obj8(object_path(name + '.obj'), [(near, 0, middle), (light, middle, far)], '../../textures/earthworks.png', '../../textures/earthworks_NML.png')
    pts = np.array([p for t in near.tris for p, _, _ in t]); print(name, len(near.tris), len(light.tris), 'tris', np.round(np.ptp(pts, 0), 1))


if __name__ == '__main__':
    textures()
    for kind, k, length, cornice in (('au11', 10.8 / 12.8, 20.0, False), ('au13', 1.0, 28.0, True)):
        for gates, suffix in (('closed', 'closed'), ('open', 'open'), ('none', 'no_gates')):
            save('earthworks/aircraft_shelter_%s_%s' % (kind, suffix), lambda near: shelter(k, length, gates, cornice, near), 900, 6000)
    u = lambda w, l: [(-w / 2, 0), (-w / 2, l), (w / 2, l), (w / 2, 0)]         # вісь валу; відкритий бік з півдня
    rect = lambda w, l: [(-w / 2, -l / 2), (-w / 2, l / 2), (w / 2, l / 2), (w / 2, -l / 2)]
    B, C = 9.0, 1.0
    save('earthworks/revetment_u_18x20m', lambda near: bank(u(18 + B, 20 + B / 2), 3.0, C, B, False, near), 800, 5000)
    save('earthworks/revetment_u_30x32m', lambda near: bank(u(30 + B, 32 + B / 2), 3.0, C, B, False, near), 800, 5000)
    save('earthworks/earth_bank_straight_20m', lambda near: bank([(-10, 0), (10, 0)], 3.0, C, B, False, near), 800, 4000)
    save('fuel_storage/bund_ramp', ramp, 400, 3000)
    save('fuel_storage/bund_14x12m', lambda near: bank(rect(14 + 3.8, 12 + 3.8), 1.1, .5, 3.8, True, near), 600, 3000)
    save('fuel_storage/bund_18x18m', lambda near: bank(rect(18 + 3.8, 18 + 3.8), 1.1, .5, 3.8, True, near), 600, 3000)
