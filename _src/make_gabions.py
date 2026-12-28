"""Габіони: зварні сітчасті кошики з каменем (В10, маскування й захисні стінки на аеродромі).

Типові розміри кошиків 2 x 1 x 1 м і 1 x 1 x 1 м, зварна сітка 100 x 100 мм з дроту 4 мм, ребра скріплені спіралями, всередині поперечні стяжки
(каталоги виробників габіонів; загальний вигляд за фото стінок з кошиків). Камінь 100-250 мм, суміш граніту й вапняку - припущення, як і кольори.
Зблизька сітка - окрема оболонка з прозорістю (GLOBAL_no_blend), камінь утоплений на 2 см; здалеку сітку намальовано на камені.
Нуль - центр основи, довга сторона вздовж x. Осі: x схід, y північ, z вгору. Запуск: python make_gabions.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

from asset_kit import stretch
from library_paths import object_path, texture_path
from make_earthworks import face
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W, H = 2048, 1536
PPM = 512                                                                    # пікселів на метр
REGION = {'stone': (0, 0, 2048, 512), 'wire': (0, 512, 1024, 512), 'stone_w': (0, 1024, 1024, 512), 'metal': (1024, 512, 64, 64), 'dark': (1088, 512, 64, 64)}
MESH, WIRE = .1, .004


def stones(rng, h, w):
    """Камінь за Ворлі: відстань до найближчого й другого центру; щілини між каменями темні, кожен камінь опуклий і свого кольору."""
    n = lambda *s: noise(rng, h, w, *s)
    pts = []
    for gy in range(int(h / 58) + 2):                                       # центри каменів сіткою з розкидом, щоб не злипались
        for gx in range(int(w / 58) + 2):
            pts.append((gx * 58 + rng.uniform(-23, 23), gy * 58 + rng.uniform(-23, 23)))
    P = np.array(pts, np.float32); sz = rng.uniform(.75, 1.3, len(P)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx += n(28) * 10 + n(7) * 2.5; yy += n(28) * 10 + n(7) * 2.5                 # нерівні обриси
    F1 = np.full((h, w), 1e9, np.float32); F2 = F1.copy(); ID = np.zeros((h, w), np.int32)
    for i, (px, py) in enumerate(P):
        x0, x1, y0, y1 = int(max(px - 160, 0)), int(min(px + 160, w)), int(max(py - 160, 0)), int(min(py + 160, h))
        if x0 >= x1 or y0 >= y1: continue
        d = np.hypot(xx[y0:y1, x0:x1] - px, (yy[y0:y1, x0:x1] - py) * 1.25) / sz[i]
        f1, f2, ids = F1[y0:y1, x0:x1], F2[y0:y1, x0:x1], ID[y0:y1, x0:x1]
        closer = d < f1
        f2[:] = np.where(closer, f1, np.minimum(f2, d)); ids[:] = np.where(closer, i, ids); f1[:] = np.where(closer, d, f1)
    gap = F2 - F1
    pal = np.array([(150, 148, 141), (128, 125, 118), (168, 158, 138), (112, 110, 106), (140, 128, 112), (158, 156, 150), (98, 96, 92)], float)
    base = pal[rng.integers(0, len(pal), len(P))] * rng.uniform(.88, 1.1, (len(P), 1))
    c = base[ID] + (n(1.2) * 7 + n(25) * 4)[..., None]
    speck = np.clip(n(.4) - 1.6, 0, 1); c = c * (1 - .25 * speck[..., None])
    dome = np.clip(1 - (F1 / 33) ** 2, 0, 1) ** .5
    ao = np.clip(gap / 10, 0, 1)
    lit = np.clip(1 + (np.roll(dome, 3, 0) - np.roll(dome, -3, 0)) * 1.4, .6, 1.25)               # світло згори: верх каменя світліший
    c = c * (.5 + .5 * ao)[..., None] * (.82 + .2 * dome)[..., None] * lit[..., None]
    deep = np.clip(1 - gap / 4, 0, 1); c = c * (1 - deep[..., None]) + np.array((34., 32., 30.)) * deep[..., None]
    moss = np.clip(n(6) * .4 + n(1.5) * .2 - .45, 0, .45) * ao; c = c * (1 - moss[..., None]) + np.array((84., 94., 64.)) * moss[..., None]
    rel = dome * 1.6 * ao - deep * 1.2 + n(.6) * .15
    return c, rel


def grid(h, w, phase=0):
    """Маска дроту: квадратна сітка MESH з дроту WIRE (у пікселях), з легким прогином."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); step = MESH * PPM; half = max(WIRE * PPM / 2 + .6, 1.6)
    xx = xx + np.sin(yy / 90 + phase) * 1.2; yy = yy + np.sin(xx / 110 + phase) * 1.0
    dx = np.abs((xx + step / 2) % step - step / 2); dy = np.abs((yy + step / 2) % step - step / 2)
    return np.clip(half + .5 - np.minimum(dx, dy), 0, 1)


def textures():
    rng = np.random.default_rng(1031); atlas = np.full((H, W, 4), 0.0); relief = np.zeros((H, W)); gloss = np.full((H, W), 25.0)
    atlas[..., 3] = 255

    def put(k, c, r=0, g=25.0, a=None):
        x, y, w, h = REGION[k]; atlas[y:y + h, x:x + w, :3] = c; relief[y:y + h, x:x + w] = r; gloss[y:y + h, x:x + w] = g
        if a is not None: atlas[y:y + h, x:x + w, 3] = a
    c, r = stones(rng, 512, 2048); put('stone', c, r, 22)
    zinc = lambda h, w: np.array((132., 135., 133.)) + (noise(rng, h, w, 2) * 8)[..., None] - (np.clip(noise(rng, h, w, 7) - 1.2, 0, 1) * 60)[..., None] * np.array((.2, .6, .9))
    g = grid(512, 1024); put('wire', zinc(512, 1024) * (.75 + .25 * g)[..., None], g * 1.2, 120, np.where(g > .35, 255, 0))
    cw, rw = c[:, :1024].copy(), r[:, :1024].copy(); g2 = grid(512, 1024, .7)
    sh = np.roll(np.roll(g2, 2, 0), 2, 1) * .45                             # тінь дроту на камені
    cw = cw * (1 - sh[..., None]); cw = cw * (1 - g2[..., None]) + zinc(512, 1024) * g2[..., None]
    put('stone_w', cw, rw * (1 - g2) + g2, 30); put('metal', zinc(64, 64), 0, 120); put('dark', (40, 38, 34))
    stretch(Image.fromarray(atlas.clip(0, 255).astype(np.uint8), 'RGBA')).save(texture_path('gabions.png'), optimize=True)
    stretch(Image.fromarray(normal_map(relief, gloss), 'RGBA').resize((W // 2, H // 2), Image.BOX)).save(texture_path('gabions_NML.png'), optimize=True)


def uv(k, u, v):
    x, y, w, h = REGION[k]; u, v = min(max(u, 0), 1), min(max(v, 0), 1)
    return (x + 1.5 + u * (w - 3)) / W, 1 - (y + h - 1.5 - v * (h - 3)) / H


def box_faces(m, x0, x1, y0, y1, z0, z1, k, span, off, faces='nsewt'):
    """Грані бруса з текстурою k; span - скільки метрів займає регіон по u, off - зсув по u (0..1) для різноманіття."""
    U = lambda a: off + a / span; V = lambda b: b
    F = {'s': ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0), lambda p: (p[0] - x0, p[2] - z0)),
         'n': ([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], (0, 1, 0), lambda p: (x1 - p[0], p[2] - z0)),
         'e': ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0), lambda p: (p[1] - y0, p[2] - z0)),
         'w': ([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], (-1, 0, 0), lambda p: (y1 - p[1], p[2] - z0)),
         't': ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1), lambda p: (p[0] - x0, p[1] - y0))}
    for f in faces:
        P, nrm, st = F[f]; face(m, P, [uv(k, U(st(p)[0]), V(st(p)[1])) for p in P], nrm)


def basket(m, x0, y0, z0, L, D, Hh, near, seed, top=True, sides='nsew'):
    """Кошик L x D x Hh з кутом (x0, y0, z0)."""
    r = np.random.default_rng(seed); off = r.uniform(0, 1 - L / 4 - .01)
    x1, y1, z1 = x0 + L, y0 + D, z0 + Hh; faces = sides + ('t' if top else '')
    if not near:
        for f in faces: box_faces(m, x0, x1, y0, y1, z0, z1, 'stone_w', 2.0, r.uniform(0, 1 - L / 2) if L <= 2 else 0, f)
        return
    i = .02                                                                  # камінь утоплений за сіткою
    for f in faces:
        box_faces(m, x0 + i * (f == 'w'), x1 - i * (f == 'e'), y0 + i * (f == 's'), y1 - i * (f == 'n'), z0, z1 - i * (f == 't'), 'stone', 4.0, off + r.uniform(0, .05), f)
    for f in faces: box_faces(m, x0, x1, y0, y1, z0, z1, 'wire', 2.0, r.uniform(0, .02), f)            # оболонка сітки
    mt = uv('metal', .5, .5); w = .009
    E = [((x0, y0, z), (x1, y0, z)) for z in (z0, z1)] + [((x0, y1, z), (x1, y1, z)) for z in (z0, z1)] + [((x, y0, z), (x, y1, z)) for x in (x0, x1) for z in (z0, z1)] + \
        [((x, y, z0), (x, y, z1)) for x in (x0, x1) for y in (y0, y1)]
    for a, b in E: m.bar(a, b, w, mt)                                       # ребра зі спіралями
    for k in range(1, int(round(L / 1.0))):                                 # перегородки кожен метр: дріт по периметру
        x = x0 + k * 1.0
        for a, b in (((x, y0, z1), (x, y1, z1)), ((x, y0, z0 + .005), (x, y0, z1)), ((x, y1, z0 + .005), (x, y1, z1))): m.bar(a, b, w * .8, mt)
    for k in range(int(round(L / .5))):                                      # поперечні стяжки на третині висоти
        if k % 2 == 0: continue
        x = x0 + k * .5
        for z in (z0 + Hh / 3, z0 + 2 * Hh / 3): m.bar((x, y0 + .02, z), (x, y1 - .02, z), .005, mt)


def gabion(L, D, Hh, n_long, tiers, near, seed):
    m = Mesh(); x0 = -L * n_long / 2
    for t in range(tiers):
        for i in range(n_long):
            sides = 's' + 'n' + ('w' if i == 0 else '') + ('e' if i == n_long - 1 else '')
            basket(m, x0 + i * L, -D / 2, t * Hh, L, D, Hh, near, seed + 17 * i + 101 * t, top=(t == tiers - 1), sides=sides)
    return m


if __name__ == '__main__':
    textures()
    objects = [('gabion_2x1x1', (2, 1, 1, 1, 1)), ('gabion_1x1x1', (1, 1, 1, 1, 1)), ('gabion_wall_6x1m', (2, 1, 1, 3, 1)), ('gabion_wall_6x2m', (2, 1, 1, 3, 2))]
    for name, (L, D, Hh, nl, tiers) in objects:
        lods = [(gabion(L, D, Hh, nl, tiers, True, 7 + nl * tiers), 0, 180), (gabion(L, D, Hh, nl, tiers, False, 7 + nl * tiers), 180, 1500)]
        write_obj8(object_path('obstacles/%s.obj' % name), lods, '../../textures/gabions.png', '../../textures/gabions_NML.png', extra_header=('GLOBAL_no_blend\t0.5',))
        p = np.array([v for t in lods[0][0].tris for v, _, _ in t]); print(name, [len(l[0].tris) for l in lods], 'tris', np.round(p.min(0), 3), np.round(p.max(0), 3))
