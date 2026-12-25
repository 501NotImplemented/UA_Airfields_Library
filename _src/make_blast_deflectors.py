"""Газовідбійники (струменевідхильні щити): сталевий ґратчастий і бетонний похилий, секції 6 і 12 м.

Ґратчастий - за патентом RU164101U1 «Щит струеотклоняющий» (https://patents.google.com/patent/RU164101U1/ru): нахил 60 градусів,
прямі секції з ребрами, 16 рядів вигнутих пластин, дві поздовжні труби, підкіс на 2/3 висоти; пропорції знято з фіг. 1, 2 і 4.
Припущення: висота 3 м, крок ребер 1 м, підкосів 2 м (у патенті розмірів немає).
Обидва типи й нахил від літака підтверджує стаття О. Картишева (https://avia.mstuca.ru/jour/article/view/325), розмірів там немає.
Бетонний - без креслення: плити на трикутних контрфорсах, висота 3 м, нахил 55 градусів, панелі по 3 м. Усе припущення.
Секції стикуються торцями. Лице, на яке б'є струмінь, дивиться на південь (-y): літак стоїть південніше, носом на південь.
Нуль об'єкта - середина передньої кромки. Осі: x схід, y північ, z вгору. Запуск: python make_blast_deflectors.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

from library_paths import object_path, texture_path
from make_earthworks import face
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W, H = 1024, 1024
REGION = {'slab': (0, 0, 1024, 384), 'concrete': (0, 384, 1024, 256), 'steel': (0, 640, 1024, 256), 'dark': (0, 896, 128, 128)}
Z = 3.0                                                                      # висота обох щитів


def textures():
    rng = np.random.default_rng(404); n = lambda h, w, *s: noise(rng, h, w, *s)
    atlas, relief, gloss = np.full((H, W, 3), 90.0), np.zeros((H, W)), np.full((H, W), 22.0)
    mix = lambda a, b, t: a * (1 - t[..., None]) + np.asarray(b, float) * t[..., None]

    def put(name, c, height, gl=22.0): x, y, w, h = REGION[name]; atlas[y:y + h, x:x + w] = c; relief[y:y + h, x:x + w] = height; gloss[y:y + h, x:x + w] = gl
    h, w = 384, 1024; y, x = np.mgrid[0:h, 0:w]                              # лице: 12 x 3.66 м, чотири панелі, кіптява знизу й посередині
    base = np.array((150., 147., 138.)) + (n(h, w, .8) * 4 + n(h, w, 26) * 7 + n(h, w, 50, 3) * 5)[..., None] + np.array((4, -5, 2, -2))[x // 256][..., None]
    soot = np.clip(.42 * np.exp(-((y - 235) / 120) ** 2) * (1 + .35 * n(h, w, 40)) + .06 * n(h, w, 9), 0, .75); c = mix(base, (62, 58, 54), soot)
    c = mix(c, (112, 74, 48), np.clip(n(h, w, 60, 2.5) * .22 - .32, 0, .4)); edge = np.minimum(np.minimum(x % 256, 255 - x % 256), np.abs(y - 192))
    joint = np.clip(2.2 - edge, 0, 1); bolt = (((x % 256 - 24) % 208) ** 2 + ((y % 192) - 22) ** 2 < 14)
    c = mix(mix(c, (58, 56, 52), joint * .8), (96, 66, 48), bolt * .8); put('slab', c, n(h, w, 2) * .15 - joint * 1.5)
    h, w = 256, 1024
    put('concrete', mix(np.array((146., 143., 134.)) + (n(h, w, .8) * 5 + n(h, w, 22) * 8 + n(h, w, 40, 3) * 6)[..., None], (92, 94, 70), np.clip(n(h, w, 18) * .3 - .3, 0, .4)), n(h, w, 2) * .2)
    rust = np.clip(n(h, w, 9) * .30 + n(h, w, 2.5) * .22 - .28, 0, .85)       # сіра емаль, іржа, кіптява
    c = mix(np.array((124., 130., 126.)) + (n(h, w, .8) * 3 + n(h, w, 30) * 7)[..., None], (70, 68, 64), np.clip(n(h, w, 24) * .25 + .12, 0, .5))
    put('steel', mix(c, (118, 72, 46), rust), -rust * .5, 75 - rust * 50); put('dark', (40, 38, 36), 0)
    Image.fromarray(atlas.clip(0, 255).astype(np.uint8)).save(texture_path('blast_deflectors.png'), optimize=True)
    Image.fromarray(normal_map(relief, gloss), 'RGBA').resize((W // 2, H // 2), Image.BOX).save(texture_path('blast_deflectors_NML.png'), optimize=True)


def uv(name, u, v):
    x, y, w, h = REGION[name]; u, v = min(max(u, 0), 1), min(max(v, 0), 1)
    return (x + 1.5 + u * (w - 3)) / W, 1 - (y + h - 1.5 - v * (h - 3)) / H


def tri(a): return abs((a + 1) % 2 - 1)                                       # дзеркальний повтор


def concrete(a, b): return uv('concrete', tri(a / 12), tri(b / 3))


def steel(shift): return lambda t, s: uv('steel', tri(t / 10 + shift), .05 + .9 * tri(s * 2 + shift * 3) * .2 + .7 * tri(shift * 5))


def prism(m, profile, x0, x1, tex, ends=True, skip=()):
    """Видавлює опуклий профіль (y, z) уздовж x; tex(i, x, відстань по ребру, точка) -> uv."""
    mid = np.mean(profile, 0); k = len(profile)
    for i in range(k):
        if i in skip: continue
        (ya, za), (yb, zb) = profile[i], profile[(i + 1) % k]; ny, nz = zb - za, ya - yb
        if ny * (ya - mid[0]) + nz * (za - mid[1]) < 0: ny, nz = -ny, -nz
        L = math.hypot(yb - ya, zb - za)
        face(m, [(x0, ya, za), (x1, ya, za), (x1, yb, zb), (x0, yb, zb)], [tex(i, x0, 0), tex(i, x1, 0), tex(i, x1, L), tex(i, x0, L)], (0, ny, nz))
    if ends:
        for x, f in ((x0, -1), (x1, 1)): face(m, [(x, y, z) for y, z in profile], [concrete(y, z) for y, z in profile], (f, 0, 0))


def concrete_deflector(length, near):
    m = Mesh(); a = math.radians(55); dy = Z / math.tan(a); t = .22 / math.sin(a); L = Z / math.sin(a); h = length / 2
    slab = [(0, 0), (dy, Z), (dy + t, Z), (t, 0)]
    prism(m, slab, -h, h, lambda i, x, s: uv('slab', (x + h) / 12, s / L) if i == 0 else concrete(x, s), skip=(3,))
    back = lambda z: t + z / math.tan(a)
    for x in np.arange(-h + 1.5, h, 3.0):                                    # контрфорс під серединою кожної панелі
        prism(m, [(back(0), 0), (back(2.6), 2.6), (back(2.6) + .25, 2.6), (3.5, .35), (3.5, 0)], x - .14, x + .14, lambda i, x, s: concrete(x + i, s), skip=(0, 4))
    prism(m, [(3.2, 0), (3.2, .2), (3.75, .2), (3.75, 0)], -h, h, lambda i, x, s: concrete(x, s + i), skip=(3,))
    prism(m, [(-.45, 0), (-.40, .12), (.09, .12), (.0, 0)], -h, h, lambda i, x, s: concrete(x, s + 1), skip=(2, 3))
    return m


def lattice_deflector(length, near):
    m = Mesh(); a = math.radians(60); up = np.array((math.cos(a), math.sin(a))); nrm = np.array((-math.sin(a), math.cos(a))); L = Z / math.sin(a); h = length / 2
    at = lambda s, d=0.0: up * s + nrm * d + np.array((.12, .10))            # точка на щиті: s уздовж ребра, d до літака
    for y0, y1 in ((-.15, .45), (.74 * Z - .25, .74 * Z + .35)): prism(m, [(y0, 0), (y0, .10), (y1, .10), (y1, 0)], -h, h, lambda i, x, s: concrete(x, s), skip=(3,))
    rows = 16 if near else 6; hole = .70                                     # пластини з проміжком біля поздовжньої труби
    places = [s for s in np.linspace(.12, L - .22, rows + 1) if abs(s / L - hole) > .5 * L / (rows + 1) / L]
    size = 1 if near else 2.0
    for k, s in enumerate(places):
        c = at(s); q = [c + np.array(p) * size for p in ((-.095, -.030), (-.01, -.015), (.075, .045))]    # задній край вище: струмінь іде вгору
        for j, (p0, p1) in enumerate(zip(q, q[1:])):
            for x0, x1 in ((-h, 0), (0, h)):
                T = [uv('steel', tri(x / 8 + k * .37), .1 * (k % 9) + .05 * (j + e)) for x, e in ((x0, 0), (x1, 0), (x1, 1), (x0, 1))]
                P = [(x0, *p0), (x1, *p0), (x1, *p1), (x0, *p1)]; face(m, P, T, (0, 0, 1)); face(m, P, T, (0, 0, -1))
    n = round(length); ribs = np.linspace(-h + .04, h - .04, n + 1) if near else np.linspace(-h + .04, h - .04, n // 2 + 1)
    for i, x in enumerate(ribs):                                             # ребро: смуга завширшки 0.2 м
        p = [at(0, .10), at(L - .10, .10), at(L, .04), at(L, -.04), at(L - .10, -.10), at(0, -.10)]; tex = lambda q, i=i: uv('steel', tri(np.dot(q, up) / 8 + i * .21), .15 + .6 * (i % 4) / 4 + .3 * (np.dot(q, nrm) + .1))
        for s in (-1, 1): face(m, [(x + s * .03, *q) for q in p], [tex(q) for q in p], (s, 0, 0))
        for p0, p1, f in ((p[0], p[1], nrm), (p[1], p[2], nrm), (p[2], p[3], up), (p[3], p[4], up), (p[4], p[5], -nrm)): face(m, [(x - .03, *p0), (x + .03, *p0), (x + .03, *p1), (x - .03, *p1)], [tex(p0), tex(p0), tex(p1), tex(p1)], (0, *f))
        if i % (2 if near else 1) == 0:                                      # підкіс на опорній плиті
            foot, head = (.74 * Z, .14), at(hole * L * .94, -.08); m.bar((x, *head), (x, *foot), .10, steel(i * .17), .10)
            if near: m.box(max(x - .16, -h), min(x + .16, h), foot[0] - .2, foot[0] + .2, .10, .13, lambda f, q: uv('steel', .2 + q[0] % .5, .5 + q[1] % .3), 'nsewt')
    for s, r in ((hole * L, .055), (L - .07, .045)):                         # поздовжні труби
        c = at(s); k = 8 if near else 4; ring = [(math.cos(t), math.sin(t)) for t in np.linspace(0, 2 * math.pi, k + 1)]
        for (y0, z0), (y1, z1) in zip(ring, ring[1:]):
            face(m, [(-h, c[0] + r * y0, c[1] + r * z0), (h, c[0] + r * y0, c[1] + r * z0), (h, c[0] + r * y1, c[1] + r * z1), (-h, c[0] + r * y1, c[1] + r * z1)],
                 [uv('steel', 0, .4), uv('steel', length / 12, .4), uv('steel', length / 12, .45), uv('steel', 0, .45)], (0, y0 + y1, z0 + z1))
    return m


if __name__ == '__main__':
    textures()
    for kind, make in (('concrete', concrete_deflector), ('lattice', lattice_deflector)):
        for length in (6, 12):
            near, far = make(length, True), make(length, False); name = 'apron/blast_deflector_%s_%dm.obj' % (kind, length)
            lods = [(near, 0, 4000)] if kind == 'concrete' else [(near, 0, 250), (far, 250, 3000)]
            write_obj8(object_path(name), lods, '../../textures/blast_deflectors.png', '../../textures/blast_deflectors_NML.png')
            p = np.array([v for t in near.tris for v, _, _ in t]); print(name, len(near.tris), len(far.tris), 'tris', np.round(np.ptp(p, 0), 2))
