"""Макет-приманка винищувача з фанери на дерев'яному каркасі (В10): aircraft/decoy_mig21_green, aircraft/decoy_mig21_grey.

Габарити й обриси МіГ-21біс (довжина без ПВД 14.5 м, розмах 7.15 м, висота 4.1 м, стрілоподібність крила 57 градусів), але гранчастий фюзеляж,
плоскі крила з дошки, без шасі: стоїть на дерев'яних стояках там, де в літака колеса. Так робили хибні цілі на аеродромах (фото макетів F-16
на авіабазі Шпангдалем, 1985, Wikimedia Commons, і описи радянських макетів 1970-80-х). Конструкція, фарбування, облуплена фарба, листи фанери
1.22 x 2.44 м - припущення. Без зірок, знаків і номерів.
Осі: x праворуч, y ніс, z вгору; нуль на землі під центром. Запуск: python make_decoy.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

from library_paths import object_path, texture_path
from make_earthworks import face
from tileable import noise, normal_map
from xpobj import Mesh, write_obj8

W, H = 2048, 1024
REGION = {'skin': (0, 0, 2048, 640), 'board': (0, 640, 1024, 384), 'wood': (1024, 640, 512, 192), 'canopy': (1024, 832, 512, 192), 'dark': (1536, 640, 128, 128), 'cone': (1664, 640, 128, 128)}
Y0, Y1, ZC = -7.15, 7.35, 1.62                                             # хвіст, ніс, вісь фюзеляжу
PROF = [(-7.15, .50), (-6.2, .56), (-4.0, .62), (-1.5, .70), (1.0, .72), (3.0, .67), (5.0, .58), (6.6, .48), (7.35, .44)]
SKIN_L, SKIN_P = 14.5, 4.8                                                  # метрів по u і v регіону skin
SIDES = 8


def r_at(y): return float(np.interp(y, [p[0] for p in PROF], [p[1] for p in PROF]))


def uv(k, u, v):
    x, y, w, h = REGION[k]; u, v = min(max(u, 0), 1), min(max(v, 0), 1)
    return (x + 1.5 + u * (w - 3)) / W, 1 - (y + h - 1.5 - v * (h - 3)) / H


def paint(rng, h, w, ppm, scheme, seams_u=(), seams_v=(), wing=False):
    """Фарба по фанері: шви листів, ряди цвяхів, вицвітання, патьоки, облуплені плями з деревом під ними."""
    n = lambda *s: noise(rng, h, w, *s); yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if scheme == 'green':
        base = np.array((86., 98., 66.)); spot = np.array((112., 92., 62.))
        blob = np.clip(n(90, 160) * 1.2 + n(30) * .25 - .35, 0, 1) > .5              # великі коричневі плями
        c = np.where(blob[..., None], spot, base)
    else:
        c = np.full((h, w, 3), (112., 118., 114.))
    c = c * (1 + n(60) * .05 + n(6) * .02)[..., None] + 10                  # вицвіло
    wood = np.array((168., 140., 102.)) * (1 + n(2, 30) * .08)[..., None]  # фанера: волокна вздовж листа
    peel = np.clip(n(9) * .7 + n(2.5) * .35 + n(45) * .45 - 1.2, 0, 1); peel = np.where(peel > .08, 1., 0.)
    c = c * (1 - peel[..., None]) + wood * .82 * peel[..., None]
    rel = -peel * .8 + n(1.5) * .12
    line = np.zeros((h, w), np.float32)
    for s in seams_u: line = np.maximum(line, np.clip(1.6 - np.abs(xx - s * ppm), 0, 1))
    for s in seams_v: line = np.maximum(line, np.clip(1.6 - np.abs(yy - s * ppm), 0, 1))
    nails = np.zeros((h, w), np.float32); step = .15 * ppm
    for s in seams_u: nails = np.maximum(nails, (np.abs(xx - s * ppm - 4) < 1.2) * (np.abs((yy % step) - step / 2) < 1.2))
    for s in seams_v: nails = np.maximum(nails, (np.abs(yy - s * ppm - 4) < 1.2) * (np.abs((xx % step) - step / 2) < 1.2))
    c = c * (1 - .45 * line[..., None]) * (1 - .35 * nails[..., None]); rel += -line * 1.2 + nails * .5
    streak = np.clip(n(40, 1.5) * .5 - .2, 0, .35) * (np.clip(n(70) + .3, 0, 1)); c = c * (1 - streak[..., None] * .5)
    dirt = np.clip(yy / h - .55, 0, 1) * (0 if wing else .5); c = c * (1 - dirt[..., None] * .35)
    return c, rel


def textures(scheme):
    rng = np.random.default_rng(55 if scheme == 'green' else 56)
    atlas = np.zeros((H, W, 3)); relief = np.zeros((H, W)); gloss = np.full((H, W), 22.)

    def put(k, c, r=0, g=22.):
        x, y, w, h = REGION[k]; atlas[y:y + h, x:x + w] = c; relief[y:y + h, x:x + w] = r; gloss[y:y + h, x:x + w] = g
    ppm = 2048 / SKIN_L
    put('skin', *paint(rng, 640, 2048, ppm, scheme, seams_u=[k * 1.22 + .3 for k in range(12)], seams_v=[SKIN_P / 4 * k for k in range(1, 4)]))
    put('board', *paint(rng, 384, 1024, 1024 / 5.6, scheme, seams_u=[k * 1.22 + .5 for k in range(5)], seams_v=[1.22], wing=True))
    yy, xx = np.mgrid[0:192, 0:512]; g = noise(rng, 192, 512, 1, 25)
    put('wood', np.array((128., 112., 90.)) * (1 + g * .07)[..., None] * (1 - .25 * (np.abs(yy % 48 - 24) > 22))[..., None], g * .3)
    c, r = paint(rng, 192, 512, 512 / 2.2, scheme)
    ys, xs = np.mgrid[0:192, 0:512]; pane = ((xs > 30) & (xs < 480) & (ys > 20) & (ys < 172)) & ~((np.abs(xs - 175) < 7) | (np.abs(xs - 340) < 7))
    c[pane] = np.array((52., 60., 66.)) + (noise(rng, 192, 512, 20)[pane] * 6)[:, None]; put('canopy', c, r, 22)
    put('dark', (22, 22, 21)); put('cone', paint(rng, 128, 128, 60, 'grey')[0] * .85)
    Image.fromarray(atlas.clip(0, 255).astype(np.uint8)).save(texture_path('decoy_mig21_%s.png' % scheme), optimize=True)
    if scheme == 'green': Image.fromarray(normal_map(relief, gloss), 'RGBA').resize((W // 2, H // 2), Image.BOX).save(texture_path('decoy_mig21_NML.png'), optimize=True)


def ring(y, r, top_flat=1.0):
    """Восьмикутний переріз; кут 0 праворуч, проти годинникової, трохи вищий за ширину."""
    return [np.array((r * math.cos(a), y, ZC + r * 1.06 * math.sin(a))) for a in (2 * math.pi * (k + .5) / SIDES for k in range(SIDES))]


def fuselage(m):
    ys = sorted({p[0] for p in PROF} | set(np.round(np.arange(Y0, Y1, 1.22), 3)))
    R = [ring(y, r_at(y)) for y in ys]
    for a, b, ya, yb in zip(R, R[1:], ys, ys[1:]):
        arc = 0
        for k in range(SIDES):
            k1 = (k + 1) % SIDES; seg = np.linalg.norm(a[k1] - a[k]); v0, v1 = arc / SKIN_P, (arc + seg) / SKIN_P; arc += seg
            u = lambda y: (y - Y0) / SKIN_L
            nrm = np.cross(b[k] - a[k], a[k1] - a[k]); nrm = -nrm if np.dot(nrm, (a[k] + a[k1]) / 2 - (0, ya, ZC)) < 0 else nrm
            face(m, [a[k], a[k1], b[k1], b[k]], [uv('skin', u(ya), v0), uv('skin', u(ya), v1), uv('skin', u(yb), v1), uv('skin', u(yb), v0)], nrm)
    d = uv('dark', .5, .5)
    for P, s in ((R[0], -1), (R[-1], 1)):                                   # сопло ззаду, повітрозабірник спереду - темні диски, трохи вглиб
        c = np.array((0, P[0][1] - s * (.9 if s < 0 else .3), ZC)); inner = [c + (p - (0, p[1], ZC)) * .84 for p in P]
        for k in range(SIDES):
            k1 = (k + 1) % SIDES; face(m, [P[k], P[k1], inner[k1], inner[k]], [d] * 4, (0, s, 0)); face(m, [c, inner[k], inner[k1]], [d] * 3, (0, s, 0))
    tip = np.array((0, Y1 + .75, ZC)); base = [np.array((p[0] * .55, Y1 - .05, ZC + (p[2] - ZC) * .55)) for p in R[-1]]   # конус повітрозабірника
    for k in range(SIDES):
        k1 = (k + 1) % SIDES; face(m, [base[k], base[k1], tip], [uv('cone', k / 8, 0), uv('cone', (k + 1) / 8, 0), uv('cone', k / 8 + .06, 1)], ((base[k] + base[k1]) / 2 - (0, Y1, ZC)) + (0, .6, 0))
    m.bar((0, Y1 - .3, ZC + r_at(Y1 - .3) * 1.02), (0, Y1 + 1.6, ZC + r_at(Y1 - .3) * 1.02), .045, uv('wood', .5, .5))   # ПВД - рейка


def hull(m, secs, k, u0=0, u1=1):
    """Тіло з перерізів [(y, [(x, z), ...]), ...] (опуклі, однакова кількість точок); текстура k: u уздовж, v по перерізу."""
    for (ya, A), (yb, B) in zip(secs, secs[1:]):
        n = len(A); per = sum(math.dist(A[i], A[(i + 1) % n]) for i in range(n)); acc = 0
        for i in range(n):
            j = (i + 1) % n; s = math.dist(A[i], A[j]); va, vb = acc / per, (acc + s) / per; acc += s
            P = [np.array((A[i][0], ya, A[i][1])), np.array((A[j][0], ya, A[j][1])), np.array((B[j][0], yb, B[j][1])), np.array((B[i][0], yb, B[i][1]))]
            mid = np.mean(P, 0); cen = np.array((0, mid[1], np.mean([p[1] for p in A]))); nrm = mid - cen; nrm[1] = 0
            ua, ub = u0 + (u1 - u0) * (ya - secs[0][0]) / (secs[-1][0] - secs[0][0]), u0 + (u1 - u0) * (yb - secs[0][0]) / (secs[-1][0] - secs[0][0])
            face(m, P, [uv(k, ua, va), uv(k, ua, vb), uv(k, ub, vb), uv(k, ub, va)], nrm)
    for (y, S), s in ((secs[0], -1), (secs[-1], 1)):
        c = np.array((np.mean([p[0] for p in S]), y, np.mean([p[1] for p in S])))
        for i in range(len(S)): j = (i + 1) % len(S); face(m, [c, np.array((S[i][0], y, S[i][1])), np.array((S[j][0], y, S[j][1]))], [uv(k, u0, .5)] * 3, (0, s, 0))


def canopy(m):
    zt = ZC + r_at(3.0) * 1.06 * math.sin(math.radians(67.5)); sec = lambda w, hgt: [(w, zt - .05), (w * .65, zt + hgt), (-w * .65, zt + hgt), (-w, zt - .05)]
    hull(m, [(1.6, sec(.30, .12)), (2.4, sec(.40, .40)), (3.6, sec(.42, .44)), (4.3, sec(.36, .26)), (4.75, sec(.30, .04))], 'canopy')
    zs = ZC + .72 * 1.06 * math.sin(math.radians(67.5))
    s2 = lambda w, hgt: [(w, zs - .04), (w * .7, zs + hgt), (-w * .7, zs + hgt), (-w, zs - .04)]
    hull(m, [(-3.6, s2(.16, .02)), (-2.6, s2(.20, .14)), (1.0, s2(.24, .17)), (1.7, s2(.28, .12))], 'skin', .24, .6)      # гаргрот


def board(m, P, z, t, k, umap, under_battens=()):
    """Плоска дошка: контур P [(x, y), ...] на висоті z, товщина t; umap(x, y) -> (u, v)."""
    top = [np.array((x, y, z + t / 2)) for x, y in P]; bot = [np.array((x, y, z - t / 2)) for x, y in P]
    face(m, top, [uv(k, *umap(x, y)) for x, y in P], (0, 0, 1)); face(m, bot, [uv(k, *umap(x, y)) for x, y in P], (0, 0, -1))
    for i in range(len(P)):
        j = (i + 1) % len(P); e = np.array((P[j][0] - P[i][0], P[j][1] - P[i][1], 0)); nrm = np.cross(e, (0, 0, 1))
        c = np.mean([p for p, _ in P], 0) if False else np.mean(np.array(P), 0)
        if np.dot(nrm[:2], np.array(P[i]) - c) < 0: nrm = -nrm
        face(m, [top[i], top[j], bot[j], bot[i]], [uv(k, *umap(*P[i]))] * 2 + [uv(k, *umap(*P[j]))] * 2, nrm)
    for (a, b) in under_battens: m.bar((a[0], a[1], z - t / 2 - .035), (b[0], b[1], z - t / 2 - .035), .06, uv('wood', .5, .5), .07)


def fin(m):
    P = [(-2.9, ZC + .66), (-5.95, 4.08), (-6.75, 4.08), (-7.05, ZC + .45)]; t = .05
    for s in (-1, 1):
        face(m, [np.array((s * t / 2, y, z)) for y, z in P], [uv('board', .55 + (-y - 2.9) / 5.6 * .4, .05 + (z - 2.0) / 3.0 * .9) for y, z in P], (s, 0, 0))
    for i in range(4):
        j = (i + 1) % 4; (ya, za), (yb, zb) = P[i], P[j]; nrm = np.array((0, zb - za, -(yb - ya)))
        if np.dot(nrm[1:], np.array((ya, za)) - np.mean(np.array(P), 0)) < 0: nrm = -nrm
        face(m, [(t / 2, ya, za), (t / 2, yb, zb), (-t / 2, yb, zb), (-t / 2, ya, za)], [uv('board', .6, .5)] * 4, nrm)


def wings(m):
    wm = lambda x, y: ((1.6 - y) / 5.6, abs(x) / 3.6 * .95)
    for s in (-1, 1):
        P = [(s * .55, 1.55), (s * 3.57, -2.95), (s * 3.57, -3.55), (s * .55, -3.85)]
        board(m, P if s > 0 else P[::-1], 1.32, .06, 'board', wm, [((s * .7, y), (s * 3.4, y2)) for y, y2 in ((-.4, -3.0), (-2.2, -3.3))] + [((s * 2.0, -.6), (s * 2.0, -3.5))])
        S = [(s * .5, -4.55), (s * 1.62, -5.75), (s * 1.62, -6.15), (s * .5, -6.35)]
        board(m, S if s > 0 else S[::-1], 1.52, .04, 'board', lambda x, y: ((-3.0 - y) / 5.6 + .1, abs(x) / 3.6 * .95))


def post(m, x, y, top, brace=True):
    w = uv('wood', .5, .5); m.bar((x, y, .05), (x, y, top), .15, lambda z, s: uv('wood', .1 + s * .8, z / 2.2))
    m.box(x - .22, x + .22, y - .22, y + .22, 0, .05, lambda f, p: uv('wood', .5 + p[0] * .5, .5 + p[1] * .5), 'nsewt')
    if brace:
        for dx, dy in ((.55, 0), (-.55, 0), (0, .55), (0, -.55)): m.bar((x + dx, y + dy, .04), (x + dx * .1, y + dy * .1, top * .62), .07, w, .09)


def decoy(near):
    m = Mesh(); fuselage(m); canopy(m); wings(m); fin(m)
    bot = lambda y: ZC - r_at(y) * 1.06 * math.sin(math.radians(67.5))
    if near:
        post(m, 0, 4.2, bot(4.2) + .02); post(m, 0, -5.4, bot(-5.4) + .02)
        for s in (-1, 1): post(m, s * 1.35, -1.7, 1.29)
    else:
        for x, y, t in ((0, 4.2, bot(4.2)), (1.35, -1.7, 1.29), (-1.35, -1.7, 1.29)): m.bar((x, y, 0), (x, y, t), .12, uv('wood', .5, .5))
    return m


if __name__ == '__main__':
    near, far = decoy(True), decoy(False)
    for scheme in ('green', 'grey'):
        textures(scheme)
        write_obj8(object_path('aircraft/decoy_mig21_%s.obj' % scheme), [(near, 0, 400), (far, 400, 4000)], '../../textures/decoy_mig21_%s.png' % scheme, '../../textures/decoy_mig21_NML.png')
    p = np.array([v for t in near.tris for v, _, _ in t]); print('decoy', len(near.tris), len(far.tris), np.round(p.min(0), 2), np.round(p.max(0), 2))
