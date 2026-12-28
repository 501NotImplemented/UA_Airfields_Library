"""Аеродромний тягач на ЗІЛ-130 з баластом і електроагрегатом (vehicles/zil130_tug_yellow, zil130_tug_blue).

Вигляд і пропорції - за фото тягача збоку-спереду (лише перегляд), масштаб за базою 3,8 м. Кабіна й шасі - make_skp11 і make_apm90, карта нормалей skp11_NML.
Припущення: задня стінка агрегата, зчіпний пристрій, силові кабелі, нутро під капотами. Без написів, емблем і номерів.
Осі: x праворуч, y уперед, z вгору. Запуск: python make_zil_tug.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

import make_skp11 as Z
from library_paths import object_path, texture_path
from make_apm90 import truck
from make_pm130 import rope
from tileable import noise
from xpobj import Mesh, write_obj8

Z.REG = dict(Z.REG, gside=(1280, 656, 768, 240), gend=(1280, 900, 480, 120), plate=(1764, 900, 280, 120))
uv, rext, revolve, tube, boxr, flat, rounded, cap = Z.uv, Z.rext, Z.revolve, Z.tube, Z.boxr, Z.flat, Z.rounded, Z.cap
Y0, YM, Y1, Z0, Z1, ZD = 2.0, 3.32, 4.72, 1.30, 2.34, 1.30                                   # агрегат: зад, стик, перед, низ, верх; настил


def skin(p, n, c):
    a = np.abs(n)
    if a[2] > max(a[0], a[1]): return uv('roof', (p[0] + 1.28) / 2.56, (p[1] + .07) / 5.12)
    v = (p[2] - Z0) / (Z1 - Z0)
    return uv('gside', (p[1] - Y0) / (Y1 - Y0), v) if a[0] > a[1] else uv('gend', (p[0] if n[1] < 0 else -p[0]) / 2.2 + .5, v)


def door(m, s, x, y0, y1, z0, z1, hi, latch):
    rext(m, rounded([(y0, z0), (y1, z0), (y1, z1), (y0, z1)], .025, 3 if hi else 1), *sorted((s * (x - .004), s * (x + .014))), .005 if hi else 0, skin, 'x', 1 if hi else 0)
    if not hi: return
    for y in (y0 + .14, y1 - .14): boxr(m, *sorted((s * (x + .010), s * (x + .034))), y - .022, y + .022, *((z0 + .04, z0 + .14) if latch > 0 else (z1 - .14, z1 - .04)), 'steel', .005); boxr(m, *sorted((s * (x + .030), s * (x + .044))), y - .010, y + .010, *((z0 + .055, z0 + .125) if latch > 0 else (z1 - .125, z1 - .055)), 'chassis', .003)
    z = z1 + .004 if latch > 0 else z0 - .004
    for y in (y0 + .16, y1 - .16): tube(m, (s * (x + .010), y - .05, z), (s * (x + .010), y + .05, z), .011, 'chassis', 8)


def genset(m, hi):
    r = 3 if hi else 1; nr = 2 if hi else 0
    f = [(-1.06, Z0), (1.06, Z0), (1.06, 2.19), (.94, Z1), (-.94, Z1), (-1.06, 2.19)]; rext(m, rounded(f, .05, r), YM, Y1, .015 if hi else 0, skin, 'y', nr)
    f = [(-1.0, Z0), (1.0, Z0), (1.0, 2.28), (-1.0, 2.28)]; rext(m, rounded(f, .03, r), Y0, YM + .02, .012 if hi else 0, skin, 'y', nr)
    for s in (-1, 1):
        door(m, s, 1.06, YM + .10, Y1 - .16, 1.82, 2.17, hi, 1); door(m, s, 1.06, YM + .10, Y1 - .16, 1.36, 1.76, hi, -1); door(m, s, 1.0, Y0 + .10, YM - .12, 1.82, 2.22, hi, 1)
        boxr(m, *sorted((s * .98, s * 1.018)), Y0 - .004, YM + .004, 2.255, 2.30, 'roof', .005)
        for k in range(9) if hi else (): z = 1.42 + k * .034; boxr(m, *sorted((s * 1.0, s * 1.014)), Y0 + .30, Y0 + .95, z, z + .016, 'kframe', .004)                # жалюзі
        boxr(m, *sorted((s * 1.0, s * 1.006)), Y0 + .28, Y0 + .97, 1.405, 1.735, 'dark', .002)
    for y0, y1 in ((2.12, 2.66), (2.74, 3.24)): rext(m, rounded([(-.80, 2.279), (.80, 2.279), (.80, 2.315), (-.80, 2.315)], .012, 2 if hi else 1), y0, y1, .008 if hi else 0, skin, 'y', 1 if hi else 0)        # дахові люки
    for x in (-.5, .5) if hi else (): [tube(m, (x - .05, y, 2.31), (x + .05, y, 2.31), .012, 'chassis', 8) for y in (2.11, 3.25)]; boxr(m, x - .015, x + .015, 2.64, 2.68, 2.30, 2.335, 'steel', .003)
    tube(m, (.55, 3.80, Z1 - .02), (.55, 3.80, Z1 + .16), .045, 'steel', 16 if hi else 6); tube(m, (.55, 3.80, Z1 + .13), (.55, 3.69, Z1 + .20), .048, 'steel', 16 if hi else 6); revolve(m, [(.07, 0), (.07, .012), (.046, .02)], (.55, 3.80, Z1), (0, 0, 1), flat('chassis'), 16 if hi else 6, caps=False, face='out')         # вихлоп
    for x in (-.6, -.2) if hi else (): revolve(m, [(.10, 0), (.10, .05), (.12, .055), (.12, .075), (.06, .10), (0, .102)], (x, 4.05, Z1), (0, 0, 1), flat('roof'), 20, caps=False, face='out')
    # задня стінка: дверцята щита, розетки, кабелі
    rext(m, rounded([(-.80, 1.40), (-.06, 1.40), (-.06, 2.16), (-.80, 2.16)], .03, r), Y0 - .014, Y0 + .004, .005 if hi else 0, skin, 'y', 1 if hi else 0)
    for x in (.22, .50, .78): revolve(m, [(.095, -.005), (.095, .030), (.075, .045), (0, .046)], (x, Y0, 1.98), (0, -1, 0), flat('steel'), 20 if hi else 6, caps=False, face='out')
    if not hi: return
    for z in (1.52, 2.04): boxr(m, -.83, -.78, Y0 - .03, Y0 - .004, z - .04, z + .04, 'chassis', .004)
    boxr(m, -.16, -.11, Y0 - .045, Y0 - .012, 1.74, 1.86, 'steel', .006)
    for x, d in ((.36, 0), (.64, .035)):                                                      # кабель петлею на гаку
        boxr(m, x - .025, x + .025, Y0 - .14, Y0 + .002, 1.80, 1.825, 'chassis', .004); boxr(m, x - .025, x + .025, Y0 - .14, Y0 - .125, 1.80, 1.87, 'chassis', .004); t = np.linspace(0, 4 * 2 * math.pi, 56); rope(m, [(x + .11 * math.sin(a), Y0 - .035 - .07 * a / t[-1], 1.63 + (.20 + .004 * (a % 3)) * math.cos(a)) for a in t], .017, 'rubber', hi, 7)


def deck(m, hi):
    boxr(m, -1.20, 1.20, .90, 4.80, 1.19, ZD - .004, 'kframe', .012); cap(m, [(-1.19, .91, ZD), (1.19, .91, ZD), (1.19, 4.79, ZD), (-1.19, 4.79, ZD)], (0, 0, 1), flat('kframe'))
    for a, b in ((.91, Y0),):                                                                # рифлений настил за агрегатом, по 0,55 м
        for i in range(4):
            for j in range(2): x0, x1, y0, y1 = -1.17 + i * .585, -1.17 + (i + 1) * .585, a + .01 + j * .53, a + .01 + (j + 1) * .53; cap(m, [(x0, y0, ZD + .003), (x1, y0, ZD + .003), (x1, y1, ZD + .003), (x0, y1, ZD + .003)], (0, 0, 1), lambda p, n, c, x0=x0, y0=y0: uv('plate', (p[0] - x0) / .59, (p[1] - y0) / .535))
    for s in (-1, 1):
        boxr(m, *sorted((s * 1.17, s * 1.205)), .895, 4.805, 1.08, 1.21, 'kframe', .006); boxr(m, s * .43 - .04, s * .43 + .04, 1.0, 4.78, 1.0, 1.10, 'chassis', .006)
        boxr(m, *sorted((s * .86, s * 1.00)), 1.04, 1.24, 1.15, 1.20, 'chassis', .004); boxr(m, *sorted((s * .99, s * 1.13)), .885, .900, 1.12, 1.17, 'red', .004)
        for y in (1.3, 2.75, 4.2): boxr(m, *sorted((s * 1.203, s * 1.209)), y - .05, y + .05, 1.13, 1.165, 'amber' if y > 2 else 'red', .002)
    boxr(m, -1.20, 1.20, .895, .93, 1.08, 1.21, 'kframe', .006)
    for y in (1.10, 2.0, 3.45, 4.6): boxr(m, -1.16, 1.16, y - .035, y + .035, 1.09, 1.195, 'chassis', .005)
    # колодки на настилі
    for x in (-.80, -.35): rext(m, [(1.30, ZD), (1.64, ZD), (1.64, ZD + .05), (1.44, ZD + .20), (1.30, ZD + .20)], x - .12, x + .12, .006 if hi else 0, flat('amber'), 'x', 1 if hi else 0)
    # зчіпний пристрій ззаду
    boxr(m, -.16, .16, .865, .905, .60, .86, 'chassis', .008); boxr(m, -.10, .10, .70, .87, .60, .645, 'chassis', .008); boxr(m, -.10, .10, .70, .87, .79, .835, 'chassis', .008); [boxr(m, *sorted((s * .075, s * .10)), .76, .87, .64, .795, 'chassis', .004) for s in (-1, 1)]
    tube(m, (0, .76, .58), (0, .76, .90), .022, 'steel', 12 if hi else 5)
    if hi: rope(m, [(0, .76, .89), (0, .72, .93), (0, .66, .93), (0, .65, .89)], .010, 'steel', hi, 8); rope(m, [(0, .76, .90), (.06, .79, .95), (.12, .84, .86), (.13, .868, .83)], .006, 'chassis', hi, 6)
    tube(m, (0, 5.46, 2.27), (0, 5.46, 2.31), .05, 'black', 14 if hi else 5); revolve(m, [(.062, .03), (.065, .05), (.058, .13), (.035, .155), (0, .16)], (0, 5.46, 2.27), (0, 0, 1), flat('amber'), 18 if hi else 6, caps=False, face='out')


def build(seg):
    Z.LOW = seg <= 6; hi = seg > 12; m = Mesh(); m.glass = Mesh(); truck(m, seg); genset(m, hi); deck(m, hi); g = m.glass; del m.glass; Z.LOW = False; return Z.tidy(m), g


W, Y, B = (212, 212, 204), (226, 158, 24), (52, 112, 156)
PAL = {'yellow': {'cab': Y, 'ends': Y, 'roof': W, 'b': Y, 'rim': (206, 204, 194)}, 'blue': {'cab': B, 'ends': B, 'roof': W, 'b': B, 'rim': (206, 204, 194)}}


def paint(v):
    """двоколірні боки агрегата (низ - колір машини, верх - білий), знак напруги, рифлений настил"""
    f = texture_path('zil130_tug_%s.png' % v); a = np.asarray(Image.open(f).convert('RGBA')).astype(float); g = np.random.default_rng(12)
    for k in ('gside', 'gend'):
        x0, y0, w, h = Z.REG[k]; y, x = np.mgrid[0:h, 0:w]; V = 1 - (y + .5) / h; zz = Z0 + V * (Z1 - Z0); U = (x + .5) / w; lo = np.clip((1.80 - zz) * 120 + .5, 0, 1)[..., None]
        c = np.array(W, float) * (1 - lo) + np.array(PAL[v]['b'], float) * lo; c = c * (1 + noise(g, h, w, 30)[..., None] * .03 + noise(g, h, w, 1.5)[..., None] * .02); mix = lambda q, col: c.__setitem__(slice(None), c * (1 - q[..., None]) + np.array(col, float) * q[..., None])
        mix(np.clip(noise(g, h, w, 24, 2) * .12 + .04, 0, .3), (120, 108, 88)); mix(np.clip((.16 - V) * 2.2 + noise(g, h, w, 10) * .06, 0, .4), (104, 94, 78)); mix(np.clip((noise(g, h, w, 1.5) * .6 + noise(g, h, w, 20) * .5 - 1.9) * 2, 0, .8), (112, 62, 34))
        if k == 'gside':                                                                     # червона блискавка
            from PIL import ImageDraw
            q = Image.new('L', (w * 4, h * 4)); px = lambda yy, z: ((yy - Y0) / (Y1 - Y0) * w * 4, (1 - (z - Z0) / (Z1 - Z0)) * h * 4); yc = (YM + Y1 - .06) / 2
            ImageDraw.Draw(q).polygon([px(yc + d, 2.02 + e) for d, e in ((-.20, .05), (-.03, -.005), (-.05, .045), (.15, -.02), (.14, .012), (.21, -.045), (.125, -.065), (.135, -.04), (.015, -.005), (.03, -.055), (-.17, .02))], fill=255); mix(np.asarray(q.resize((w, h), Image.BOX)) / 255, (176, 32, 28))
        a[y0:y0 + h, x0:x0 + w, :3] = c; a[y0:y0 + h, x0:x0 + w, 3] = 255
    x0, y0, w, h = Z.REG['plate']; y, x = np.mgrid[0:h, 0:w]; c = np.ones((h, w, 3)) * (108, 106, 100) * (1 + noise(g, h, w, 20)[..., None] * .05); sx, sy = w / 28, h / 28; i, j = (x / 10).astype(int), (y / (h / 24)).astype(int); u, t = x % 10 - 4.5, (y % (h / 24)) * 2.2 - 4.5; k = ((i + j) % 2) * 2 - 1
    c *= 1 + .26 * ((abs(u + k * t) < 2) & (np.hypot(u, t) < 4.6))[..., None]; q = np.clip(noise(g, h, w, 16) * .25 + .2, 0, .55)[..., None]; c = c * (1 - q) + np.array((86, 72, 58)) * q; a[y0:y0 + h, x0:x0 + w, :3] = c; a[y0:y0 + h, x0:x0 + w, 3] = 255
    Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA').save(f, optimize=True)


def main():
    Z.texture_path = lambda n: texture_path(n.replace('zil130_', 'zil130_tug_')); near, far = build(24), build(6)
    for v in PAL:
        Z.PAL[v] = PAL[v]; Z.textures(v); paint(v)
        lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 4000, far))]
        write_obj8(object_path('vehicles/zil130_tug_%s.obj' % v), lods, '../../textures/zil130_tug_%s.png' % v, '../../textures/skp11_NML.png'); print('zil130_tug_%s' % v, [sum(len(g.tris) for g in q) for q in (near, far)])


if __name__ == '__main__': main()
