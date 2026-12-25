"""Машина обслуговування літаків АС-157 на ЗІЛ-130 (vehicles/as157_green, as157_yellow): цистерна, настил із поручнями над нею, підйомний кошик за кабіною.

Вигляд і пропорції - за фото машини й масштабних моделей (лише перегляд), масштаб за базою 3,8 м. Кабіна й шасі - make_skp11 і make_apm90, цистерна - make_pm130, карта нормалей skp11_NML.
Припущення: переріз цистерни, колона кошика, вигляд настилу, укладений на ньому рукав. Без написів, емблем і номерів.
Осі: x праворуч, y уперед, z вгору. Запуск: python make_as157.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

import make_pm130 as Q
from library_paths import object_path, texture_path
from make_apm90 import truck
from tileable import noise
from xpobj import Mesh, write_obj8

Z = Q.Z; uv, rext, revolve, tube, boxr, flat, rounded, rope, obox = Q.uv, Q.rext, Q.revolve, Q.tube, Q.boxr, Q.flat, Q.rounded, Q.rope, Q.obox
Q.Y0, Q.Y1, Q.ZC, Q.TA, Q.TB = 1.16, 4.60, 1.655, 1.04, .585                                # цистерна АС-157
P, B0, B1, ZB0, ZB1 = 'kframe', 1.10, 4.66, 1.13, 1.57                                       # борти
F0, F1, ZF, XF = 1.20, 4.30, 2.44, 1.10                                                      # настил: торці, верх, півширина
K0, K1, XK, ZK = 4.36, 5.34, .72, 2.50                                                       # кошик


def floor_uv(p, n, c): return uv('brush', (p[0] + 1.12) / 2.24, .04 + .92 * ((p[1] / .31) % 1)) if abs(n[2]) > .5 else uv('red', .5, .5)


def plate(m, x0, x1, y0, y1, z):
    """рифлений настил смугами 0,31 м, щоб текстура не розтягувалась"""
    ys = [y0] + [k * .31 for k in range(int(y0 / .31) + 1, int(y1 / .31) + 1) if y0 + .01 < k * .31 < y1 - .01] + [y1]
    for a, b in zip(ys, ys[1:]):
        v = lambda y: .04 + .92 * min(max(y / .31 - math.floor((a + b) / 2 / .31), 0), 1)
        for n, zz in (((0, 0, 1), z), ((0, 0, -1), z - .03)): Z.cap(m, [(x0, a, zz), (x1, a, zz), (x1, b, zz), (x0, b, zz)], n, lambda p, q, c, v=v: uv('brush', (p[0] + 1.12) / 2.24, v(p[1])))
    for q, n in (([(x0, y0), (x1, y0)], (0, -1, 0)), ([(x0, y1), (x1, y1)], (0, 1, 0)), ([(x0, y0), (x0, y1)], (-1, 0, 0)), ([(x1, y0), (x1, y1)], (1, 0, 0))):
        Z.cap(m, [(*q[0], z - .03), (*q[1], z - .03), (*q[1], z), (*q[0], z)], n, flat('red'))


def rail(m, pts, z, h, hi, posts):
    """поруч: три нитки вздовж ламаної й стояки"""
    for k, r in ((h, .018), (h * .66, .012), (h * .33, .012)):
        for a, b in zip(pts, pts[1:]): tube(m, (*a, z + k), (*b, z + k), r, 'red', 8 if hi else 4)
    for x, y in list(pts) + posts: tube(m, (x, y, z - .04), (x, y, z + h), .017, 'red', 8 if hi else 4)


def body(m, hi):
    side = lambda p, n, c: uv('kside', (p[1] - .4) / 5 if p[0] < 0 else 1 - (p[1] - .4) / 5, .06 + .36 * (p[2] - ZB0) / (ZB1 - ZB0))
    for s in (-1, 1):
        rext(m, rounded([(B0, ZB0), (B1, ZB0), (B1, ZB1), (B0, ZB1)], .006, 1), *sorted((s * 1.185, s * 1.215)), .006, side, 'x', 1); boxr(m, *sorted((s * .52, s * 1.19)), B0, B1, ZB0 - .03, ZB0 + .01, P, .004)
        boxr(m, *sorted((s * 1.13, s * 1.21)), B0, B1, ZB0 - .09, ZB0 - .001, P, .006)
        for y in (B0, 2.28, 3.47, B1): boxr(m, *sorted((s * 1.180, s * 1.232)), *sorted((y, y + (.05 if y < 4 else -.05))), ZB0 - .03, ZB1 + .015, P, .005)
        for y in (1.45, 1.95, 2.60, 3.15, 3.80, 4.30) if hi else (): boxr(m, *sorted((s * 1.212, s * 1.226)), y - .025, y + .025, ZB0 - .02, ZB0 + .30, P, .004); tube(m, (s * 1.222, y - .04, ZB0 - .03), (s * 1.222, y + .04, ZB0 - .03), .014, 'chassis', 8)
        for y, s1 in ((B0, 1), (B1, -1)): rext(m, [(s * 1.19, ZB0), (s * 1.19, ZB1), (s * (Q.x_at(ZB1) - .03), ZB1), (s * (Q.x_at(1.35) - .03), 1.35), (s * (Q.x_at(ZB0 + .01) - .02), ZB0)][::s], *sorted((y, y + s1 * .03)), .003, flat(P), 'y', 1 if hi else 0)
        boxr(m, s * .43 - .04, s * .43 + .04, 1.0, 4.86, 1.0, 1.085, 'chassis', .006); boxr(m, *sorted((s * 1.0, s * 1.16)), B0 - .012, B0 + .004, 1.30, 1.36, 'red', .004)
        boxr(m, *sorted((s * .86, s * 1.00)), 1.06, 1.24, 1.04, 1.175, 'chassis', .005)
    for y in (1.40, 2.20, 3.30, 4.45): rext(m, [(-1.14, ZB0 - .03), (-1.14, ZB0 - .075), (-.50, 1.0), (.50, 1.0), (1.14, ZB0 - .075), (1.14, ZB0 - .03)][::-1], y - .035, y + .035, .004, flat('chassis'), 'y', 1 if hi else 0)
    for y in (1.40, 2.75, 4.30): rext(m, [(-.80, Q.z_at(.80, -1) + .02), (-.50, 1.07), (.50, 1.07), (.80, Q.z_at(.80, -1) + .02)], y - .04, y + .04, .004, flat('chassis'), 'y', 1 if hi else 0)
    # насос під рамою, зливні труби до задніх штуцерів
    sg = 22 if hi else 7; revolve(m, [(.06, -.13), (.17, -.11), (.17, .05), (.12, .08), (.12, .16), (0, .165)], (.05, 4.62, .70), (0, 1, 0), flat('chassis'), sg, caps=False, face='out'); boxr(m, -.30, .30, 4.56, 4.62, .80, .90, 'chassis', .006)
    for x in (-.16, .06): rope(m, [(x, 1.20, Q.z_at(0, -1) + .05), (x, 1.10, 1.06), (x, 1.02, 1.05), (x, .93, 1.05)], .045, 'steel', hi, 14); revolve(m, [(.062, 0), (.062, .05), (.03, .065), (0, .066)], (x, .93, 1.05), (0, -1, 0), flat('chassis'), 16 if hi else 5, caps=False, face='out')
    for x in (-.16, .06) if hi else (): tube(m, (x, 1.02, 1.05), (x, 1.02, 1.16), .012, 'steel', 8); tube(m, (x - .07, 1.02, 1.16), (x + .07, 1.02, 1.16), .012, 'red', 8)


def deck(m, hi):
    h0, h1, hx = 2.74, 3.56, .41                                                              # отвір над люком
    plate(m, -XF, XF, F0, h0, ZF); plate(m, -XF, XF, h1, F1, ZF); plate(m, -XF, -hx, h0, h1, ZF); plate(m, hx, XF, h0, h1, ZF)
    for s in (-1, 1):
        boxr(m, *sorted((s * (XF - .02), s * (XF + .025))), F0, F1, ZF - .07, ZF + .03, 'red', .004); boxr(m, *sorted((s * .44, s * .49)), F0 + .02, F1 - .02, ZF - .075, ZF - .028, 'red', .003)
        for y in (1.30, 2.05, 2.80, 3.55, 4.24): rope(m, [(s * 1.19, y, ZB1 - .02), (s * 1.19, y, ZB1 + .30), (s * 1.17, y, ZB1 + .55), (s * 1.10, y, ZF - .04)], .016, 'red', hi, 8)
        for y in (1.45, 4.10): tube(m, (s * .465, y, Q.z_at(.465) - .02), (s * .465, y, ZF - .07), .022, 'red', 8 if hi else 4)
    for y in (F0, F1 - .045): boxr(m, -XF, XF, y, y + .045, ZF - .07, ZF + .03, 'red', .004)
    rail(m, [(-XF, 3.78), (-XF, F0 + .02), (XF, F0 + .02), (XF, F1 - .02), (.40, F1 - .02)], ZF, .98, hi, [(-XF, 2.95), (-XF, 2.08), (-.37, F0 + .02), (.37, F0 + .02), (XF, 2.08), (XF, 2.95), (XF, 3.65)])
    rail(m, [(-XF, 4.26), (-.40, F1 - .02)], ZF, .98, hi, [])
    # драбинка зліва до настилу
    xs = lambda z: -1.27 if z < 1.62 else -1.27 + (z - 1.62) / (ZF - 1.62) * .13
    for y in (3.82, 4.16): rope(m, [(-1.27, y, .62), (-1.27, y, 1.2), (-1.27, y, 1.62), (xs(2.1), y, 2.1), (-1.14, y, ZF), (-1.13, y, ZF + .55), (-1.10, y, ZF + .98)], .016, 'red', hi, 8)
    for z in np.arange(.72, ZF - .05, .28): tube(m, (xs(z), 3.82, z), (xs(z), 4.16, z), .013, 'red', 8 if hi else 4)
    for y in (3.82, 4.16): tube(m, (-1.19, y, ZB1 - .10), (-1.27, y, ZB1 - .10), .012, 'red', 6)
    if hi:                                                                                    # рукав кільцями на настилі
        a = np.linspace(0, 5.2 * 2 * math.pi, 64); rope(m, [(.30 + (.28 + .0115 * t / 1.05) * math.cos(t), 2.02 + (.28 + .0115 * t / 1.05) * math.sin(t), ZF + .04) for t in a], .036, 'curtain', hi, 8)


def basket(m, hi):
    y = 4.79; n = 18 if hi else 6
    tube(m, (0, y, 1.04), (0, y, 1.98), .075, 'chassis', n); tube(m, (0, y, 1.94), (0, y, 1.98), .088, 'steel', n); tube(m, (0, y, 1.98), (0, y, ZK - .12), .055, 'chrome', n); boxr(m, -.46, .46, y - .07, y + .07, 1.0, 1.10, 'chassis', .006)
    for s in (-1, 1): tube(m, (s * .40, y, 1.08), (s * .06, y, 1.55), .022, 'chassis', 8 if hi else 4)
    boxr(m, -.12, .12, y - .10, y + .10, ZK - .15, ZK - .03, 'red', .006)
    for s in (-1, 1):
        for a, b in (((s * .08, y + .09), (s * (XK - .06), K1 - .05)), ((s * .08, y - .09), (s * (XK - .06), K0 + .05))):
            a, b = np.array([*a, ZK - .085]), np.array([*b, ZK - .05]); d = (b - a) / 2; w = np.cross(d, (0, 0, 1.)); w *= .022 / np.linalg.norm(w); obox(m, (a + b) / 2, d, w, (0, 0, .025), 'red')
    plate(m, -XK, XK, K0, K1, ZK)
    for s in (-1, 1): boxr(m, *sorted((s * (XK - .02), s * (XK + .015))), K0, K1, ZK - .05, ZK + .08, 'red', .004)
    for a in (K0, K1 - .03): boxr(m, -XK, XK, a, a + .03, ZK - .05, ZK + .08, 'red', .004)
    rail(m, [(-.30, K0 + .015), (-XK, K0 + .015), (-XK, K1 - .015), (XK, K1 - .015), (XK, K0 + .015), (.30, K0 + .015)], ZK, 1.0, hi, [(-XK, (K0 + K1) / 2), (XK, (K0 + K1) / 2), (0, K1 - .015)])
    if hi: boxr(m, .36, .54, K1 - .03, K1 - .003, ZK + .64, ZK + .68, 'chassis', .003); boxr(m, .36, .54, K1 - .06, K1 - .03, ZK + .64, ZK + .74, 'chassis', .003); boxr(m, .34, .56, K1 - .10, K1 - .02, ZK + .70, ZK + .92, 'chassis', .01); [tube(m, (x, K1 - .06, ZK + .92), (x, K1 - .06, ZK + .98), .012, 'red', 8) for x in (.40, .50)]; rope(m, [(.45, K1 - .06, ZK + .71), (.46, K1 - .05, ZK + .4), (.46, K1 - .06, ZK + .02)], .010, 'black', hi, 6)
    tube(m, (0, 5.52, 2.26), (0, 5.52, 2.31), .05, 'black', 14 if hi else 5); revolve(m, [(.062, .03), (.065, .05), (.058, .13), (.035, .155), (0, .16)], (0, 5.52, 2.27), (0, 0, 1), flat('amber'), 18 if hi else 6, caps=False, face='out')
    revolve(m, [(0, 0), (.075, 0), (.075, .40), (.045, .47), (.02, .48), (.02, .53), (0, .535)], (.62, 4.79, 1.10), (0, 0, 1), flat('red'), 18 if hi else 6, caps=False, face='out'); boxr(m, .44, .72, 4.71, 4.87, 1.06, 1.105, 'chassis', .004)                  # вогнегасник


def build(seg):
    Z.LOW = seg <= 6; hi = seg > 12; m = Mesh(); m.glass = Mesh(); truck(m, seg); Q.tank(m, hi); body(m, hi); deck(m, hi); basket(m, hi); g = m.glass; del m.glass; Z.LOW = False; return Z.tidy(m), g


W, Y = (212, 208, 198), (222, 160, 30)
PAL = {'green': {'cab': (34, 92, 88), 'ends': W, 'roof': (34, 92, 88), 'b': Y, 'rim': (206, 204, 194)}, 'yellow': {'cab': Y, 'ends': Y, 'roof': Y, 'b': Y, 'rim': (200, 196, 184)}}
TANK, BAR = {'green': W, 'yellow': Y}, {'green': (170, 36, 30), 'yellow': (30, 30, 30)}


def paint(v):
    """обгортка цистерни з make_pm130, далі кути на днищах і рифлений настил"""
    f = texture_path('as157_%s.png' % v); Q.texture_path = lambda n: f; Q.PAL['as157'] = {'b': TANK[v]}; Q.paint('as157'); a = np.asarray(Image.open(f).convert('RGBA')).astype(float); g = np.random.default_rng(9); cut = lambda k: a[Z.REG[k][1]:Z.REG[k][1] + Z.REG[k][3], Z.REG[k][0]:Z.REG[k][0] + Z.REG[k][2]]
    t = cut('kfront'); h, w = t.shape[:2]; y, x = np.mgrid[0:h, 0:w]; X = abs((x + .5) / w - .5) * 2.5; V = ((1 - (y + .5) / h) - .2) / .62 * 2 * Q.TB; q = np.clip(np.sin((V + X * 1.15 - .10) * 2 * math.pi / .50) * 12 + .5, 0, 1)[..., None]
    r = t[..., :3] / np.array(TANK[v], float); t[..., :3] = t[..., :3] * (1 - q) + np.clip(np.array(BAR[v]) * r, 0, 255) * q
    t = cut('brush'); h, w = t.shape[:2]; y, x = np.mgrid[0:h, 0:w]; c = np.ones((h, w, 3)) * (140, 42, 34) * (1 + noise(g, h, w, 12)[..., None] * .08 + noise(g, h, w, 1.5)[..., None] * .04)
    k = np.clip(noise(g, h, w, 18) * .3 + .15, 0, .6)[..., None]; c = c * (1 - k) + np.array((96, 74, 60)) * k; d = ((x % 16 > 3) & (y % 10 > 5))[..., None]; c = np.where(d, c * .34, c * np.where((y % 10 == 5)[..., None], 1.18, 1)); t[..., :3] = c; t[..., 3] = 255
    Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA').save(f, optimize=True)


def main():
    Z.texture_path = lambda n: texture_path(n.replace('zil130_', 'as157_')); near, far = build(24), build(6)
    for v in PAL:
        Z.PAL[v] = PAL[v]; Z.textures(v); paint(v)
        lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 600, near), (600, 4000, far))]
        write_obj8(object_path('vehicles/as157_%s.obj' % v), lods, '../../textures/as157_%s.png' % v, '../../textures/skp11_NML.png'); print('as157_%s' % v, [sum(len(g.tris) for g in q) for q in (near, far)])


if __name__ == '__main__': main()
