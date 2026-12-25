"""Посадковий прожектор АПМ-90 у кузові бортового ЗІЛ-130 (vehicles/apm90_khaki, apm90_orange): світило 90 см на поворотній вилці, шафа керування, агрегат, драбина.

Вигляд - за кількома фото машин і масштабних моделей, лише перегляд; платформа за паспортом ЗІЛ-130 (3,75 x 2,33 x 0,685 м, довжина машини 6,68 м), діаметр світила - з назви.
Кабіна, шасі й примітиви - make_skp11 (карту нормалей беремо його ж, skp11_NML). Припущення: розміри барабана, вилки, шафи й агрегату, розкладка в кузові. Без написів.
Осі: x праворуч, y уперед, z вгору. Запуск: python make_apm90.py [тека виводу]"""
import math

import numpy as np

import make_skp11 as Z
from library_paths import object_path, texture_path
from xpobj import Mesh, write_obj8

uv, rext, revolve, tube, boxr, flat, rounded, cap, grid = Z.uv, Z.rext, Z.revolve, Z.tube, Z.boxr, Z.flat, Z.rounded, Z.cap, Z.grid
P = 'kframe'; Y0, Y1, XB, ZF, ZB = .96, 4.71, 1.165, 1.40, 2.04                              # платформа: торці, півширина, підлога, верх борту
CY, CZ, RL = 2.35, 2.78, .50; AZ = math.radians(110)                                         # світило: вісь повороту, висота, радіус, азимут (0 - уперед, + ліворуч)


def panel_uv(p, n, c):
    """борти беруть фарбу з ділянок кунга: шви листів збігаються зі стояками"""
    a = np.abs(n); v = .12 + .42 * (p[2] - ZF) / (ZB - ZF)
    if a[1] > a[0]: return uv('kfront', (p[0] + 1.25) / 2.5, v)
    return uv('kside', (p[1] - Y0) / 1.25 / 5, v)


def obox(m, c, ex, ey, ez, f):
    c, ex, ey, ez = (np.asarray(v, float) for v in (c, ex, ey, ez)); f = flat(f) if isinstance(f, str) else f
    for a, b, d in ((ex, ey, ez), (ey, ez, ex), (ez, ex, ey)):
        for s in (-1, 1): cap(m, [c + d * s + a * i + b * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], tuple(d * s / np.linalg.norm(d)), f)


def bed(m, hi):
    """бортова платформа: поперечки, дощана підлога, борти з трьох смуг, стояки, петлі й замки"""
    for s in (-1, 1): boxr(m, s * .43 - .04, s * .43 + .04, Y0 + .04, Y1 - .04, 1.0, 1.16, 'wood', .006)
    for y in np.linspace(Y0 + .14, Y1 - .14, 7): boxr(m, -1.12, 1.12, y - .035, y + .035, 1.16, 1.30, 'chassis', .006)
    n = 13 if hi else 1
    for k in range(n): x = -XB + (k + .5) * 2 * XB / n; boxr(m, x - XB / n + .003, x + XB / n - .003, Y0 + .02, Y1 - .02, 1.30, ZF, 'wood', .005)
    def side(f, L, posts, ax):
        """f(u, w, z): u уздовж борту, w назовні"""
        def bx(u0, u1, w0, w1, z0, z1, r, t):
            a, b = f(u0, w0, z0), f(u1, w1, z1); lo, hi_ = np.minimum(a, b), np.maximum(a, b)
            if ax == 'y': rext(m, rounded([(lo[0], lo[2]), (hi_[0], lo[2]), (hi_[0], hi_[2]), (lo[0], hi_[2])], .004, 1), lo[1], hi_[1], r, t, 'y', 1 if hi else 0)
            else: rext(m, rounded([(lo[1], lo[2]), (hi_[1], lo[2]), (hi_[1], hi_[2]), (lo[1], hi_[2])], .004, 1), lo[0], hi_[0], r, t, 'x', 1 if hi else 0)
        H = (ZB - ZF) / 3
        for k in range(3 if hi else 1): bx(0, L, -.014, .014, ZF + (k * H + .003 if k else -.04), ZF + ((k + 1) * H if hi else 3 * H) - .003, .004, panel_uv)
        if hi: bx(.01, L - .01, -.008, .008, ZF + .01, ZB - .01, .001, panel_uv)                            # глухий лист за щілинами дощок
        for i in range(posts + 1):
            u = .03 + (L - .06) * i / posts; bx(u - .028, u + .028, -.018, .034, ZF - .06, ZB + .004, .004, flat(P))
            if hi and 0 < i < posts: p = f(u, .05, ZF - .03); tube(m, f(u - .05, .045, ZF - .03), f(u + .05, .045, ZF - .03), .014, 'chassis', 8)
        bx(0, L, -.02, .022, ZB - .012, ZB + .012, .004, flat(P))
    for s in (-1, 1):
        side(lambda u, w, z, s=s: np.array([s * (XB + w), Y0 + u, z]), Y1 - Y0, 3, 'y')
        for y in (Y0 + .05, Y1 - .05): boxr(m, *sorted((s * (XB + .03), s * (XB + .06))), y - .03, y + .03, ZB - .18, ZB - .06, 'chassis', .005); tube(m, (s * (XB + .065), y, ZB - .20), (s * (XB + .065), y, ZB - .03), .008, 'steel', 6)
        for y in (3.45, 2.16) if hi else (): boxr(m, *sorted((s * .95, s * 1.13)), y - .012, y + .012, 1.02, 1.30, 'chassis', .003)      # косинки бризковиків
    side(lambda u, w, z: np.array([-XB + u, Y0 - w, z]), 2 * XB, 3, 'x'); side(lambda u, w, z: np.array([-XB + u, Y1 + w, z]), 2 * XB, 3, 'x')


def light(m, hi, seg):
    """світило: барабан з ребрами, дзеркало, лінзовані шибки, вилка, поворотний круг на рамі"""
    sg = 40 if hi else 12; d = np.array([-math.sin(AZ), math.cos(AZ), 0]); e = np.array([-d[1], d[0], 0]); C = np.array([0, CY, CZ]); up = np.array([0, 0, 1.]); S = lambda pr, c, n=sg, **k: revolve(m, pr, C, d, flat(c), n, **({'caps': False, 'face': 'out'} | k))
    S([(0, -.40), (.16, -.39), (.30, -.34), (.40, -.26), (.47, -.14), (RL, -.10), (RL, .26)], P); S([(RL + .035, .25), (RL + .035, .33), (RL + .012, .345)], P); S([(RL + .012, .345), (RL - .035, .345)], P, face=1); S([(RL - .002, .25), (RL + .035, .25)], P, face=-1); S([(RL - .035, .345), (RL - .035, .20)], P, face='in')
    for a in (-.04, .06, .16) if hi else (): S([(RL - .005, a - .014), (RL + .014, a - .012), (RL + .014, a + .012), (RL - .005, a + .014)], P)
    S([(RL - .03, .21), (.43, .13), (.34, .02), (.20, -.07), (0, -.10)], 'chrome', face='in')                                                   # дзеркало
    S([(0, .02), (.028, .02), (.028, .20), (0, .205)], 'steel', 14 if hi else 6)                                                             # ліхтар дуги
    revolve(m.glass, [(0, .312), (RL - .034, .312)], C, d, flat('glass'), sg, caps=False, face=1); revolve(m.glass, [(0, .308), (RL - .034, .308)], C, d, flat('glass'), sg, caps=False, face=-1)
    R = RL - .035
    for k in range(-11, 12) if hi else (): x = k * R / 12; h = math.sqrt(R * R - x * x); tube(m, C + d * .322 + e * x - up * h, C + d * .322 + e * x + up * h, .0045, 'steel', 5)   # лінзовані шибки
    obox(m, C + d * .332, e * R, up * .016, d * .010, P)
    for k in range(8 if hi else 0): a = math.pi * (k + .5) / 4; q = C + d * .29 + (e * math.cos(a) + up * math.sin(a)) * (RL + .05); obox(m, q, e * .020, up * .020, d * .032, 'steel')         # засувки обода
    # вентиляційний ковпак зверху, прилади на боці
    T = C + d * .06 + up * (RL - .03); revolve(m, [(.15, 0), (.14, .10), (.12, .14)], T, (0, 0, 1), flat(P), 22 if hi else 7, caps=False, face='out'); revolve(m, [(.12, .13), (.175, .14), (.175, .17), (.12, .23), (0, .25)], T, (0, 0, 1), flat(P), 22 if hi else 7, caps=False, face='out')
    obox(m, C - d * .22 - up * .02 + e * .44, e * .07, d * .12, up * .13, P); obox(m, C - d * .22 + e * .515, e * .004, d * .08, up * .08, 'dark')
    W = C - d * .40; revolve(m, [(.13, -.008), (.142, 0), (.13, .008), (.118, 0)], W - d * .09, d, flat('black'), 24 if hi else 8, caps=False); tube(m, W + d * .03, W - d * .09, .016, 'steel', 8); [tube(m, W - d * .09, W - d * .09 + (e * math.cos(a) + up * math.sin(a)) * .125, .007, 'steel', 6) for a in (.5, 2.6, 4.7)]
    # вилка
    zt = ZF + .30; B = np.array([0, CY, 0])
    for s in (-1, 1):
        a = C + e * s * (RL + .115); revolve(m, [(.0, -.05), (.075, -.05), (.075, .05), (.05, .065), (0, .065)], a, e * s, flat('chassis'), 18 if hi else 6, caps=False, face='out'); tube(m, C + e * s * (RL - .02), a, .04, 'chassis', 12 if hi else 5)
        pts = [a - up * .0, a - up * .42, B + e * s * .46 + up * (zt + .10), B + e * s * .28 + up * zt]
        for p, q in zip(pts, pts[1:]): v = (q - p) / 2; n = np.cross(d, v / np.linalg.norm(v)); obox(m, (p + q) / 2, v * 1.04, d * .055, n * .022, P)
        boxr_ = B + e * s * .46 + up * (zt + .30); obox(m, boxr_, e * .03, d * .09, up * .06, P)
    revolve(m, [(.44, -.02), (.44, .03)], B + up * zt, (0, 0, 1), flat(P), sg, caps=False, face='out'); revolve(m, [(.44, .03), (.30, .05), (0, .05)], B + up * zt, (0, 0, 1), flat(P), sg, caps=False, face=1); revolve(m, [(.30, -.02), (.44, -.02)], B + up * zt, (0, 0, 1), flat(P), sg, caps=False, face=-1); revolve(m, [(.36, 0), (.36, .20), (.30, .22), (.30, .29)], B + up * (ZF + .0), (0, 0, 1), flat('chassis'), sg, caps=False, face='out')
    for k in range(12 if hi else 0): a = k * math.pi / 6; revolve(m, [(.013, 0), (.013, .014), (0, .014)], B + np.array([.39 * math.cos(a), .39 * math.sin(a), zt + .037]), (0, 0, 1), flat('steel'), 6, caps=False, face='out')
    for s in (-1, 1): boxr(m, s * .42 - .035, s * .42 + .035, CY - .62, CY + .62, ZF, ZF + .07, 'chassis', .006); boxr(m, -.62, .62, CY + s * .42 - .035, CY + s * .42 + .035, ZF + .004, ZF + .075, 'chassis', .006)
    if hi:                                                                                  # кабель від шафи до світила
        K = [np.array(q) for q in ((-.50, 4.23, ZF + .22), (-.50, 4.10, ZF + .16), (-.45, 3.70, ZF + .03), (-.10, 3.35, ZF + .022), (.12, 3.05, ZF + .022), (.05, CY + .52, ZF + .10), (.05, CY + .36, ZF + .14))]; [tube(m, p, q, .020, 'black', 8) for p, q in zip(K, K[1:])]


def gear(m, hi):
    """шафа керування з дашком і ліхтарем, агрегат під кожухом, скриня, драбина на підлозі"""
    u = lambda p, n, c: uv('kfront' if abs(n[1]) > abs(n[0]) else 'kside', .12 + .16 * (p[0] + p[1] - 3), .2 + .5 * (p[2] - ZF) / 1.4) if abs(n[2]) < .7 else uv(P, .5, .5)
    rext(m, rounded([(-.98, ZF), (-.30, ZF), (-.30, 2.74), (-.98, 2.74)], .02, 2), 4.22, 4.62, .012, u, 'y', 2 if hi else 1); rext(m, rounded([(-1.0, 2.74), (-.28, 2.74), (-.28, 2.77), (-1.0, 2.77)], .006, 1), 3.94, 4.64, .006, flat(P), 'y', 1)
    for x in (-.94, -.34): tube(m, (x, 3.97, 2.742), (x, 4.22, 2.48), .010, P, 6)
    obox(m, (-.64, 4.214, 2.40), (.28, 0, 0), (0, .006, 0), (0, 0, .24), 'dark')
    if hi:
        for i in range(4): x = -.84 + i * .135; revolve(m, [(.048, 0), (.048, .012), (.040, .014)], (x, 4.209, 2.52), (0, -1, 0), flat('chrome'), 16, caps=False); revolve(m, [(0, .006), (.041, .006)], (x, 4.209, 2.52), (0, -1, 0), flat('white'), 16, caps=False, face=1); tube(m, (x, 4.200, 2.51), (x + .02, 4.200, 2.545), .0025, 'red', 4)
        for i in range(5): x = -.84 + i * .10; tube(m, (x, 4.21, 2.30), (x, 4.180, 2.315), .011, ('red', 'black', 'black', 'green', 'black')[i], 8)
        for x in (-.96, -.32): tube(m, (x, 4.205, 1.62), (x, 4.205, 2.02), .008, 'steel', 6)
        obox(m, (-.64, 4.212, 1.80), (.27, 0, 0), (0, .008, 0), (0, 0, .28), P); tube(m, (-.42, 4.19, 1.80), (-.42, 4.19, 1.90), .009, 'chrome', 8)
    revolve(m, [(.05, -.01), (.05, .02), (.04, .025)], (-.92, 4.50, 2.77), (0, 0, 1), flat('black'), 16 if hi else 6, caps=False, face='out'); revolve(m, [(.038, .02), (.036, .08), (.025, .105), (0, .11)], (-.92, 4.50, 2.77), (0, 0, 1), flat('red'), 16 if hi else 6, caps=False, face='out')
    # агрегат: рама, кожух із жалюзі, вихлоп, бачок
    boxr(m, -.16, .98, 3.98, 4.60, ZF, ZF + .07, 'chassis', .008); rext(m, rounded([(-.12, ZF + .07), (.94, ZF + .07), (.94, 2.12), (-.12, 2.12)], .05, 3 if hi else 1), 4.02, 4.56, .025, u, 'y', 2 if hi else 1)
    for x0, x1 in ((-.02, .40), (.50, .86)):
        obox(m, ((x0 + x1) / 2, 4.016, 1.80), ((x1 - x0) / 2, 0, 0), (0, .006, 0), (0, 0, .18), 'dark')
        for k in range(8 if hi else 0): obox(m, ((x0 + x1) / 2, 4.004, 1.645 + k * .045), ((x1 - x0) / 2, 0, 0), (0, .010, -.012), (0, .0026, .0022), P)
    tube(m, (.72, 4.30, 2.10), (.72, 4.30, 2.34), .032, 'chimney', 12 if hi else 5); tube(m, (.72, 4.30, 2.33), (.72, 4.18, 2.40), .032, 'chimney', 12 if hi else 5); revolve(m, [(.05, -.02), (.05, .03), (0, .04)], (.20, 4.30, 2.12), (0, 0, 1), flat('steel'), 14 if hi else 5, caps=False, face='out')
    rext(m, rounded([(.52, ZF), (1.06, ZF), (1.06, 1.74), (.52, 1.74)], .012, 1), 2.95, 3.85, .010, u, 'y', 1); rext(m, rounded([(.50, 1.74), (1.08, 1.74), (1.08, 1.775), (.50, 1.775)], .006, 1), 2.93, 3.87, .006, flat(P), 'y', 1)       # скриня
    for y in (3.1, 3.7) if hi else (): boxr(m, .495, .525, y - .03, y + .03, 1.66, 1.76, 'steel', .004)
    for y in (1.12, 1.44): boxr(m, -.98, .98, y - .020, y + .020, ZF, ZF + .05, P, .004)                              # драбина впоперек кузова
    for x in np.linspace(-.82, .82, 6): tube(m, (x, 1.12, ZF + .026), (x, 1.44, ZF + .026), .014, P, 8 if hi else 4)


def truck(m, seg):
    hi = seg > 12
    for y, dual in ((Z.AXF, False), (Z.AXR, True)):
        for s in (-1, 1): Z.wheel(m, s * (Z.TR if dual else Z.TF), y, dual, seg)
    c = Mesh(); Z.chassis(c, seg)                                                            # шасі СКП-11 довше: відкидаємо задній звис і вкорочуємо лонжерони
    for t in c.tris:
        ys = [p[1] for p, _, _ in t]
        if max(ys) < 1.95: continue
        m.tris.append(tuple((np.array([p[0], max(p[1], .98), p[2]]), n, u) for p, n, u in t))
    for s in (-1, 1): boxr(m, s * .43 - .042, s * .43 + .042, .975, .985, .778, 1.0, 'chassis', .002)                 # заглушки торців лонжеронів
    for y in (1.06, 1.75): boxr(m, -.43, .43, y - .04, y + .04, .82, .96, 'chassis', .006)
    boxr(m, -1.05, 1.05, .90, .98, .66, .77, 'chassis', .01); [boxr(m, s * .43 - .03, s * .43 + .03, .95, 1.10, .70, .84, 'chassis', .004) for s in (-1, 1)]
    for s in (-1, 1):
        boxr(m, *sorted((s * .78, s * 1.02)), .955, 1.0, .86, .95, 'black', .01); boxr(m, *sorted((s * .86, s * .92)), .96, 1.0, .94, 1.17, 'chassis', .004); boxr(m, *sorted((s * .86, s * .92)), .96, 1.13, 1.14, 1.175, 'chassis', .004)
        for x, col in ((s * .84, 'red'), (s * .96, 'amber')): revolve(m, [(.036, 0), (.036, .010), (.026, .020), (0, .024)], (x, .956, .905), (0, -1, 0), flat(col), 16 if hi else 6, caps=False, face='out')
    revolve(m, [(.26, -.13), (.42, -.12), (Z.WR, -.06), (Z.WR, .06), (.42, .12), (.26, .13)], (0, 1.52, .62), (0, 0, 1), flat('rubber'), 24 if hi else 8, caps=False); revolve(m, [(0, -.06), (.27, -.06)], (0, 1.52, .62), (0, 0, 1), lambda p, n, c: uv('rimtex', p[0] / .56 + .5, (p[1] - 1.52) / .56 + .5), 20 if hi else 6, caps=False, face=-1)
    for s in (-1, 1): tube(m, (s * .43, 1.52, .80), (s * .30, 1.52, .74), .02, 'chassis', 6)
    Z.cab(m, seg, 'cab')


def build(seg):
    Z.LOW = seg <= 6; hi = seg > 12; m = Mesh(); m.glass = Mesh(); truck(m, seg); bed(m, hi); light(m, hi, seg); gear(m, hi); g = m.glass; del m.glass; Z.LOW = False; return Z.tidy(m), g


PAL = {'khaki': {'cab': (86, 94, 62), 'ends': (86, 94, 62), 'roof': (92, 98, 70), 'b': (86, 94, 62), 'rim': (70, 78, 52)}, 'orange': {'cab': (216, 128, 30), 'ends': (216, 128, 30), 'roof': (216, 128, 30), 'b': (216, 128, 30), 'rim': (58, 58, 56)}}


def main():
    Z.texture_path = lambda n: texture_path(n.replace('zil130_', 'apm90_'))                          # textures() з make_skp11 пише наш атлас
    near, far = build(24), build(6)
    for v in PAL:
        Z.PAL[v] = PAL[v]; Z.textures(v)
        lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 600, near), (600, 4000, far))]
        write_obj8(object_path('vehicles/apm90_%s.obj' % v), lods, '../../textures/apm90_%s.png' % v, '../../textures/skp11_NML.png'); print('apm90_%s' % v, [sum(len(g.tris) for g in q) for q in (near, far)])


if __name__ == '__main__': main()
