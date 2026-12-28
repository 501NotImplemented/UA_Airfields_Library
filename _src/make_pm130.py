"""Поливально-мийна машина ПМ-130Б на ЗІЛ-130 (vehicles/pm130_yellow - аеродромна зі смугами, pm130_blue - синя кабіна й жовта цистерна).

Вигляд - за кількома фото машин (лише перегляд); аеродромне фарбування - за фото машини з червоними кутами на задньому днищі. Кабіна й шасі - make_skp11 і make_apm90, карта нормалей skp11_NML.
Припущення: переріз цистерни (місткість близько 6 м3), розміри бокових ящиків, щітки й сопел. Без написів і номерів.
Осі: x праворуч, y уперед, z вгору. Запуск: python make_pm130.py [тека виводу]"""
import math

import numpy as np
from PIL import Image

import make_skp11 as Z
from library_paths import object_path, texture_path
from make_apm90 import obox, truck
from tileable import noise
from xpobj import Mesh, write_obj8

Z.REG = dict(Z.REG, shell=(1280, 656, 768, 300), brush=(1280, 960, 768, 60))                 # вільне місце атласу: обгортка цистерни й щетина
uv, rext, revolve, tube, boxr, flat, rounded, cap, grid = Z.uv, Z.rext, Z.revolve, Z.tube, Z.boxr, Z.flat, Z.rounded, Z.cap, Z.grid
P = 'kframe'; Y0, Y1, ZC, TA, TB, EX = 1.14, 4.74, 1.685, 1.06, .62, 2.15                      # торці цистерни, центр і півосі перерізу


def oval(k, n):
    th = np.linspace(0, 2 * math.pi, 2001); c, s = np.cos(th), np.sin(th); x, z = TA * np.sign(c) * abs(c) ** (2 / EX), TB * np.sign(s) * abs(s) ** (2 / EX)
    L = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))]; q = np.linspace(0, L[-1], n, endpoint=False)
    return [(k * a, ZC + k * b) for a, b in zip(np.interp(q, L, x), np.interp(q, L, z))]


def z_at(x, s=1): return ZC + s * TB * (1 - min(abs(x) / TA, 1) ** EX) ** (1 / EX)
def x_at(z): return TA * (1 - min(abs(z - ZC) / TB, 1) ** EX) ** (1 / EX)


def end_uv(p, n, c): return uv('kfront', .5 + (p[0] if n[1] < 0 else -p[0]) / 2.5, .2 + .62 * (p[2] - ZC + TB) / (2 * TB))


def shell_uv(p, n, c):
    a = math.atan2((p[2] - ZC) / TB, abs(p[0]) / TA) / math.pi + .5                        # 0 знизу, .5 борт, 1 згори
    return uv('shell', (p[1] - Y0) / (Y1 - Y0), a)


def skirt_uv(p, n, c):
    a = np.abs(n); v = .14 + .34 * (p[2] - 1.26) / .5
    if a[1] > max(a[0], a[2]): return uv('kside', .5 + (abs(p[0]) - 1.1) / 5, v)
    return uv('kside', p[1] / 5 if p[0] < 0 else 1 - p[1] / 5, v)


def rope(m, pts, r, name, hi, n=10):
    """гнучкий рукав через точки (згладжений Кетмулом - Ромом)"""
    Q = [np.asarray(p, float) for p in pts]; Q = [2 * Q[0] - Q[1]] + Q + [2 * Q[-1] - Q[-2]]; path = []; k = 6 if hi else 2
    for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:]): path += [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3) for t in np.arange(k) / k]
    path.append(Q[-2]); n = n if hi else 5; G = []
    for i, p in enumerate(path):
        t = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]; t /= np.linalg.norm(t); e = e - t * np.dot(e, t) if i else np.cross(t, (0, 0, 1.) if abs(t[2]) < .95 else (1., 0, 0)); e /= np.linalg.norm(e); f = np.cross(t, e)
        G.append([p + r * (e * math.cos(2 * math.pi * j / n) + f * math.sin(2 * math.pi * j / n)) for j in range(n)])
    grid(m, G, flat(name), close_j=True, nfix=lambda p, q: -q)                                # t x (t x e) = -e: бік сталий; найближча точка осі на витках належала б сусідньому витку
    for i, s in ((0, -1), (-1, 1)): v = (path[1] - path[0]) if i == 0 else (path[-1] - path[-2]); cap(m, G[i], tuple(v * s / np.linalg.norm(v)), flat(name))


def tank(m, hi):
    n = 72 if hi else 18; E = [(0, .0), (.004, .5), (.012, .93), (.030, .985), (.060, 1.0)] if hi else [(0, 0), (.03, 1.)]                               # майже пласкі днища з відбортовкою
    for y, s in ((Y0, 1), (Y1, -1)): grid(m, [[np.array([x, y + s * d, z]) for x, z in oval(max(k, 1e-4), n)] for d, k in E], end_uv, close_j=True, nfix=lambda p, q, s=s: q if q[1] * s < 0 or (abs(q[1]) < 1e-6 and np.dot(q, (p[0], 0, p[2] - ZC)) > 0) else -q)
    rows = [(y, 1.) for y in np.linspace(Y0 + E[-1][0], Y1 - E[-1][0], 5 if hi else 2)]
    grid(m, [[np.array([x, y, z]) for x, z in oval(k, n)] for y, k in rows], shell_uv, close_j=True, nfix=lambda p, q: q if np.dot(q, (p[0], 0, p[2] - ZC)) >= 0 else -q)
    for y in (2.06, 3.82) if hi else (): grid(m, [[np.array([x, y + d, z]) for x, z in oval(k, n)] for d, k in ((-.03, .999), (-.024, 1.008), (.024, 1.008), (.03, .999))], lambda p, q, c: shell_uv(p, q, c), close_j=True, nfix=lambda p, q: q if np.dot(q, (p[0], 0, p[2] - ZC)) >= 0 else -q)   # бандажі
    sg = 32 if hi else 8; yn, zt = 3.15, ZC + TB
    revolve(m, [(.31, -.06), (.31, .05), (.335, .055), (.335, .075), (.30, .10), (.16, .125), (0, .13)], (0, yn, zt), (0, 0, 1), flat(P), sg, caps=False, face='out')    # люк
    if hi:
        for k in range(8): a = math.pi / 8 + k * math.pi / 4; tube(m, (.322 * math.cos(a), yn + .322 * math.sin(a), zt + .03), (.322 * math.cos(a), yn + .322 * math.sin(a), zt + .10), .012, 'steel', 6)
        boxr(m, -.07, .07, yn + .28, yn + .40, zt + .03, zt + .10, P, .008); rope(m, [(-.09, yn - .10, zt + .10), (-.08, yn - .10, zt + .17), (.08, yn - .10, zt + .17), (.09, yn - .10, zt + .10)], .010, P, hi, 8)
        for y in (2.35, 4.15):                                                              # поручні на даху
            q = z_at(.34); rope(m, [(-.34, y, q - .01), (-.33, y, q + .10), (-.26, y, q + .135), (.26, y, q + .135), (.33, y, q + .10), (.34, y, q - .01)], .013, P, hi, 8)
    revolve(m, [(.04, -.04), (.04, .07), (.06, .075), (.06, .11), (0, .13)], (.30, 1.75, z_at(.30)), (0, 0, 1), flat('steel'), 14 if hi else 5, caps=False, face='out')
    revolve(m, [(.11, -.03), (.11, .015), (.075, .02), (.075, .07), (.085, .075), (.085, .10), (0, .105)], (.30, Y0, ZC - .30), (0, -1, 0), flat('steel'), 20 if hi else 6, caps=False, face='out')  # заправний штуцер
    revolve(m, [(.075, -.03), (.075, .015), (.05, .02), (.05, .06), (0, .062)], (-.50, Y0, ZC - .34), (0, -1, 0), flat('chassis'), 16 if hi else 5, caps=False, face='out')


def skirts(m, hi):
    """бокові ящики для шлангів: похилий верх від цистерни, дверцята з рамкою й засувками"""
    for s in (-1, 1):
        prof = [(1.20, 1.26), (1.20, 1.66), (x_at(1.74) - .03, 1.745), (x_at(1.40) - .10, 1.40), (.96, 1.26)]
        prof = [(s * x, z) for x, z in prof]; prof = prof if s > 0 else prof[::-1]
        rext(m, rounded(prof, .012, 2 if hi else 1), Y0 + .03, Y1 - .03, .010, skirt_uv, 'y', 2 if hi else 0)
        for a, b in ((1.30, 2.22), (2.30, 3.50), (3.58, 4.58)):
            f = lambda p, n, c: skirt_uv(p, np.array([1., 0, 0]), c)
            if hi:
                rext(m, rounded([(a, 1.30), (b, 1.30), (b, 1.63), (a, 1.63)], .02, 2), *sorted((s * 1.19, s * 1.212)), .005, f, 'x', 1)
                for y in (a + .12, b - .12): boxr(m, *sorted((s * 1.205, s * 1.232)), y - .016, y + .016, 1.585, 1.665, 'chassis', .004)
                for z in (1.29, ): tube(m, (s * 1.21, a + .06, z), (s * 1.21, a + .18, z), .010, 'chassis', 6); tube(m, (s * 1.21, b - .18, z), (s * 1.21, b - .06, z), .010, 'chassis', 6)
        for y in (1.35, 2.75, 4.35) if hi else (): obox(m, (s * .80, y, 1.22), (.36, 0, 0), (0, .022, 0), (0, 0, .045), 'chassis')


def under(m, hi):
    """підрамник з ложементами, насос, водогін до сопел, щітка"""
    for s in (-1, 1): boxr(m, s * .43 - .04, s * .43 + .04, 1.0, 4.70, 1.0, 1.085, 'chassis', .006)
    for y in (1.40, 2.75, 4.30): rext(m, [(-.88, z_at(.88, -1) + .02), (-.50, 1.07), (.50, 1.07), (.88, z_at(.88, -1) + .02)], y - .04, y + .04, .004, flat('chassis'), 'y', 1 if hi else 0)
    sg = 22 if hi else 7
    revolve(m, [(.06, -.13), (.17, -.11), (.17, .05), (.12, .08), (.12, .16), (0, .165)], (.05, 4.62, .70), (0, 1, 0), flat('chassis'), sg, caps=False, face='out'); boxr(m, -.30, .30, 4.56, 4.62, .80, .90, 'chassis', .006)
    rope(m, [(.05, 4.62, .56), (-.18, 4.85, .48), (-.30, 5.5, .44), (-.30, 6.1, .37), (-.30, 6.6, .37), (-.30, 7.0, .37), (-.27, 7.3, .45), (-.22, 7.46, .50)], .04, P, hi)
    yb = 7.50; tube(m, (-.80, yb, .50), (.80, yb, .50), .045, P, 14 if hi else 5)                                 # поперечний колектор під бампером
    for s in (-1, 1):
        boxr(m, s * .43 - .025, s * .43 + .025, yb - .06, yb + .03, .50, .82, 'chassis', .005)
        e = np.array([s * .80, yb, .50]); d = np.array([s * .55, .80, -.18]); d /= np.linalg.norm(d); w = np.cross(d, (0, 0, 1.)); w /= np.linalg.norm(w); h = np.cross(w, d)
        revolve(m, [(.0, -.06), (.062, -.055), (.062, .04), (.045, .06)], e, d, flat(P), 16 if hi else 6, caps=False, face='out')
        R = [(.055, .045, .045), (.14, .055, .034), (.24, .105, .016)]; k = 16 if hi else 6                      # плескате сопло
        grid(m, [[e + d * a + w * (b * math.cos(2 * math.pi * j / k)) + h * (c * math.sin(2 * math.pi * j / k)) for j in range(k)] for a, b, c in R], flat(P), close_j=True, nfix=lambda p, n, e=e, d=d: n if np.dot(n, p - e - d * np.dot(p - e, d)) >= 0 else -n)
        cap(m, [e + d * .238 + w * (.10 * math.cos(2 * math.pi * j / k)) + h * (.015 * math.sin(2 * math.pi * j / k)) for j in range(k)], tuple(d), flat('dark'))
    # щітка навскіс між осями
    a, b = np.array([1.02, 3.56, .272]), np.array([-1.02, 4.08, .272]); ax = (b - a) / np.linalg.norm(b - a); e1 = np.array([0, 0, 1.]); e2 = np.cross(ax, e1); L = np.linalg.norm(b - a)
    tube(m, a - ax * .06, b + ax * .06, .07, 'chassis', 14 if hi else 5); k = 26 if hi else 8
    ring = lambda t, r: [a + ax * t + r * (e1 * math.cos(2 * math.pi * j / k) + e2 * math.sin(2 * math.pi * j / k)) for j in range(k + 1)]
    def band(G0, G1, N, u0, u1, v0, v1):
        for j in range(k):
            q = [G0[j], G0[j + 1], G1[j + 1], G1[j]]; U = [uv('brush', *t) for t in ((u0 + (u1 - u0) * j / k, v0), (u0 + (u1 - u0) * (j + 1) / k, v0), (u0 + (u1 - u0) * (j + 1) / k, v1), (u0 + (u1 - u0) * j / k, v1))]
            n = [N(j), N(j + 1), N(j + 1), N(j)]
            for t in ((0, 1, 2), (0, 2, 3)): Z.add_tri(m, [q[i] for i in t], [n[i] for i in t], [U[i] for i in t])
    rad = lambda j: e1 * math.cos(2 * math.pi * j / k) + e2 * math.sin(2 * math.pi * j / k); M = 30 if hi else 4
    band(ring(.02, .205), ring(L - .02, .205), rad, 0, 1, .05, .4)
    for i in range(M + 1):
        t = .02 + (L - .04) * i / M; u0 = (i * .137) % .5
        for s in (-1, 1): band(ring(t + s * .002, .16), ring(t + s * .022, .248), lambda j, s=s: rad(j) * .8 + ax * s * .6, u0, u0 + .5, .1, 1)
    for q, s in ((a, -1), (b, 1)):
        c = q + ax * s * .075; obox(m, c + e1 * .10, ax * .018, e1 * .22, e2 * .075, P); obox(m, c + e1 * .36 - ax * s * .02, ax * .03, e1 * .10, e2 * .03, 'chassis')
        x0 = float(c[0]); yb = c[1] if s < 0 else 4.47; boxr(m, *sorted((x0 * .99, math.copysign(.40, x0))), yb - .03, yb + .03, .68, .74, 'chassis', .005); boxr(m, *sorted((x0 * .99, x0 * .94)), c[1] - .03, yb + .03, .68, .74, 'chassis', .005)
    for s in (-1, 1): tube(m, (s * .30, 4.0 - s * .14, .76), (s * .30, 4.0 - s * .14, 1.0), .018, 'steel', 8)


def extras(m, hi):
    tube(m, (0, 5.46, 2.27), (0, 5.46, 2.31), .05, 'black', 14 if hi else 5); revolve(m, [(.062, .03), (.065, .05), (.058, .13), (.035, .155), (0, .16)], (0, 5.46, 2.27), (0, 0, 1), flat('amber'), 18 if hi else 6, caps=False, face='out')       # маячок
    xs = lambda z, d=.045: -(x_at(z) + d)                                                     # рукав на лівому плечі цистерни
    rope(m, [(xs(1.80, .05), 4.62, 1.80), (xs(2.00), 4.40, 2.00), (xs(2.06), 4.0, 2.06), (xs(1.98), 3.4, 1.98), (xs(1.90), 2.8, 1.90), (xs(1.90), 2.2, 1.90), (xs(1.97), 1.6, 1.97), (xs(1.98, .055), 1.24, 1.98), (-.91, 1.10, 2.0), (-.74, 1.052, 1.90), (-.46, 1.04, 1.62), (-.36, 1.035, 1.36), (-.36, 1.02, 1.12)], .042, 'curtain', hi, 12)
    revolve(m, [(.055, 0), (.055, .06), (.048, .07), (.02, .07)], (-.36, 1.02, 1.06), (0, 0, 1), flat('steel'), 14 if hi else 5, caps=False, face='out'); boxr(m, -.42, -.30, .985, 1.16, 1.03, 1.06, 'chassis', .004)
    for s in (-1, 1): boxr(m, *sorted((s * .86, s * 1.00)), 1.06, 1.24, 1.15, 1.275, 'chassis', .005)          # кронштейни ліхтарів від truck() тримаються за ящики
    for s in (-1, 1) if hi else (): obox(m, (s * 1.08, Y0 + .022, 1.45), (.06, 0, 0), (0, .004, 0), (0, 0, .03), 'red')


def build(seg):
    Z.LOW = seg <= 6; hi = seg > 12; m = Mesh(); m.glass = Mesh(); truck(m, seg); tank(m, hi); skirts(m, hi); under(m, hi); extras(m, hi); g = m.glass; del m.glass; Z.LOW = False; return Z.tidy(m), g


Y, R_ = (222, 158, 28), (168, 34, 30)
PAL = {'yellow': {'cab': Y, 'ends': Y, 'roof': Y, 'b': Y, 'rim': (214, 152, 30)}, 'blue': {'cab': (66, 132, 168), 'ends': (214, 168, 44), 'roof': (66, 132, 168), 'b': (214, 168, 44), 'rim': (70, 78, 80)}}


def paint(v):
    """доповнює атлас make_skp11: обгортка цистерни зі швами й патьоками, щетина з прорізами, смуги аеродромного фарбування"""
    f = texture_path('pm130_%s.png' % v); a = np.asarray(Image.open(f).convert('RGBA')).astype(float); g = np.random.default_rng(6); B = np.array(PAL[v]['b'], float); cut = lambda k: a[Z.REG[k][1]:Z.REG[k][1] + Z.REG[k][3], Z.REG[k][0]:Z.REG[k][0] + Z.REG[k][2]]
    t = cut('shell'); h, w = t.shape[:2]; y, x = np.mgrid[0:h, 0:w]; up = 1 - y / h                                                                    # up: 1 згори цистерни, .5 борт, 0 знизу
    c = np.ones((h, w, 3)) * B * (1 + noise(g, h, w, 40)[..., None] * .035 + noise(g, h, w, 2)[..., None] * .02); mix = lambda k, q: c.__setitem__(slice(None), c * (1 - k[..., None]) + np.array(q, float) * k[..., None])
    s = np.clip(noise(g, h, w, 70, 1.2) * .5 + .15, 0, 1) * np.clip((up - .35) * 2, 0, 1); mix(s * .30, (112, 78, 44)); mix(np.clip((.42 - up) * 2.4, 0, .75), (104, 92, 76)); mix(np.clip((noise(g, h, w, 1.5) * .6 + noise(g, h, w, 24) * .5 - 1.9) * 2, 0, .8), (112, 62, 34))
    for q in (.333, .667): c *= 1 - .22 * np.exp(-((x - q * w) / 1.6) ** 2)[..., None]
    lid = np.hypot((x / w - (3.15 - Y0) / (Y1 - Y0)) * 3.6, (1 - up) * 2.7); mix(np.clip((.62 - lid) * 1.4, 0, .4) * np.clip(noise(g, h, w, 8) * .4 + .7, 0, 1), (84, 70, 52)); t[..., :3] = c; t[..., 3] = 255
    t = cut('brush'); h, w = t.shape[:2]; col = np.array([(54, 66, 34), (60, 72, 40), (150, 44, 30), (70, 74, 44), (46, 54, 30)], float); i = g.integers(0, 5, w // 2 + 1).repeat(2)[:w]; tip = g.uniform(.55, 1., w // 2 + 1).repeat(2)[:w]; tip[::7] = .5
    yy = 1 - np.arange(h)[:, None] / h; t[..., :3] = col[i][None] * (.55 + .6 * yy[..., None]) * (1 + g.normal(0, .08, (h, w, 1))); t[..., 3] = np.where(yy < tip[None] + (yy < .42), 255, 0)
    if v == 'yellow':                                                                       # червоні кути на днищах і навскісні смуги на ящиках; тон зберігає бруд під ними
        def red(k, mask): t = cut(k); r = t[..., :3] / B; q = mask[..., None]; t[..., :3] = t[..., :3] * (1 - q) + np.clip(np.array(R_) * r.mean(-1, keepdims=True) * np.clip(r / r.mean(-1, keepdims=True), .85, 1.15), 0, 255) * q
        h, w = cut('kfront').shape[:2]; y, x = np.mgrid[0:h, 0:w]; X = abs((x + .5) / w - .5) * 2.5; Zz = ((1 - (y + .5) / h) - .2) / .62 * 2 * TB; red('kfront', np.clip((np.sin((Zz + X * 1.15 - .18) * 2 * math.pi / .62) * .62 / (2 * math.pi)) * 160 + .5, 0, 1))
        h, w = cut('kside').shape[:2]; y, x = np.mgrid[0:h, 0:w]; U = (x + .5) / w * 5; V = ((1 - (y + .5) / h) - .14) / .34 * .5; red('kside', np.clip(np.sin((U + V * .9) * 2 * math.pi / .5) * 12 + .5, 0, 1) * ((1 - y / h) < .50))
    Image.fromarray(a.clip(0, 255).astype(np.uint8), 'RGBA').save(f, optimize=True)


def main():
    Z.texture_path = lambda n: texture_path(n.replace('zil130_', 'pm130_')); near, far = build(24), build(6)
    for v in PAL:
        Z.PAL[v] = PAL[v]; Z.textures(v); paint(v)
        lods = [(a, b, [(q[0], ['ATTR_no_blend\t0.5']), (q[1], ['ATTR_blend'])]) for a, b, q in ((0, 300, near), (300, 4000, far))]
        write_obj8(object_path('vehicles/pm130_%s.obj' % v), lods, '../../textures/pm130_%s.png' % v, '../../textures/skp11_NML.png'); print('pm130_%s' % v, [sum(len(g.tris) for g in q) for q in (near, far)])


if __name__ == '__main__': main()
