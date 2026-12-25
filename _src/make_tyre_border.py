"""Бордюр із напіввкопаних шин, жовті й блакитні через одну (recreation/tyre_border_5m, _6m).

Замінює дві старі моделі з різними атласами; імена, довжина, висота й точка прив'язки збережені. 5 м - вісім шин, 6 м - десять нижчих.
Осі: x схід уздовж ряду, y північ, z вгору. Запуск: python make_tyre_border.py [тека виводу]"""
import math

import numpy as np

from asset_kit import Kit, Z

REG = {'%s%s' % (a, b): (i * 1024, j * 320, 1024, 320) for i, a in enumerate(('blue', 'yellow')) for j, b in enumerate(('tread', 'side'))}
COL = {'blue': (46, 108, 176), 'yellow': (222, 180, 40)}


def textures(K):
    for c, col in COL.items():
        for p in ('tread', 'side'):
            k = c + p; K.paint(k, col, 9, .14, 55); _, _, w, h = REG[k]; y, x = np.mgrid[0:h, 0:w]; r = K.cut(K.rel, k)
            if p == 'tread':                                                                   # ялинка: канавки темніші, в них лишилась гума
                u, v = x / w * 22, y / h; g = np.clip(1 - np.abs(((u + np.abs(v - .5) * 3) % 1) - .5) / .13, 0, 1) * (np.abs(v - .5) > .10) + np.clip(1 - np.abs(np.abs(v - .5) - .09) / .02, 0, 1); g = np.clip(g, 0, 1)
            else: g = np.clip(1 - np.abs(y / h - .30) / .02, 0, 1) + np.clip(1 - np.abs(y / h - .80) / .03, 0, 1) + (np.sin(x / w * 2 * math.pi * 60) > .4) * (np.abs(y / h - .18) < .08) * .5
            r[:] -= g * 3; K.blend(k, g * .55, np.array(col) * .42)
            wear = np.clip((K.n(k, 3) * .45 + K.n(k, 18) * .6 - .80) * 2.5, 0, 1); K.blend(k, wear * .95, (44, 42, 40)); r[:] -= wear * .5
            e = np.minimum(x, w - x) / w; K.blend(k, np.clip((.16 - e) / .16 + K.n(k, 10) * .15, 0, 1) * .75, (104, 92, 72))      # бруд біля землі


def tyre(m, at, R, W, c, zc, jit):
    """дуга тора від землі до землі: боковина, плече, протектор"""
    hi = not Z.LOW; w = W / 2; r0 = R * .70
    S = [(r0 + .002, -w * .62, 0), (r0, -w * .78, 0), (r0 + .02, -w * .95, .12), (R * .80, -w, .5), (R * .93, -w * .93, .85), (R * .975, -w * .80, 1)]; T = [(R * .975, -w * .80, 0), (R, -w * .55, .15), (R, 0, .5), (R, w * .55, .85), (R * .975, w * .80, 1)]
    if not hi: S = [S[1], S[3], S[5]]; T = [T[0], T[2], T[4]]
    d = math.asin(min((zc + .03) / r0, 1)); n = 28 if hi else 8; cy, sy = math.cos(jit), math.sin(jit)
    def P(a, r, y): x, z = r * math.cos(a), r * math.sin(a); return np.array((at + x * cy - y * sy, x * sy + y * cy, zc + z))
    A = np.linspace(0, 1, n + 1)                                                               # дугу рахуємо за внутрішнім радіусом, щоб його край ховався в землі
    for prof, reg, sg in ((S, 'side', 1), (T, 'tread', 1), ([(r, -y, v) for r, y, v in S], 'side', -1), ([(S[0][0], S[0][1], 0), (S[0][0] + .03, 0, .5), (S[0][0], -S[0][1], 1)], 'side', 0)):
        uvm = {}; G = []
        for i, a in enumerate(A):
            row = []
            for r, y, v in prof: p = P(-d + a * (math.pi + 2 * d), r, y); uvm[tuple(np.round(p, 6))] = (i / n, v if reg == 'tread' or sg else .02); row.append(p)
            G.append(row)
        ctr = lambda p: P(math.atan2(p[2] - zc, (p[0] - at) / cy), R * .80, 0)
        Z.grid(m, G, lambda p, n_, c_, reg=reg: Z.uv(c + reg, *uvm[tuple(np.round(p, 6))]), nfix=lambda p, q, sg=sg: q if np.dot(q, (p - ctr(p)) if sg else -(p - np.array((at, 0, zc)))) > 0 else -q)


def row(m, n, R, W, zc):
    rng = np.random.default_rng(5)
    for i in range(n): tyre(m, (i - (n - 1) / 2) * 2 * R, R - .004, W, ('blue', 'yellow')[i % 2], zc + rng.uniform(-.012, .012), rng.uniform(-.05, .05))


def main():
    K = Kit('tyre_border', REG, 2048, 640, (), 17); textures(K); K.save()
    for n, k in (('tyre_border_5m', {'n': 8, 'R': .31, 'W': .20, 'zc': .05}), ('tyre_border_6m', {'n': 10, 'R': .30, 'W': .20, 'zc': .03})): K.export('recreation/' + n, row, ((False, 0, 80), (True, 80, 800)), **k)


if __name__ == '__main__': main()
